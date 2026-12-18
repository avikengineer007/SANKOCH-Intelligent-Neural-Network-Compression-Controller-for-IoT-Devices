"""Multi-objective compression search (NSGA-II, Random Search, and RL baseline)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.tasks import TaskBundle, evaluate_task_model
from sankoch.analyze.graph import extract_model_graph
from sankoch.compress.pruning import prune_model
from sankoch.compress.quantization import distill_finetune, quantize_model_ptq
from sankoch.cost.surrogate import SurrogateCostModel
from sankoch.memplan.arena import plan_model_arena
from sankoch.profile.backends import MeasurementBackend
from sankoch.profile.device import DeviceProfile


@dataclass
class CompressionCandidate:
    """A single evaluated compression configuration and its metrics."""

    candidate_id: str
    pruning_ratios: dict[str, float]
    bit_widths: dict[str, int]
    accuracy: float
    latency_ms: float
    energy_mj: float
    flash_bytes: int
    peak_ram_bytes: int
    naive_ram_bytes: int
    feasible: bool
    model: nn.Module | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "pruning_ratios": self.pruning_ratios,
            "bit_widths": self.bit_widths,
            "accuracy": round(self.accuracy, 4),
            "latency_ms": round(self.latency_ms, 4),
            "energy_mj": round(self.energy_mj, 4),
            "flash_bytes": self.flash_bytes,
            "peak_ram_bytes": self.peak_ram_bytes,
            "naive_ram_bytes": self.naive_ram_bytes,
            "feasible": self.feasible,
        }


@dataclass
class SearchResult:
    """Output of a compression search run."""

    method: str
    device_name: str
    task_name: str
    pareto_front: list[CompressionCandidate]
    all_candidates: list[CompressionCandidate]
    wall_time_s: float
    real_measurements_used: int

    def save(self, json_path: Path, plot_path: Path | None = None) -> None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "method": self.method,
            "device": self.device_name,
            "task": self.task_name,
            "wall_time_s": round(self.wall_time_s, 3),
            "real_measurements_used": self.real_measurements_used,
            "num_evaluated": len(self.all_candidates),
            "num_pareto": len(self.pareto_front),
            "pareto_front": [c.to_dict() for c in self.pareto_front],
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if plot_path is not None:
            _plot_pareto(self.all_candidates, self.pareto_front, plot_path)


def _plot_pareto(
    all_cands: list[CompressionCandidate],
    pareto: list[CompressionCandidate],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    feas = [c for c in all_cands if c.feasible]
    infeas = [c for c in all_cands if not c.feasible]
    if infeas:
        ax.scatter(
            [c.latency_ms for c in infeas],
            [c.accuracy * 100 for c in infeas],
            c="lightgray",
            marker="x",
            label="Infeasible",
        )
    if feas:
        ax.scatter(
            [c.latency_ms for c in feas],
            [c.accuracy * 100 for c in feas],
            c="steelblue",
            alpha=0.55,
            label="Feasible",
        )
    if pareto:
        p_sorted = sorted(pareto, key=lambda c: c.latency_ms)
        ax.plot(
            [c.latency_ms for c in p_sorted],
            [c.accuracy * 100 for c in p_sorted],
            "o-",
            c="crimson",
            linewidth=2,
            label="Pareto Front",
        )
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("SANKOCH Compression Pareto Front")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _get_search_layers(model: nn.Module) -> tuple[list[str], list[str]]:
    prune_layers = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Conv2d) and not (mod.groups == mod.in_channels and mod.groups > 1)
    ]
    quant_layers = [
        name for name, mod in model.named_modules() if isinstance(mod, (nn.Conv2d, nn.Linear))
    ]
    return prune_layers, quant_layers


def _supported_bits(profile: DeviceProfile) -> list[int]:
    mapping = {"int4": 4, "int6": 6, "int8": 8}
    bits = [mapping[d] for d in profile.supported_dtypes if d in mapping]
    return sorted(set(bits)) or [8]


def _evaluate_genome(
    genome: tuple[list[float], list[int]],
    cid: str,
    teacher: nn.Module,
    bundle: TaskBundle,
    profile: DeviceProfile,
    surrogate: SurrogateCostModel,
    backend: MeasurementBackend,
    prune_layers: list[str],
    quant_layers: list[str],
    proxy_kd_epochs: int = 1,
    seed: int = 42,
) -> CompressionCandidate:
    ratios_vec, bits_vec = genome
    ratios_map = dict(zip(prune_layers, ratios_vec, strict=True))
    bits_map = dict(zip(quant_layers, bits_vec, strict=True))

    example_in = torch.zeros(*bundle.input_shape, dtype=torch.float32)
    pruned = prune_model(teacher, ratios_map, example_in)
    if proxy_kd_epochs > 0:
        pruned = distill_finetune(
            pruned, teacher, bundle.train_loader, task_type=bundle.task_type,
            epochs=proxy_kd_epochs, lr=1.5e-3, seed=seed,
        )
    q_model = quantize_model_ptq(pruned, bits_map, default_bits=8)
    acc = float(evaluate_task_model(bundle, q_model)["accuracy"])

    # Build ModelGraph with per-layer bit-widths
    mean_bw = int(round(float(np.mean(bits_vec)))) if bits_vec else 8
    graph = extract_model_graph(q_model, bundle.input_shape, bit_width=mean_bw)
    for lyr in graph.layers:
        if lyr.name in bits_map:
            lyr.bit_width = bits_map[lyr.name]
            lyr.weight_bytes = int(round(lyr.params * (lyr.bit_width / 8.0)))

    mem_plan = plan_model_arena(graph, fuse_conv_bn_relu=True)
    pred = surrogate.predict_or_measure(graph, profile, backend=backend)

    flash_bytes = graph.total_weight_bytes + 8192
    peak_ram = mem_plan.arena_bytes + 2048
    feasible = (flash_bytes <= profile.flash_bytes) and (peak_ram <= profile.ram_bytes)

    return CompressionCandidate(
        candidate_id=cid,
        pruning_ratios=ratios_map,
        bit_widths=bits_map,
        accuracy=acc,
        latency_ms=pred.latency_ms,
        energy_mj=pred.energy_mj,
        flash_bytes=flash_bytes,
        peak_ram_bytes=peak_ram,
        naive_ram_bytes=mem_plan.naive_bytes + 2048,
        feasible=feasible,
        model=q_model,
    )


def _dominates(a: CompressionCandidate, b: CompressionCandidate) -> bool:
    """True if feasible candidate a Pareto-dominates b (higher acc, lower lat, lower energy)."""
    if a.feasible and not b.feasible:
        return True
    if not a.feasible and b.feasible:
        return False
    better_or_eq = (
        a.accuracy >= b.accuracy and a.latency_ms <= b.latency_ms and a.energy_mj <= b.energy_mj
    )
    strictly_better = (
        a.accuracy > b.accuracy or a.latency_ms < b.latency_ms or a.energy_mj < b.energy_mj
    )
    return better_or_eq and strictly_better


def extract_pareto_front(candidates: list[CompressionCandidate]) -> list[CompressionCandidate]:
    """Return non-dominated feasible candidates sorted by latency."""
    feasible = [c for c in candidates if c.feasible]
    front: list[CompressionCandidate] = []
    for c in feasible:
        if not any(_dominates(other, c) for other in feasible if other is not c):
            # Deduplicate identical (acc, lat) points
            if not any(
                abs(f.accuracy - c.accuracy) < 1e-4 and abs(f.latency_ms - c.latency_ms) < 1e-3
                for f in front
            ):
                front.append(c)
    return sorted(front, key=lambda c: c.latency_ms)


def run_nsga2_search(
    teacher: nn.Module,
    bundle: TaskBundle,
    profile: DeviceProfile,
    surrogate: SurrogateCostModel,
    backend: MeasurementBackend,
    pop_size: int = 12,
    generations: int = 3,
    proxy_kd_epochs: int = 1,
    final_kd_epochs: int = 3,
    seed: int = 42,
) -> SearchResult:
    """Run deterministic NSGA-II search over per-layer pruning ratios and bit-widths."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    prune_layers, quant_layers = _get_search_layers(teacher)
    ratio_choices = [0.0, 0.25, 0.5, 0.7]
    bit_choices = _supported_bits(profile)
    start_meas = surrogate.real_measurements_count

    def _random_genome() -> tuple[list[float], list[int]]:
        r = [float(rng.choice(ratio_choices)) for _ in prune_layers]
        b = [int(rng.choice(bit_choices)) for _ in quant_layers]
        return r, b

    # Seed population with extreme corners + random individuals
    genomes: list[tuple[list[float], list[int]]] = [
        ([0.0] * len(prune_layers), [max(bit_choices)] * len(quant_layers)),
        ([0.25] * len(prune_layers), [max(bit_choices)] * len(quant_layers)),
        ([0.5] * len(prune_layers), [bit_choices[len(bit_choices) // 2]] * len(quant_layers)),
        ([0.7] * len(prune_layers), [min(bit_choices)] * len(quant_layers)),
    ]
    while len(genomes) < pop_size:
        genomes.append(_random_genome())

    all_evaluated: list[CompressionCandidate] = []
    pop_cands: list[CompressionCandidate] = []
    for i, g in enumerate(genomes[:pop_size]):
        c = _evaluate_genome(
            g, f"g0_{i}", teacher, bundle, profile, surrogate, backend,
            prune_layers, quant_layers, proxy_kd_epochs=proxy_kd_epochs, seed=seed + i,
        )
        pop_cands.append(c)
        all_evaluated.append(c)

    for gen in range(1, generations):
        offspring_genomes: list[tuple[list[float], list[int]]] = []
        front = extract_pareto_front(pop_cands) or pop_cands
        for _ in range(pop_size):
            p1 = front[int(rng.integers(0, len(front)))]
            p2 = pop_cands[int(rng.integers(0, len(pop_cands)))]
            r_child = [
                p1.pruning_ratios[k] if rng.random() < 0.5 else p2.pruning_ratios[k]
                for k in prune_layers
            ]
            b_child = [
                p1.bit_widths[k] if rng.random() < 0.5 else p2.bit_widths[k]
                for k in quant_layers
            ]
            # Mutation
            for j in range(len(r_child)):
                if rng.random() < 0.25:
                    r_child[j] = float(rng.choice(ratio_choices))
            for j in range(len(b_child)):
                if rng.random() < 0.25:
                    b_child[j] = int(rng.choice(bit_choices))
            offspring_genomes.append((r_child, b_child))

        offspring_cands = []
        for i, g in enumerate(offspring_genomes):
            c = _evaluate_genome(
                g,
                f"g{gen}_{i}",
                teacher,
                bundle,
                profile,
                surrogate,
                backend,
                prune_layers,
                quant_layers,
                proxy_kd_epochs=proxy_kd_epochs,
                seed=seed + gen * 100 + i,
            )
            offspring_cands.append(c)
            all_evaluated.append(c)

        combined = pop_cands + offspring_cands
        # Select next population: Pareto front first, then by accuracy
        next_front = extract_pareto_front(combined)
        remaining = [c for c in combined if c not in next_front]
        remaining.sort(key=lambda c: (not c.feasible, -c.accuracy, c.latency_ms))
        pop_cands = (next_front + remaining)[:pop_size]

    pareto = extract_pareto_front(all_evaluated)
    # Full KD fine-tune on Pareto front
    if final_kd_epochs > 0:
        example_in = torch.zeros(*bundle.input_shape, dtype=torch.float32)
        for c in pareto:
            pruned = prune_model(teacher, c.pruning_ratios, example_in)
            ft = distill_finetune(
                pruned, teacher, bundle.train_loader, task_type=bundle.task_type,
                epochs=final_kd_epochs, lr=1.5e-3, seed=seed,
            )
            q_mod = quantize_model_ptq(ft, c.bit_widths, default_bits=8)
            c.accuracy = float(evaluate_task_model(bundle, q_mod)["accuracy"])
            c.model = q_mod

    return SearchResult(
        method="nsga2",
        device_name=profile.name,
        task_name=bundle.name,
        pareto_front=pareto,
        all_candidates=all_evaluated,
        wall_time_s=time.perf_counter() - t0,
        real_measurements_used=surrogate.real_measurements_count - start_meas,
    )


def run_random_search(
    teacher: nn.Module,
    bundle: TaskBundle,
    profile: DeviceProfile,
    surrogate: SurrogateCostModel,
    backend: MeasurementBackend,
    n_evals: int = 20,
    proxy_kd_epochs: int = 1,
    seed: int = 42,
) -> SearchResult:
    """Random search baseline with equal evaluation budget."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    prune_layers, quant_layers = _get_search_layers(teacher)
    ratio_choices = [0.0, 0.25, 0.5, 0.7]
    bit_choices = _supported_bits(profile)
    start_meas = surrogate.real_measurements_count

    all_cands: list[CompressionCandidate] = []
    for i in range(n_evals):
        r = [float(rng.choice(ratio_choices)) for _ in prune_layers]
        b = [int(rng.choice(bit_choices)) for _ in quant_layers]
        all_cands.append(
            _evaluate_genome(
                (r, b), f"rand_{i}", teacher, bundle, profile, surrogate, backend,
                prune_layers, quant_layers, proxy_kd_epochs=proxy_kd_epochs, seed=seed + i,
            )
        )
    return SearchResult(
        method="random",
        device_name=profile.name,
        task_name=bundle.name,
        pareto_front=extract_pareto_front(all_cands),
        all_candidates=all_cands,
        wall_time_s=time.perf_counter() - t0,
        real_measurements_used=surrogate.real_measurements_count - start_meas,
    )


def run_rl_baseline(
    teacher: nn.Module,
    bundle: TaskBundle,
    profile: DeviceProfile,
    surrogate: SurrogateCostModel,
    backend: MeasurementBackend,
    n_evals: int = 20,
    proxy_kd_epochs: int = 1,
    seed: int = 42,
) -> SearchResult:
    """Simple REINFORCE-style policy-gradient baseline over per-layer action probabilities."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    prune_layers, quant_layers = _get_search_layers(teacher)
    ratio_choices = [0.0, 0.25, 0.5, 0.7]
    bit_choices = _supported_bits(profile)
    start_meas = surrogate.real_measurements_count

    # Logits for each layer's ratio and bit-width choices
    r_probs = np.ones((len(prune_layers), len(ratio_choices))) / len(ratio_choices)
    b_probs = np.ones((len(quant_layers), len(bit_choices))) / len(bit_choices)

    all_cands: list[CompressionCandidate] = []
    baseline_reward = 0.0
    for i in range(n_evals):
        r_idx = [
            int(rng.choice(len(ratio_choices), p=r_probs[j]))
            for j in range(len(prune_layers))
        ]
        b_idx = [int(rng.choice(len(bit_choices), p=b_probs[j])) for j in range(len(quant_layers))]
        r = [ratio_choices[k] for k in r_idx]
        b = [bit_choices[k] for k in b_idx]
        cand = _evaluate_genome(
            (r, b), f"rl_{i}", teacher, bundle, profile, surrogate, backend,
            prune_layers, quant_layers, proxy_kd_epochs=proxy_kd_epochs, seed=seed + i,
        )
        all_cands.append(cand)
        reward = (cand.accuracy - 0.005 * cand.latency_ms) if cand.feasible else -1.0
        adv = reward - baseline_reward
        baseline_reward = 0.8 * baseline_reward + 0.2 * reward
        lr = 0.15
        for j, k in enumerate(r_idx):
            r_probs[j, k] = max(0.05, r_probs[j, k] + lr * adv)
            r_probs[j] /= r_probs[j].sum()
        for j, k in enumerate(b_idx):
            b_probs[j, k] = max(0.05, b_probs[j, k] + lr * adv)
            b_probs[j] /= b_probs[j].sum()

    return SearchResult(
        method="rl_reinforce",
        device_name=profile.name,
        task_name=bundle.name,
        pareto_front=extract_pareto_front(all_cands),
        all_candidates=all_cands,
        wall_time_s=time.perf_counter() - t0,
        real_measurements_used=surrogate.real_measurements_count - start_meas,
    )
