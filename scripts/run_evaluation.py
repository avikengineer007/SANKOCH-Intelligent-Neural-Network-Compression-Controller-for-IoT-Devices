"""End-to-end evaluation across 4 tasks x 3 devices + ablations, writing results/evaluation.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.tasks import build_task, evaluate_task_model, train_task_model
from sankoch.analyze.graph import extract_model_graph
from sankoch.controller_sim.controller import LadderRung
from sankoch.controller_sim.scenarios import (
    generate_scenario,
    run_controller_simulation,
    run_static_baseline,
)
from sankoch.cost.surrogate import SurrogateCostModel
from sankoch.memplan.arena import plan_model_arena
from sankoch.profile.backends import SimulatorBackend
from sankoch.profile.device import load_device_profile
from sankoch.search.nsga2 import run_nsga2_search, run_random_search, run_rl_baseline
from sankoch.verify.verifier import verify_candidate

TASKS = ("kws", "vww", "cifar10", "anomaly")
DEVICES = ("rp2040", "esp32-s3", "stm32f4")


def main() -> None:
    seed = 42
    matrix_rows: list[dict[str, Any]] = []

    for task_name in TASKS:
        bundle = build_task(task_name, seed=seed)
        teacher = train_task_model(bundle, epochs=8, seed=seed)
        base_metrics = evaluate_task_model(bundle, teacher)
        base_acc = float(base_metrics["accuracy"])
        fp32_graph = extract_model_graph(teacher, bundle.input_shape, bit_width=32)
        fp32_flash = fp32_graph.total_weight_bytes + 8192
        fp32_ram = fp32_graph.peak_activation_bytes + 2048

        for dev_name in DEVICES:
            prof = load_device_profile(dev_name)
            backend = SimulatorBackend(prof, seed=seed)
            int8_graph = extract_model_graph(teacher, bundle.input_shape, bit_width=8)
            surrogate = SurrogateCostModel(seed=seed)
            surr_metrics = surrogate.fit_from_backend(int8_graph, prof, backend, budget=120)

            search_res = run_nsga2_search(
                teacher, bundle, prof, surrogate, backend,
                pop_size=8, generations=2, proxy_kd_epochs=1, final_kd_epochs=2, seed=seed,
            )
            if search_res.pareto_front:
                best = max(search_res.pareto_front, key=lambda c: c.accuracy)
                assert best.model is not None
                ver = verify_candidate(best.candidate_id, best.model, teacher, bundle)
                best_acc = ver.accuracy
                worst_drop = ver.worst_class_drop
                flash_red = fp32_flash / max(best.flash_bytes, 1)
                ram_red = fp32_ram / max(best.peak_ram_bytes, 1)
                best_lat = best.latency_ms
                best_eng = best.energy_mj
                best_flash = best.flash_bytes
                best_ram = best.peak_ram_bytes
            else:
                best_acc = 0.0
                worst_drop = 1.0
                flash_red = 1.0
                ram_red = 1.0
                best_lat = 0.0
                best_eng = 0.0
                best_flash = fp32_flash
                best_ram = fp32_ram

            matrix_rows.append(
                {
                    "task": task_name,
                    "device": dev_name,
                    "fp32_acc": round(base_acc, 4),
                    "fp32_flash_bytes": fp32_flash,
                    "fp32_ram_bytes": fp32_ram,
                    "pareto_count": len(search_res.pareto_front),
                    "best_acc": round(best_acc, 4),
                    "worst_class_drop": round(worst_drop, 4),
                    "comp_flash_bytes": best_flash,
                    "comp_ram_bytes": best_ram,
                    "flash_reduction_x": round(flash_red, 2),
                    "ram_reduction_x": round(ram_red, 2),
                    "sim_latency_ms": round(best_lat, 3),
                    "sim_energy_mj": round(best_eng, 4),
                    "surrogate_lat_mape_pct": surr_metrics["latency_mape_pct"],
                    "search_wall_s": round(search_res.wall_time_s, 2),
                }
            )

    # Ablations on kws x rp2040
    kws_bundle = build_task("kws", seed=seed)
    kws_teacher = train_task_model(kws_bundle, epochs=8, seed=seed)
    rp_prof = load_device_profile("rp2040")
    rp_backend = SimulatorBackend(rp_prof, seed=seed)
    kws_graph = extract_model_graph(kws_teacher, kws_bundle.input_shape, bit_width=8)
    kws_surr = SurrogateCostModel(seed=seed)
    kws_surr.fit_from_backend(kws_graph, rp_prof, rp_backend, budget=120)

    nsga_ab = run_nsga2_search(
        kws_teacher, kws_bundle, rp_prof, kws_surr, rp_backend,
        pop_size=8, generations=2, proxy_kd_epochs=1, final_kd_epochs=1, seed=seed,
    )
    rand_ab = run_random_search(
        kws_teacher, kws_bundle, rp_prof, kws_surr, rp_backend,
        n_evals=16, proxy_kd_epochs=1, seed=seed,
    )
    rl_ab = run_rl_baseline(
        kws_teacher, kws_bundle, rp_prof, kws_surr, rp_backend,
        n_evals=16, proxy_kd_epochs=1, seed=seed,
    )

    mem_plan = plan_model_arena(kws_graph, fuse_conv_bn_relu=True)

    # Controller ablation on thermal_spike
    ladder = [
        LadderRung(0, "survival", 20_000, 16_000, 15.0, 0.7, 0.90, 0.1),
        LadderRung(1, "balanced", 32_000, 32_000, 35.0, 1.4, 0.97, 0.2),
        LadderRung(2, "full", 48_000, 64_000, 75.0, 2.8, 1.00, 0.3),
    ]
    trace = generate_scenario("thermal_spike", steps=100, base_ram_bytes=120_000, seed=seed)
    ctrl_rule = run_controller_simulation(ladder, trace, deadline_ms=100.0, policy="rule")
    ctrl_casc = run_controller_simulation(ladder, trace, deadline_ms=100.0, policy="cascade")
    ctrl_band = run_controller_simulation(ladder, trace, deadline_ms=100.0, policy="bandit")
    static_full = run_static_baseline(ladder[-1], trace, deadline_ms=100.0)

    payload = {
        "matrix": matrix_rows,
        "ablations": {
            "search_comparison": [
                {
                    "method": "nsga2",
                    "pareto_count": len(nsga_ab.pareto_front),
                    "wall_s": round(nsga_ab.wall_time_s, 2),
                },
                {
                    "method": "random",
                    "pareto_count": len(rand_ab.pareto_front),
                    "wall_s": round(rand_ab.wall_time_s, 2),
                },
                {
                    "method": "rl_reinforce",
                    "pareto_count": len(rl_ab.pareto_front),
                    "wall_s": round(rl_ab.wall_time_s, 2),
                },
            ],
            "memory_planner_kws_int8": {
                "naive_bytes": mem_plan.naive_bytes,
                "planned_arena_bytes": mem_plan.arena_bytes,
                "savings_ratio": mem_plan.savings_ratio,
                "fused_ops": mem_plan.fused_ops_count,
            },
            "controller_thermal_spike": {
                "static_full": static_full.__dict__,
                "rule": ctrl_rule.__dict__,
                "cascade": ctrl_casc.__dict__,
                "bandit": ctrl_band.__dict__,
            },
        },
    }

    out_json = Path("results/evaluation.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_results_md(payload, Path("docs/results.md"))
    print(f"Wrote {out_json} and docs/results.md")


def _write_results_md(payload: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# SANKOCH Evaluation Results (v0.1.0)",
        "",
        "All latency/energy numbers below are **simulated** via `AnalyticalSimulator` "
        "(real hardware backends are stubs and marked untested on hardware). "
        "All benchmarks use deterministic synthetic MLPerf-Tiny-style proxy datasets.",
        "",
        "## 1. End-to-End Matrix (4 Tasks × 3 Devices)",
        "",
        "| Task | Device | FP32 Acc | Best Comp Acc | Worst-Class Drop | "
        "Flash Red. | RAM Red. | Sim Latency (ms) | Surr. Lat MAPE (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["matrix"]:
        lines.append(
            f"| {r['task']} | {r['device']} | {r['fp32_acc']:.3f} | {r['best_acc']:.3f} | "
            f"{r['worst_class_drop']:.3f} | {r['flash_reduction_x']}x | {r['ram_reduction_x']}x | "
            f"{r['sim_latency_ms']:.2f} | {r['surrogate_lat_mape_pct']:.2f}% |"
        )

    ab = payload["ablations"]
    mp = ab["memory_planner_kws_int8"]
    lines.extend(
        [
            "",
            "## 2. Ablations (`kws` on `rp2040`)",
            "",
            "### Search Methods",
            "| Method | Pareto Variants | Wall Time (s) |",
            "|---|---:|---:|",
        ]
    )
    for s in ab["search_comparison"]:
        lines.append(f"| {s['method']} | {s['pareto_count']} | {s['wall_s']:.2f} |")

    lines.extend(
        [
            "",
            "### Tensor-Arena Memory Planner (`kws` INT8)",
            f"- Naive activation sum: `{mp['naive_bytes']} B`",
            f"- Planned arena size: `{mp['planned_arena_bytes']} B` "
            f"(`{mp['savings_ratio']}x` reduction, `{mp['fused_ops']}` fused ops)",
            "",
            "### Online Controller vs. Static (`thermal_spike`, 100 steps)",
            "| Policy | Deadline Violations | Total Energy (mJ) | Mean Acc | Switches |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key in ("static_full", "rule", "cascade", "bandit"):
        m = ab["controller_thermal_spike"][key]
        lines.append(
            f"| {m['name']} | {m['deadline_violations']} | {m['total_energy_mj']:.2f} | "
            f"{m['mean_accuracy']:.4f} | {m['switches']} |"
        )
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
