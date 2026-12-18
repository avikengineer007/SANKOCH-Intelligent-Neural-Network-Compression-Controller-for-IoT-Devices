"""Per-layer sensitivity analysis for pruning ratios and bit-widths."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import torch
import torch.nn as nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks.tasks import TaskBundle, evaluate_task_model
from sankoch.compress.pruning import prune_model
from sankoch.compress.quantization import quantize_model_ptq


def run_sensitivity_analysis(
    model: nn.Module,
    bundle: TaskBundle,
    ratios: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75),
    bit_widths: tuple[int, ...] = (8, 6, 4),
    cache_path: Path | None = None,
    heatmap_path: Path | None = None,
) -> dict[str, Any]:
    """Measure per-layer accuracy drop across pruning ratios and bit-widths."""
    if cache_path is not None and cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    base_metrics = evaluate_task_model(bundle, model)
    base_acc = float(base_metrics["accuracy"])
    example_input = torch.zeros(*bundle.input_shape, dtype=torch.float32)

    prunable_layers = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Conv2d) and not (mod.groups == mod.in_channels and mod.groups > 1)
    ]
    quant_layers = [
        name for name, mod in model.named_modules() if isinstance(mod, (nn.Conv2d, nn.Linear))
    ]

    pruning_drops: dict[str, dict[str, float]] = {}
    for layer_name in prunable_layers:
        pruning_drops[layer_name] = {}
        for r in ratios:
            if r == 0.0:
                pruning_drops[layer_name][str(r)] = 0.0
                continue
            p_mod = prune_model(model, {layer_name: r}, example_input)
            acc = float(evaluate_task_model(bundle, p_mod)["accuracy"])
            pruning_drops[layer_name][str(r)] = round(base_acc - acc, 4)

    quant_drops: dict[str, dict[str, float]] = {}
    for layer_name in quant_layers:
        quant_drops[layer_name] = {}
        for bw in bit_widths:
            q_mod = quantize_model_ptq(model, {layer_name: bw}, default_bits=32)
            acc = float(evaluate_task_model(bundle, q_mod)["accuracy"])
            quant_drops[layer_name][str(bw)] = round(base_acc - acc, 4)

    result: dict[str, Any] = {
        "task": bundle.name,
        "baseline_accuracy": base_acc,
        "pruning_ratios": list(ratios),
        "bit_widths": list(bit_widths),
        "pruning_accuracy_drop": pruning_drops,
        "quant_accuracy_drop": quant_drops,
    }

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if heatmap_path is not None and prunable_layers:
        _save_sensitivity_heatmap(pruning_drops, ratios, heatmap_path)

    return result


def _save_sensitivity_heatmap(
    pruning_drops: dict[str, dict[str, float]],
    ratios: tuple[float, ...],
    out_path: Path,
) -> None:
    layers = list(pruning_drops.keys())
    matrix = [[pruning_drops[lyr][str(r)] for r in ratios] for lyr in layers]

    fig, ax = plt.subplots(figsize=(6, max(2.5, 0.55 * len(layers))))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(ratios)))
    ax.set_xticklabels([f"{int(r * 100)}%" for r in ratios])
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels(layers)
    ax.set_xlabel("Channel Pruning Ratio")
    ax.set_title("Per-Layer Pruning Sensitivity (Accuracy Drop)")
    fig.colorbar(im, ax=ax, label="Accuracy Drop")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
