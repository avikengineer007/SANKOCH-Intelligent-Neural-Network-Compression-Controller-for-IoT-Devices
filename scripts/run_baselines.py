"""Run FP32 baseline benchmarks across all four tasks and write results/baselines.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.tasks import build_task, evaluate_task_model, train_task_model
from sankoch.analyze.graph import extract_model_graph

TASKS = ("kws", "vww", "cifar10", "anomaly")


def main() -> None:
    results: dict[str, object] = {}
    for task_name in TASKS:
        bundle = build_task(task_name, seed=42)
        model = train_task_model(bundle, epochs=10, seed=42)
        metrics = evaluate_task_model(bundle, model)
        graph = extract_model_graph(model, bundle.input_shape, name=task_name, bit_width=32)
        results[task_name] = {
            "dataset_note": bundle.dataset_note,
            "task_type": bundle.task_type,
            "metrics": metrics,
            "graph": graph.summary(),
        }

    out_path = Path("results/baselines.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    for k, v in results.items():
        acc = v["metrics"]["accuracy"]  # type: ignore[index]
        g = v["graph"]  # type: ignore[index]
        print(
            f"  {k:8s}: acc={acc:.3f}, params={g['total_params']:,}, "
            f"macs={g['total_macs']:,}, flash={g['total_weight_bytes']:,}B, "
            f"peak_ram={g['peak_activation_bytes']:,}B"
        )


if __name__ == "__main__":
    main()
