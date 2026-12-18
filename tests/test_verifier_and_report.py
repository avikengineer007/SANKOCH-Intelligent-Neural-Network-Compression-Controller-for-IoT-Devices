"""Tests for verification gates, ECE, robustness, and HTML report generation."""

from __future__ import annotations

from pathlib import Path

import torch

from benchmarks.tasks import build_task, train_task_model
from reports.html_report import generate_html_report
from sankoch.compress.pruning import prune_model
from sankoch.compress.quantization import quantize_model_ptq
from sankoch.verify.verifier import GateConfig, verify_candidate, verify_quant_equivalence


def test_gates_reject_over_compressed_model(tmp_path: Path) -> None:
    bundle = build_task("kws", seed=42)
    teacher = train_task_model(bundle, epochs=8, seed=42)
    x = torch.zeros(*bundle.input_shape)

    # Deliberately over-compress (85% pruning + 2-bit quant without fine-tuning)
    over_pruned = prune_model(teacher, {"stem.0": 0.85, "dw1.3": 0.85, "dw2.3": 0.85}, x)
    bad_model = quantize_model_ptq(over_pruned, default_bits=2)

    gates = GateConfig(max_overall_drop=0.05, max_worst_class_drop=0.15)
    bad_rep = verify_candidate("over_compressed", bad_model, teacher, bundle, gates=gates)
    assert bad_rep.passed is False
    assert len(bad_rep.rejection_reasons) >= 1

    good_rep = verify_candidate("teacher_copy", teacher, teacher, bundle, gates=gates)
    assert good_rep.passed is True

    out_html = generate_html_report(
        "kws", "rp2040", [good_rep.to_dict(), bad_rep.to_dict()], tmp_path / "report.html"
    )
    assert out_html.is_file()
    content = out_html.read_text(encoding="utf-8")
    assert "PASS" in content
    assert "REJECT" in content


def test_quant_equivalence() -> None:
    bundle = build_task("kws", seed=42)
    q1 = quantize_model_ptq(bundle.model, default_bits=8)
    q2 = quantize_model_ptq(bundle.model, default_bits=8)
    x = torch.randn(*bundle.input_shape)
    ok, diff = verify_quant_equivalence(q1, q2, x)
    assert ok is True
    assert diff == 0.0
