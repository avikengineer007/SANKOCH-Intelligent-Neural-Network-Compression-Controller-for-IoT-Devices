"""Tests for structured pruning propagation, bit-packing, PTQ, KD, and sensitivity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.tasks import build_task, evaluate_task_model, train_task_model
from sankoch.analyze.sensitivity import run_sensitivity_analysis
from sankoch.compress.pruning import prune_model
from sankoch.compress.quantization import (
    distill_finetune,
    pack_bits,
    quantize_model_ptq,
    unpack_bits,
)


def test_structured_pruning_dependency_propagation() -> None:
    bundle = build_task("kws", seed=42)
    x = torch.zeros(*bundle.input_shape)
    pruned = prune_model(bundle.model, {"stem.0": 0.5, "dw1.3": 0.25}, x, criterion="l1")
    # Forward pass must succeed after channel propagation through BN, DWConv, and Linear
    with torch.no_grad():
        out = pruned(x)
    assert out.shape == (1, 12)
    orig_params = sum(p.numel() for p in bundle.model.parameters())
    new_params = sum(p.numel() for p in pruned.parameters())
    assert new_params < orig_params


@pytest.mark.parametrize("bit_width", [8, 6, 4, 2])
def test_fixed_length_bit_pack_unpack_roundtrip(bit_width: int) -> None:
    qmax = (1 << (bit_width - 1)) - 1
    qmin = -qmax
    rng = np.random.default_rng(7)
    arr = rng.integers(qmin, qmax + 1, size=37, dtype=np.int32)
    packed = pack_bits(arr, bit_width)
    unpacked = unpack_bits(packed, len(arr), bit_width)
    np.testing.assert_array_equal(arr, unpacked)


def test_ptq_and_kd_on_kws(tmp_path: Path) -> None:
    bundle = build_task("kws", seed=42)
    teacher = train_task_model(bundle, epochs=8, seed=42)
    x = torch.zeros(*bundle.input_shape)
    pruned = prune_model(teacher, {"stem.0": 0.25}, x)
    student = distill_finetune(pruned, teacher, bundle.train_loader, epochs=4, seed=42)
    q_student = quantize_model_ptq(student, default_bits=8)
    acc = evaluate_task_model(bundle, q_student)["accuracy"]
    assert acc >= 0.85

    sens_json = tmp_path / "sens.json"
    sens_png = tmp_path / "sens.png"
    res = run_sensitivity_analysis(
        teacher, bundle, ratios=(0.0, 0.5), bit_widths=(8, 4),
        cache_path=sens_json, heatmap_path=sens_png,
    )
    assert sens_json.is_file()
    assert sens_png.is_file()
    assert "pruning_accuracy_drop" in res
