"""Tests for model graph extraction (MACs/params against hand-computed values) and baselines."""

from __future__ import annotations

import torch.nn as nn

from benchmarks.tasks import build_task, evaluate_task_model, train_task_model
from sankoch.analyze.graph import extract_model_graph


def test_tiny_conv_linear_hand_computed_stats() -> None:
    """Verify MACs and params match exact hand-computed values on a tiny network."""
    # Input: (1, 2, 4, 4)
    # Conv2d(2, 3, kernel=3, padding=1, bias=False) -> output (1, 3, 4, 4)
    #   params = 3 * 2 * 3 * 3 = 54
    #   macs = 3 * 4 * 4 * 2 * 3 * 3 = 864
    # ReLU() -> 0 params, 0 macs
    # Flatten() -> output (1, 48)
    # Linear(48, 5, bias=True) -> output (1, 5)
    #   params = 48 * 5 + 5 = 245
    #   macs = 48 * 5 = 240
    # Total params = 299, Total MACs = 1104
    net = nn.Sequential(
        nn.Conv2d(2, 3, kernel_size=3, padding=1, bias=False),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(48, 5, bias=True),
    )
    graph = extract_model_graph(net, (1, 2, 4, 4), name="tiny", bit_width=32)
    assert graph.total_params == 299
    assert graph.total_macs == 1104
    assert graph.total_weight_bytes == 299 * 4


def test_depthwise_conv_detected() -> None:
    net = nn.Sequential(
        nn.Conv2d(8, 8, kernel_size=3, padding=1, groups=8, bias=False),
    )
    graph = extract_model_graph(net, (1, 8, 6, 6), name="dw")
    assert graph.layers[0].op_type == "DepthwiseConv2d"
    # params = 8 * 1 * 3 * 3 = 72; macs = 8 * 6 * 6 * 1 * 3 * 3 = 2592
    assert graph.total_params == 72
    assert graph.total_macs == 2592


def test_kws_baseline_trains_and_evaluates() -> None:
    bundle = build_task("kws", seed=7)
    model = train_task_model(bundle, epochs=5, seed=7)
    metrics = evaluate_task_model(bundle, model)
    assert metrics["accuracy"] > 0.5
    assert len(metrics["per_class_accuracy"]) == 12
