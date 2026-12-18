"""Tests for SurrogateCostModel accuracy and active-learning hook."""

from __future__ import annotations

from benchmarks.tasks import build_task
from sankoch.analyze.graph import extract_model_graph
from sankoch.cost.surrogate import SurrogateCostModel
from sankoch.profile.backends import SimulatorBackend
from sankoch.profile.device import load_device_profile


def test_surrogate_fit_and_mape() -> None:
    profile = load_device_profile("rp2040")
    backend = SimulatorBackend(profile, noise_std=0.01, seed=42)
    bundle = build_task("kws", seed=42)
    graph = extract_model_graph(bundle.model, bundle.input_shape, bit_width=8)

    surrogate = SurrogateCostModel(uncertainty_threshold=0.25, seed=42)
    metrics = surrogate.fit_from_backend(graph, profile, backend, budget=120)

    assert metrics["latency_mape_pct"] < 10.0
    assert metrics["energy_mape_pct"] < 10.0
    assert metrics["peak_ram_mape_pct"] < 10.0

    pred = surrogate.predict(graph, profile)
    assert pred.latency_ms > 0
    assert pred.energy_mj > 0


def test_surrogate_active_learning_hook_triggers_on_low_threshold() -> None:
    profile = load_device_profile("esp32-s3")
    backend = SimulatorBackend(profile, noise_std=0.02, seed=7)
    bundle = build_task("kws", seed=7)
    graph = extract_model_graph(bundle.model, bundle.input_shape, bit_width=8)

    # Set threshold to 0.0 so any non-zero ensemble std triggers real measurement
    surrogate = SurrogateCostModel(uncertainty_threshold=0.0, seed=7)
    surrogate.fit_from_backend(graph, profile, backend, budget=40)
    before = surrogate.real_measurements_count
    pred = surrogate.predict_or_measure(graph, profile, backend=backend)
    assert pred.used_real_measurement is True
    assert surrogate.real_measurements_count == before + 1
