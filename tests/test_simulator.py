"""Tests for AnalyticalSimulator and MeasurementBackend."""

from __future__ import annotations

import pytest
import torch.nn as nn

from sankoch.analyze.graph import extract_model_graph
from sankoch.profile.backends import RenodeQemuBackend, SerialBoardBackend, SimulatorBackend
from sankoch.profile.device import load_device_profile
from sankoch.profile.simulator import AnalyticalSimulator


def _make_two_nets() -> tuple[nn.Module, nn.Module]:
    small = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 8 * 8, 4)
    )
    large = nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(32 * 8 * 8, 4)
    )
    return small, large


def test_monotonicity_macs_and_bitwidth() -> None:
    profile = load_device_profile("rp2040")
    sim = AnalyticalSimulator(profile, noise_std=0.0, seed=42)
    small, large = _make_two_nets()

    g_small = extract_model_graph(small, (1, 1, 8, 8), bit_width=8)
    g_large = extract_model_graph(large, (1, 1, 8, 8), bit_width=8)
    res_small = sim.simulate(g_small)
    res_large = sim.simulate(g_large)

    assert res_large.latency_ms > res_small.latency_ms
    assert res_large.energy_mj > res_small.energy_mj

    g_int8 = extract_model_graph(large, (1, 1, 8, 8), bit_width=8)
    g_int4 = extract_model_graph(large, (1, 1, 8, 8), bit_width=4)
    assert sim.simulate(g_int4).flash_bytes < sim.simulate(g_int8).flash_bytes


def test_thermal_throttling_increases_latency() -> None:
    profile = load_device_profile("esp32-s3")
    net, _ = _make_two_nets()
    graph = extract_model_graph(net, (1, 1, 8, 8), bit_width=8)

    cool = AnalyticalSimulator(profile, temperature_c=30.0).simulate(graph)
    hot = AnalyticalSimulator(profile, temperature_c=84.0).simulate(graph)
    assert hot.effective_mhz < cool.effective_mhz
    assert hot.latency_ms > cool.latency_ms


def test_noise_reproducibility_with_seed() -> None:
    profile = load_device_profile("stm32f4")
    net, _ = _make_two_nets()
    graph = extract_model_graph(net, (1, 1, 8, 8), bit_width=8)

    r1 = SimulatorBackend(profile, noise_std=0.05, seed=123).measure_all(graph)
    r2 = SimulatorBackend(profile, noise_std=0.05, seed=123).measure_all(graph)
    assert r1.latency_ms == r2.latency_ms
    assert r1.energy_mj == r2.energy_mj


def test_hardware_stubs_raise_not_implemented() -> None:
    net, _ = _make_two_nets()
    graph = extract_model_graph(net, (1, 1, 8, 8), bit_width=8)
    with pytest.raises(NotImplementedError):
        SerialBoardBackend("COM3").measure_latency(graph)
    with pytest.raises(NotImplementedError):
        RenodeQemuBackend("stm32f4").measure_all(graph)
