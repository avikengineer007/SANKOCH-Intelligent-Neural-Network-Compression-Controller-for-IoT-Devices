"""Analytical IoT/MCU device simulator for latency, energy, flash, and peak RAM."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sankoch.analyze.graph import LayerInfo, ModelGraph
from sankoch.profile.device import DeviceProfile, DType


def bit_width_to_dtype(bit_width: int) -> DType:
    """Map integer bit-width to the closest DeviceProfile DType."""
    if bit_width >= 32:
        return "fp32"
    if bit_width >= 16:
        return "fp16"
    if bit_width >= 8:
        return "int8"
    if bit_width >= 6:
        return "int6"
    if bit_width >= 4:
        return "int4"
    return "int2"


@dataclass
class LayerSimResult:
    """Simulated hardware cost for a single layer."""

    name: str
    cycles: float
    latency_ms: float
    energy_mj: float
    flash_bytes: int
    activation_bytes: int


@dataclass
class SimResult:
    """Aggregate simulated hardware cost for a ModelGraph on a DeviceProfile."""

    device_name: str
    total_cycles: float
    latency_ms: float
    energy_mj: float
    flash_bytes: int
    peak_ram_bytes: int
    fits_flash: bool
    fits_ram: bool
    fits_latency: bool
    effective_mhz: float
    layers: list[LayerSimResult]

    @property
    def is_feasible(self) -> bool:
        return self.fits_flash and self.fits_ram


class AnalyticalSimulator:
    """Analytical hardware cost model with bandwidth penalty, thermal throttling, and noise."""

    def __init__(
        self,
        profile: DeviceProfile,
        temperature_c: float = 35.0,
        noise_std: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.profile = profile
        self.temperature_c = temperature_c
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)

    def effective_cpu_mhz(self, temperature_c: float | None = None) -> float:
        """Compute effective CPU frequency after thermal throttling."""
        temp = self.temperature_c if temperature_c is None else temperature_c
        limit = self.profile.thermal_limit_c
        throttle_start = limit - 15.0
        if temp <= throttle_start:
            return self.profile.cpu_mhz
        if temp >= limit:
            return self.profile.cpu_mhz * 0.45
        frac = (temp - throttle_start) / 15.0
        scale = 1.0 - 0.55 * frac
        return self.profile.cpu_mhz * scale

    def _macs_per_cycle(self, dtype: DType) -> float:
        """Effective MACs/cycle accounting for FPU/SIMD and bit-packing overhead."""
        if dtype == "fp32":
            return 0.85 if self.profile.has_fpu else 0.06
        if dtype == "fp16":
            return 1.2 if self.profile.has_fpu else 0.1
        if dtype == "int8":
            return 2.5 if self.profile.has_simd else 0.55
        if dtype == "int6":
            # Bit-unpacking overhead unless specialized
            return 1.8 if self.profile.has_simd else 0.45
        if dtype == "int4":
            return 2.0 if self.profile.has_simd else 0.48
        return 1.5 if self.profile.has_simd else 0.4

    def _energy_per_mac_nj(self, dtype: DType) -> float:
        if dtype in self.profile.energy_per_mac_nj:
            return self.profile.energy_per_mac_nj[dtype]
        # Fallback to int8 or fp32 scaled
        if "int8" in self.profile.energy_per_mac_nj:
            return self.profile.energy_per_mac_nj["int8"] * (1.2 if dtype != "fp32" else 4.0)
        return next(iter(self.profile.energy_per_mac_nj.values()))

    def simulate_layer(
        self, layer: LayerInfo, eff_mhz: float
    ) -> LayerSimResult:
        """Estimate cycles, latency, energy, and memory for a single layer."""
        dtype = bit_width_to_dtype(layer.bit_width)
        macs_per_cycle = self._macs_per_cycle(dtype)

        # Compute cycles + memory-bandwidth/cache penalty when layer working set is large
        compute_cycles = layer.macs / max(macs_per_cycle, 1e-6)
        # Overhead for activation load/store & loop control
        act_elems = max(1, layer.activation_bytes)
        mem_cycles = act_elems * 0.5
        working_set = layer.weight_bytes + layer.activation_bytes
        if working_set > self.profile.ram_bytes * 0.25:
            # Bandwidth / flash-XIP stall penalty
            mem_cycles *= 1.35

        total_cycles = compute_cycles + mem_cycles
        latency_ms = total_cycles / (eff_mhz * 1000.0)

        # Energy: dynamic MAC energy + static active power during inference
        mac_energy_mj = (layer.macs * self._energy_per_mac_nj(dtype)) * 1e-6
        static_energy_mj = self.profile.active_power_mw * (latency_ms / 1000.0)
        energy_mj = mac_energy_mj + static_energy_mj

        return LayerSimResult(
            name=layer.name,
            cycles=total_cycles,
            latency_ms=latency_ms,
            energy_mj=energy_mj,
            flash_bytes=layer.weight_bytes,
            activation_bytes=layer.activation_bytes,
        )

    def simulate(
        self,
        graph: ModelGraph,
        planned_peak_ram_bytes: int | None = None,
        temperature_c: float | None = None,
    ) -> SimResult:
        """Simulate the full ModelGraph on the target DeviceProfile."""
        eff_mhz = self.effective_cpu_mhz(temperature_c)
        layer_results: list[LayerSimResult] = []
        total_cycles = 0.0
        total_latency_ms = 0.0
        total_energy_mj = 0.0
        total_flash_bytes = 0

        for layer in graph.layers:
            lr = self.simulate_layer(layer, eff_mhz)
            layer_results.append(lr)
            total_cycles += lr.cycles
            total_latency_ms += lr.latency_ms
            total_energy_mj += lr.energy_mj
            total_flash_bytes += lr.flash_bytes

        # Add small fixed runtime overhead (~8 KB code/metadata, 2 KB stack)
        runtime_flash_overhead = 8192
        runtime_ram_overhead = 2048
        flash_bytes = total_flash_bytes + runtime_flash_overhead
        peak_ram = (
            planned_peak_ram_bytes
            if planned_peak_ram_bytes is not None
            else graph.peak_activation_bytes
        ) + runtime_ram_overhead

        if self.noise_std > 0.0:
            lat_noise = float(self.rng.normal(1.0, self.noise_std))
            eng_noise = float(self.rng.normal(1.0, self.noise_std))
            total_latency_ms = max(1e-4, total_latency_ms * lat_noise)
            total_energy_mj = max(1e-6, total_energy_mj * eng_noise)

        return SimResult(
            device_name=self.profile.name,
            total_cycles=total_cycles,
            latency_ms=total_latency_ms,
            energy_mj=total_energy_mj,
            flash_bytes=flash_bytes,
            peak_ram_bytes=peak_ram,
            fits_flash=flash_bytes <= self.profile.flash_bytes,
            fits_ram=peak_ram <= self.profile.ram_bytes,
            fits_latency=total_latency_ms <= self.profile.latency_budget_ms,
            effective_mhz=eff_mhz,
            layers=layer_results,
        )
