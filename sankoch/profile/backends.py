"""Abstract MeasurementBackend and concrete Simulator / hardware stub adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from sankoch.analyze.graph import ModelGraph
from sankoch.profile.device import DeviceProfile
from sankoch.profile.simulator import AnalyticalSimulator


@dataclass
class MeasurementRecord:
    """Single hardware or simulated measurement result."""

    latency_ms: float
    energy_mj: float
    peak_ram_bytes: int
    flash_bytes: int
    source: str  # "simulator", "serial", "renode"


class MeasurementBackend(ABC):
    """Abstract interface for measuring latency, energy, and peak RAM."""

    @abstractmethod
    def measure_latency(self, graph: ModelGraph) -> float:
        """Return measured inference latency in milliseconds."""

    @abstractmethod
    def measure_energy(self, graph: ModelGraph) -> float:
        """Return measured energy per inference in millijoules."""

    @abstractmethod
    def measure_peak_ram(self, graph: ModelGraph) -> int:
        """Return measured peak activation RAM in bytes."""

    @abstractmethod
    def measure_all(
        self, graph: ModelGraph, planned_peak_ram_bytes: int | None = None
    ) -> MeasurementRecord:
        """Measure latency, energy, peak RAM, and flash in one pass."""


class SimulatorBackend(MeasurementBackend):
    """Analytical simulator backend (no hardware required)."""

    def __init__(
        self,
        profile: DeviceProfile,
        temperature_c: float = 35.0,
        noise_std: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.sim = AnalyticalSimulator(
            profile=profile,
            temperature_c=temperature_c,
            noise_std=noise_std,
            seed=seed,
        )

    def measure_latency(self, graph: ModelGraph) -> float:
        return self.sim.simulate(graph).latency_ms

    def measure_energy(self, graph: ModelGraph) -> float:
        return self.sim.simulate(graph).energy_mj

    def measure_peak_ram(self, graph: ModelGraph) -> int:
        return self.sim.simulate(graph).peak_ram_bytes

    def measure_all(
        self, graph: ModelGraph, planned_peak_ram_bytes: int | None = None
    ) -> MeasurementRecord:
        res = self.sim.simulate(graph, planned_peak_ram_bytes=planned_peak_ram_bytes)
        return MeasurementRecord(
            latency_ms=res.latency_ms,
            energy_mj=res.energy_mj,
            peak_ram_bytes=res.peak_ram_bytes,
            flash_bytes=res.flash_bytes,
            source="simulator",
        )


class SerialBoardBackend(MeasurementBackend):
    """Stub adapter for real MCU boards over UART/SWD (untested on hardware).

    Protocol:
      1. Flash compiled `.sbundle` / firmware binary via probe/esptool/picotool.
      2. Send `MEASURE\\n` over serial at `baudrate`.
      3. Parse JSON line: `{"latency_ms": ..., "energy_mj": ..., "peak_ram_bytes": ...}`.
    """

    def __init__(self, port: str, baudrate: int = 115200) -> None:
        self.port = port
        self.baudrate = baudrate

    def measure_latency(self, graph: ModelGraph) -> float:
        raise NotImplementedError(
            f"SerialBoardBackend({self.port}) is a hardware stub and is untested on hardware."
        )

    def measure_energy(self, graph: ModelGraph) -> float:
        raise NotImplementedError(
            f"SerialBoardBackend({self.port}) is a hardware stub and is untested on hardware."
        )

    def measure_peak_ram(self, graph: ModelGraph) -> int:
        raise NotImplementedError(
            f"SerialBoardBackend({self.port}) is a hardware stub and is untested on hardware."
        )

    def measure_all(
        self, graph: ModelGraph, planned_peak_ram_bytes: int | None = None
    ) -> MeasurementRecord:
        raise NotImplementedError(
            f"SerialBoardBackend({self.port}) is a hardware stub and is untested on hardware."
        )


class RenodeQemuBackend(MeasurementBackend):
    """Stub adapter for Renode / QEMU cycle-accurate emulation (untested on hardware).

    Protocol:
      1. Launch Renode/QEMU with target `.resc` / machine config and ELF binary.
      2. Read DWT->CYCCNT / emulator cycle counter and stack/arena high-water mark.
    """

    def __init__(self, machine: str = "stm32f4") -> None:
        self.machine = machine

    def measure_latency(self, graph: ModelGraph) -> float:
        raise NotImplementedError(
            f"RenodeQemuBackend({self.machine}) is an emulator stub and is not connected."
        )

    def measure_energy(self, graph: ModelGraph) -> float:
        raise NotImplementedError(
            f"RenodeQemuBackend({self.machine}) is an emulator stub and is not connected."
        )

    def measure_peak_ram(self, graph: ModelGraph) -> int:
        raise NotImplementedError(
            f"RenodeQemuBackend({self.machine}) is an emulator stub and is not connected."
        )

    def measure_all(
        self, graph: ModelGraph, planned_peak_ram_bytes: int | None = None
    ) -> MeasurementRecord:
        raise NotImplementedError(
            f"RenodeQemuBackend({self.machine}) is an emulator stub and is not connected."
        )
