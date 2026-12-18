"""Deterministic stress scenario generator and controller vs. static comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from sankoch.controller_sim.controller import (
    LadderRung,
    PolicyType,
    RuntimeController,
    Telemetry,
)

ScenarioName = Literal[
    "battery_drain",
    "thermal_spike",
    "ram_contention",
    "noisy_burst",
    "distribution_shift",
    "adversarial_drain",
]


@dataclass
class SimMetrics:
    """Summary metrics from running a scenario trace."""

    name: str
    steps: int
    deadline_violations: int
    total_energy_mj: float
    mean_accuracy: float
    switches: int
    drift_alerts: int


def generate_scenario(
    scenario: ScenarioName,
    steps: int = 100,
    base_ram_bytes: int = 200_000,
    seed: int = 42,
) -> list[Telemetry]:
    """Generate a deterministic telemetry trace for a stress scenario."""
    rng = np.random.default_rng(seed)
    trace: list[Telemetry] = []
    for t in range(steps):
        battery = 100.0 - (t / max(steps - 1, 1)) * 85.0
        free_ram = base_ram_bytes
        temp = 36.0 + float(rng.normal(0.0, 0.5))
        conf = float(np.clip(0.88 + rng.normal(0.0, 0.05), 0.1, 0.99))
        feat_mean = float(rng.normal(0.0, 0.2))

        if scenario == "thermal_spike" and 30 <= t <= 65:
            temp = 74.0 + 8.0 * np.sin((t - 30) / 35.0 * np.pi)
        elif scenario == "ram_contention" and 25 <= t <= 60:
            free_ram = int(base_ram_bytes * 0.35)
        elif scenario == "noisy_burst" and 35 <= t <= 55:
            conf = float(np.clip(0.55 + rng.normal(0.0, 0.08), 0.1, 0.99))
        elif scenario == "distribution_shift" and t >= 50:
            feat_mean = float(3.5 + rng.normal(0.0, 0.3))
        elif scenario == "adversarial_drain":
            # Attacker crafts low-confidence / high-shift bursts every 2 steps
            conf = 0.20 if t % 2 == 0 else 0.90
            feat_mean = 5.0 if t % 2 == 0 else 0.0

        trace.append(
            Telemetry(
                step=t,
                battery_pct=max(5.0, battery),
                free_ram_bytes=free_ram,
                temperature_c=temp,
                last_latency_ms=10.0,
                confidence=conf,
                feature_mean=feat_mean,
            )
        )
    return trace


def run_controller_simulation(
    ladder: list[LadderRung],
    trace: list[Telemetry],
    deadline_ms: float,
    thermal_limit_c: float = 85.0,
    policy: PolicyType = "rule",
) -> SimMetrics:
    """Run the MAPE-K controller on a telemetry trace and collect metrics."""
    ctrl = RuntimeController(
        ladder=ladder,
        deadline_ms=deadline_ms,
        thermal_limit_c=thermal_limit_c,
        policy=policy,
    )
    violations = 0
    total_energy = 0.0
    acc_sum = 0.0
    switches = 0
    drifts = 0

    for tel in trace:
        rung, switched, drift_flag = ctrl.step(tel)
        wc_lat = ctrl.effective_wc_latency(rung, tel.temperature_c)
        if wc_lat > deadline_ms or rung.ram_bytes > tel.free_ram_bytes:
            violations += 1
        total_energy += rung.energy_mj + (rung.switch_cost_mj if switched else 0.0)
        acc_sum += rung.expected_accuracy
        if switched:
            switches += 1
        if drift_flag:
            drifts += 1

    n = max(len(trace), 1)
    return SimMetrics(
        name=f"controller_{policy}",
        steps=len(trace),
        deadline_violations=violations,
        total_energy_mj=round(total_energy, 3),
        mean_accuracy=round(acc_sum / n, 4),
        switches=switches,
        drift_alerts=drifts,
    )


def run_static_baseline(
    rung: LadderRung,
    trace: list[Telemetry],
    deadline_ms: float,
    thermal_limit_c: float = 85.0,
) -> SimMetrics:
    """Evaluate a static single-rung deployment on the same trace."""
    ctrl = RuntimeController([rung], deadline_ms=deadline_ms, thermal_limit_c=thermal_limit_c)
    violations = 0
    total_energy = 0.0
    for tel in trace:
        wc_lat = ctrl.effective_wc_latency(rung, tel.temperature_c)
        if wc_lat > deadline_ms or rung.ram_bytes > tel.free_ram_bytes:
            violations += 1
        total_energy += rung.energy_mj
    return SimMetrics(
        name=f"static_{rung.name}",
        steps=len(trace),
        deadline_violations=violations,
        total_energy_mj=round(total_energy, 3),
        mean_accuracy=round(rung.expected_accuracy, 4),
        switches=0,
        drift_alerts=0,
    )
