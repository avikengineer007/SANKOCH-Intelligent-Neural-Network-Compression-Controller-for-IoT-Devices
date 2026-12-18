"""Tests for MAPE-K runtime controller, drift detector, and stress scenarios."""

from __future__ import annotations

import pytest

from sankoch.controller_sim.controller import LadderRung
from sankoch.controller_sim.scenarios import (
    ScenarioName,
    generate_scenario,
    run_controller_simulation,
    run_static_baseline,
)


def _sample_ladder() -> list[LadderRung]:
    return [
        LadderRung(0, "survival", 20_000, 16_000, 8.0, 0.7, 0.88, 0.1),
        LadderRung(1, "balanced", 32_000, 32_000, 18.0, 1.4, 0.96, 0.2),
        LadderRung(2, "full", 48_000, 64_000, 34.0, 2.8, 0.99, 0.3),
    ]


@pytest.mark.parametrize(
    "scenario",
    ["battery_drain", "thermal_spike", "ram_contention", "noisy_burst", "distribution_shift"],
)
def test_zero_deadline_violations_across_scenarios(scenario: ScenarioName) -> None:
    ladder = _sample_ladder()
    trace = generate_scenario(scenario, steps=100, base_ram_bytes=80_000, seed=42)
    for policy in ("rule", "cascade", "bandit"):
        res = run_controller_simulation(
            ladder, trace, deadline_ms=40.0, thermal_limit_c=85.0, policy=policy  # type: ignore[arg-type]
        )
        assert res.deadline_violations == 0

    static_full = run_static_baseline(ladder[-1], trace, deadline_ms=40.0, thermal_limit_c=85.0)
    ctrl_rule = run_controller_simulation(ladder, trace, deadline_ms=40.0, policy="rule")
    assert ctrl_rule.total_energy_mj <= static_full.total_energy_mj


def test_drift_detector_triggers_on_distribution_shift() -> None:
    ladder = _sample_ladder()
    trace = generate_scenario("distribution_shift", steps=100, base_ram_bytes=80_000, seed=42)
    res = run_controller_simulation(ladder, trace, deadline_ms=40.0, policy="rule")
    assert res.drift_alerts > 0
