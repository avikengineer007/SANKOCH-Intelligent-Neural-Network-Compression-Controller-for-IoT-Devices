"""MAPE-K Runtime Controller with worst-case latency guard, hysteresis, and drift detector."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

PolicyType = Literal["rule", "cascade", "bandit"]


@dataclass
class LadderRung:
    """One operating point in the exported Pareto model ladder."""

    rung_id: int
    name: str
    flash_bytes: int
    ram_bytes: int
    worst_case_latency_ms: float
    energy_mj: float
    expected_accuracy: float
    switch_cost_mj: float = 0.2


@dataclass
class Telemetry:
    """Live device & inference telemetry observed by the Monitor phase."""

    step: int
    battery_pct: float
    free_ram_bytes: int
    temperature_c: float
    last_latency_ms: float
    confidence: float
    feature_mean: float = 0.0


class DriftDetector:
    """Lightweight Welford running statistics drift detector."""

    def __init__(self, warmup: int = 15, z_threshold: float = 2.8) -> None:
        self.warmup = warmup
        self.z_threshold = z_threshold
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.drift_detected = False

    def update(self, value: float) -> float:
        """Update running stats and return z-score; sets drift_detected if exceeded."""
        self.count += 1
        if self.count <= self.warmup:
            delta = value - self.mean
            self.mean += delta / self.count
            delta2 = value - self.mean
            self.m2 += delta * delta2
            self.drift_detected = False
            return 0.0

        var = max(self.m2 / max(self.count - 1, 1), 1e-6)
        std = math.sqrt(var)
        z = abs(value - self.mean) / std
        self.drift_detected = z > self.z_threshold
        # Slow adaptation only when not drifting
        if not self.drift_detected:
            alpha = 0.02
            self.mean = (1.0 - alpha) * self.mean + alpha * value
        return z


class RuntimeController:
    """MAPE-K controller selecting Pareto rungs with a hard worst-case latency guard."""

    def __init__(
        self,
        ladder: list[LadderRung],
        deadline_ms: float,
        thermal_limit_c: float = 85.0,
        policy: PolicyType = "rule",
        min_dwell_steps: int = 3,
        max_switches_per_window: int = 4,
        window_size: int = 20,
        cascade_conf_threshold: float = 0.72,
    ) -> None:
        if not ladder:
            raise ValueError("Ladder must contain at least one rung.")
        # Sort rungs from smallest/fastest (index 0) to largest/most accurate (index -1)
        self.ladder = sorted(ladder, key=lambda r: r.worst_case_latency_ms)
        self.deadline_ms = deadline_ms
        self.thermal_limit_c = thermal_limit_c
        self.policy = policy
        self.min_dwell_steps = min_dwell_steps
        self.max_switches_per_window = max_switches_per_window
        self.window_size = window_size
        self.cascade_conf_threshold = cascade_conf_threshold

        self.drift = DriftDetector()
        self.current_idx = min(len(self.ladder) - 1, len(self.ladder) // 2)
        self.last_switch_step = -min_dwell_steps
        self.switch_history: list[int] = []

        # Bandit state (reward = accuracy - energy penalty)
        self.bandit_counts = [0] * len(self.ladder)
        self.bandit_values = [0.0] * len(self.ladder)

    def _thermal_slowdown_factor(self, temp_c: float) -> float:
        """Return latency multiplier >= 1.0 under thermal throttling."""
        start = self.thermal_limit_c - 15.0
        if temp_c <= start:
            return 1.0
        if temp_c >= self.thermal_limit_c:
            return 1.0 / 0.45
        frac = (temp_c - start) / 15.0
        return 1.0 / (1.0 - 0.55 * frac)

    def effective_wc_latency(self, rung: LadderRung, temp_c: float) -> float:
        return rung.worst_case_latency_ms * self._thermal_slowdown_factor(temp_c)

    def feasible_indices(self, tel: Telemetry) -> list[int]:
        """ANALYZE: hard RAM and worst-case latency guard (never bypassable)."""
        feas: list[int] = []
        for i, rung in enumerate(self.ladder):
            wc_lat = self.effective_wc_latency(rung, tel.temperature_c)
            if rung.ram_bytes <= tel.free_ram_bytes and wc_lat <= self.deadline_ms:
                feas.append(i)
        if not feas:
            # Emergency fallback: pick the fastest/smallest rung
            feas = [0]
        return feas

    def _rate_limited(self, step: int) -> bool:
        recent = [s for s in self.switch_history if step - s < self.window_size]
        self.switch_history = recent
        return len(recent) >= self.max_switches_per_window

    def step(self, tel: Telemetry) -> tuple[LadderRung, bool, bool]:
        """Execute one MAPE-K cycle. Returns (selected_rung, switched, drift_flag)."""
        # 1. Monitor
        self.drift.update(tel.feature_mean)
        drift_flag = self.drift.drift_detected

        # 2. Analyze (hard safety floor)
        feas = self.feasible_indices(tel)

        # 3. Plan
        if self.policy == "cascade":
            target_idx = self._plan_cascade(tel, feas, drift_flag)
        elif self.policy == "bandit":
            target_idx = self._plan_bandit(tel, feas, drift_flag)
        else:
            target_idx = self._plan_rule(tel, feas, drift_flag)

        # Clamp target_idx to feasible set (non-bypassable guard)
        if target_idx not in feas:
            target_idx = feas[-1] if target_idx > feas[-1] else feas[0]

        # 4. Execute with hysteresis, dwell time, and rate-limit
        # Exception: if current_idx violates hard constraints, switch immediately!
        must_evict = self.current_idx not in feas
        can_switch = (
            (tel.step - self.last_switch_step >= self.min_dwell_steps)
            and not self._rate_limited(tel.step)
        )

        switched = False
        if target_idx != self.current_idx and (must_evict or can_switch):
            self.current_idx = target_idx
            self.last_switch_step = tel.step
            self.switch_history.append(tel.step)
            switched = True

        rung = self.ladder[self.current_idx]
        if self.policy == "bandit":
            reward = rung.expected_accuracy - 0.02 * rung.energy_mj
            n = self.bandit_counts[self.current_idx] + 1
            self.bandit_counts[self.current_idx] = n
            val = self.bandit_values[self.current_idx]
            self.bandit_values[self.current_idx] = val + (reward - val) / n

        return rung, switched, drift_flag

    def _plan_rule(self, tel: Telemetry, feas: list[int], drift_flag: bool) -> int:
        # Survival mode on low battery (<20%) or high temperature
        if tel.battery_pct < 20.0 or tel.temperature_c > (self.thermal_limit_c - 8.0):
            return feas[0]
        # Escalate on drift or low confidence
        if drift_flag or tel.confidence < self.cascade_conf_threshold:
            return feas[-1]
        # Battery-saver hysteresis: <45% -> lower half of feasible rungs
        if tel.battery_pct < 45.0:
            return feas[len(feas) // 2]
        # Normal: highest accuracy feasible rung
        return feas[-1]

    def _plan_cascade(self, tel: Telemetry, feas: list[int], drift_flag: bool) -> int:
        if drift_flag or tel.confidence < self.cascade_conf_threshold:
            return feas[-1]
        return feas[0]

    def _plan_bandit(self, tel: Telemetry, feas: list[int], drift_flag: bool) -> int:
        if tel.battery_pct < 15.0:
            return feas[0]
        if drift_flag:
            return feas[-1]
        total_n = max(1, sum(self.bandit_counts))
        best_idx = feas[0]
        best_ucb = -1e9
        for i in feas:
            if self.bandit_counts[i] == 0:
                return i
            ucb = self.bandit_values[i] + 0.3 * math.sqrt(
                math.log(total_n) / self.bandit_counts[i]
            )
            if ucb > best_ucb:
                best_ucb = ucb
                best_idx = i
        return best_idx
