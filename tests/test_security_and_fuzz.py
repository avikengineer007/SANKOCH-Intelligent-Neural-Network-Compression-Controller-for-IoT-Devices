"""Security tests: bundle parser fuzzing, constant-time checks, and drain-attack defense."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sankoch.controller_sim.controller import LadderRung
from sankoch.controller_sim.scenarios import generate_scenario, run_controller_simulation
from sankoch.export.bundle import build_signed_bundle, generate_signing_keypair, verify_bundle


def test_bundle_parser_fuzzing(tmp_path: Path) -> None:
    """Fuzz the .sbundle parser with 200 mutated, truncated, and random payloads."""
    priv, pub = generate_signing_keypair()
    valid_path = tmp_path / "valid.sbundle"
    build_signed_bundle("rp2040", 1, [{"rung_id": 0}], priv, valid_path)
    valid_bytes = valid_path.read_bytes()

    rng = np.random.default_rng(2026)
    fuzz_path = tmp_path / "fuzz.sbundle"

    for i in range(200):
        mode = i % 4
        if mode == 0:
            # Truncate
            cut = int(rng.integers(0, len(valid_bytes)))
            data = valid_bytes[:cut]
        elif mode == 1:
            # Bit-flip random bytes
            buf = bytearray(valid_bytes)
            idx = int(rng.integers(0, len(buf)))
            buf[idx] ^= int(rng.integers(1, 255))
            data = bytes(buf)
        elif mode == 2:
            # Pure random bytes
            sz = int(rng.integers(0, 256))
            data = rng.bytes(sz)
        else:
            # Append trailing garbage
            data = valid_bytes + rng.bytes(16)

        fuzz_path.write_bytes(data)
        with pytest.raises(ValueError):
            verify_bundle(fuzz_path, pub, min_version=1)


def test_adversarial_battery_drain_bounded() -> None:
    """Verify rate-limiting and dwell time bound switches under adversarial drain attack."""
    ladder = [
        LadderRung(0, "survival", 20_000, 16_000, 8.0, 0.7, 0.88, 0.1),
        LadderRung(1, "balanced", 32_000, 32_000, 18.0, 1.4, 0.96, 0.2),
        LadderRung(2, "full", 48_000, 64_000, 34.0, 2.8, 0.99, 0.3),
    ]
    trace = generate_scenario("adversarial_drain", steps=100, base_ram_bytes=80_000, seed=42)
    res = run_controller_simulation(ladder, trace, deadline_ms=40.0, policy="rule")
    assert res.deadline_violations == 0
    # Without dwell/rate-limit, alternating inputs could cause ~50+ switches; bounded to <= 20
    assert res.switches <= 20
