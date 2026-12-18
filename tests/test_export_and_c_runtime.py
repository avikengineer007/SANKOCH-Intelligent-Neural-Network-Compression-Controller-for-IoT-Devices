"""Tests for C11 runtime compilation, golden bit-unpack/linear check, and Ed25519 bundles."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from benchmarks.tasks import build_task
from sankoch.controller_sim.controller import LadderRung
from sankoch.export.bundle import build_signed_bundle, generate_signing_keypair, verify_bundle
from sankoch.export.codegen import generate_c_ladder_header


def test_c_runtime_compiles_and_passes_host_tests(tmp_path: Path) -> None:
    exe_path = tmp_path / "test_runtime.exe"
    cmd = [
        sys.executable,
        "-m",
        "ziglang",
        "cc",
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-O2",
        "-Iruntime/include",
        "runtime/src/sankoch_runtime.c",
        "runtime/tests/test_runtime.c",
        "-o",
        str(exe_path),
    ]
    comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, f"C compile failed:\n{comp.stderr}"

    run = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"C tests failed:\n{run.stdout}\n{run.stderr}"
    assert "All SANKOCH C runtime unit tests passed." in run.stdout


def test_c_header_codegen_and_bundle_security(tmp_path: Path) -> None:
    bundle_task = build_task("kws", seed=42)
    rungs = [
        LadderRung(0, "survival", 20_000, 16_000, 8.0, 0.7, 0.88, 0.1),
        LadderRung(1, "balanced", 32_000, 32_000, 18.0, 1.4, 0.96, 0.2),
    ]
    hdr_path = generate_c_ladder_header(
        rungs, [bundle_task.model, bundle_task.model], [4, 8], tmp_path / "sankoch_ladder.h"
    )
    assert hdr_path.is_file()
    assert "SANKOCH_ARENA_BYTES" in hdr_path.read_text(encoding="utf-8")

    priv, pub = generate_signing_keypair()
    out_bundle = tmp_path / "out.sbundle"
    build_signed_bundle(
        device_id="rp2040",
        version=3,
        rungs=[{"rung_id": r.rung_id, "name": r.name} for r in rungs],
        private_key_bytes=priv,
        out_path=out_bundle,
    )

    hdr, payload = verify_bundle(out_bundle, pub, min_version=3, expected_device="rp2040")
    assert hdr.version == 3
    assert len(payload["rungs"]) == 2

    # Rollback check
    import pytest

    with pytest.raises(ValueError, match="Rollback detected"):
        verify_bundle(out_bundle, pub, min_version=4)

    # Tamper check
    tampered = tmp_path / "tampered.sbundle"
    raw = bytearray(out_bundle.read_bytes())
    raw[-10] ^= 0xFF
    tampered.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="signature verification failed"):
        verify_bundle(tampered, pub, min_version=1)


def test_python_vs_c_golden_dot_product(tmp_path: Path) -> None:
    """Golden test: Python quantize/pack vs. compiled C unpack + sankoch_linear_int8."""
    from sankoch.compress.quantization import pack_bits

    rng = np.random.default_rng(99)
    inp = rng.integers(-10, 10, size=8, dtype=np.int32)
    w = rng.integers(-7, 7, size=(3, 8), dtype=np.int32)
    bias = rng.integers(-5, 5, size=3, dtype=np.int32)
    py_out = w @ inp + bias

    packed = pack_bits(w.reshape(-1), bit_width=4)
    c_src = tmp_path / "golden.c"
    c_exe = tmp_path / "golden.exe"
    c_src.write_text(
        f"""
#include <stdio.h>
#include "sankoch_runtime.h"
int main(void) {{
    const uint8_t packed[] = {{ {", ".join(f"0x{b:02X}U" for b in packed)} }};
    const int32_t inp[8] = {{ {", ".join(str(int(x)) for x in inp)} }};
    const int32_t bias[3] = {{ {", ".join(str(int(x)) for x in bias)} }};
    int32_t w[24];
    int32_t out[3];
    sankoch_unpack_bits(packed, w, 24U, 4U);
    sankoch_linear_int8(inp, w, bias, out, 8U, 3U);
    printf("%d %d %d\\n", out[0], out[1], out[2]);
    return 0;
}}
""",
        encoding="utf-8",
    )
    comp = subprocess.run(
        [
            sys.executable, "-m", "ziglang", "cc", "-std=c11", "-O2",
            "-Iruntime/include", "runtime/src/sankoch_runtime.c", str(c_src), "-o", str(c_exe),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert comp.returncode == 0
    run = subprocess.run([str(c_exe)], capture_output=True, text=True, check=True)
    c_out = [int(v) for v in run.stdout.strip().split()]
    assert c_out == py_out.tolist()
