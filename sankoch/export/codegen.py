"""Dependency-free C header codegen for Pareto ladder weights and arena constants."""

from __future__ import annotations

from pathlib import Path

import torch.nn as nn

from sankoch.compress.quantization import pack_bits, quantize_tensor
from sankoch.controller_sim.controller import LadderRung


def generate_c_ladder_header(
    rungs: list[LadderRung],
    models: list[nn.Module],
    bit_widths: list[int],
    out_path: Path,
) -> Path:
    """Emit a dependency-free C header with const weights, arena size, and ladder table."""
    max_ram = max((r.ram_bytes for r in rungs), default=4096)
    lines: list[str] = [
        "#ifndef SANKOCH_GENERATED_LADDER_H",
        "#define SANKOCH_GENERATED_LADDER_H",
        "",
        "#include <stdint.h>",
        '#include "sankoch_runtime.h"',
        "",
        f"#define SANKOCH_ARENA_BYTES {max_ram}U",
        f"#define SANKOCH_NUM_RUNGS {len(rungs)}U",
        "",
    ]

    for idx, (model, bw) in enumerate(zip(models, bit_widths, strict=True)):
        packed_chunks: list[int] = []
        for mod in model.modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                _, q_int, _ = quantize_tensor(mod.weight.data, bit_width=bw, symmetric=True)
                packed = pack_bits(q_int.cpu().numpy(), bit_width=bw if bw in (8, 6, 4, 2) else 8)
                packed_chunks.extend(packed)
        if not packed_chunks:
            packed_chunks = [0]
        arr_hex = ", ".join(f"0x{b:02X}U" for b in packed_chunks[:256])
        lines.append(
            f"/* Rung {idx} bit-packed weights (showing {min(256, len(packed_chunks))} "
            f"of {len(packed_chunks)} bytes) */"
        )
        lines.append(f"static const uint8_t sankoch_rung_{idx}_weights[] = {{ {arr_hex} }};")
        lines.append("")

    lines.append("static const SankochRung sankoch_ladder_table[SANKOCH_NUM_RUNGS] = {")
    for r in rungs:
        wc_us = int(round(r.worst_case_latency_ms * 1000.0))
        eng_uj = int(round(r.energy_mj * 1000.0))
        acc_x10k = int(round(r.expected_accuracy * 10000.0))
        lines.append(
            f"    {{ {r.rung_id}U, {r.flash_bytes}U, {r.ram_bytes}U, "
            f"{wc_us}U, {eng_uj}U, {acc_x10k}U }},"
        )
    lines.append("};")
    lines.append("")
    lines.append("#endif /* SANKOCH_GENERATED_LADDER_H */")
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
