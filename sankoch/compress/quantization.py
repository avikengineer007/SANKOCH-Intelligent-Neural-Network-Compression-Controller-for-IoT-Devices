"""Mixed-precision PTQ/QAT, fixed-length bit-packing, and knowledge distillation."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def quantize_tensor(
    tensor: torch.Tensor,
    bit_width: int = 8,
    symmetric: bool = True,
    per_channel: bool = False,
    channel_dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a float tensor to signed/unsigned integer levels + dequantize.

    Returns (dequantized_float, int_values, scale).
    """
    if bit_width >= 32:
        return tensor.clone(), tensor.clone(), torch.ones(1, dtype=tensor.dtype)

    if symmetric:
        qmax = (1 << (bit_width - 1)) - 1
        qmin = -qmax
    else:
        qmin = 0
        qmax = (1 << bit_width) - 1

    t = tensor.detach()
    if per_channel and t.ndim >= 2:
        reduce_dims = [d for d in range(t.ndim) if d != channel_dim]
        if symmetric:
            max_abs = t.abs().amax(dim=reduce_dims, keepdim=True).clamp(min=1e-8)
            scale = max_abs / qmax
            zp = torch.zeros_like(scale)
        else:
            t_min = t.amin(dim=reduce_dims, keepdim=True)
            t_max = t.amax(dim=reduce_dims, keepdim=True)
            scale = ((t_max - t_min) / max(qmax - qmin, 1)).clamp(min=1e-8)
            zp = torch.round(-t_min / scale).clamp(qmin, qmax)
    else:
        if symmetric:
            max_abs = t.abs().max().clamp(min=1e-8)
            scale = max_abs / qmax
            zp = torch.zeros_like(scale)
        else:
            t_min = t.min()
            t_max = t.max()
            scale = ((t_max - t_min) / max(qmax - qmin, 1)).clamp(min=1e-8)
            zp = torch.round(-t_min / scale).clamp(qmin, qmax)

    q = torch.round(t / scale + zp).clamp(qmin, qmax)
    deq = (q - zp) * scale
    return deq, q.to(torch.int32), scale.squeeze()


def pack_bits(values: np.ndarray, bit_width: int) -> bytes:
    """Fixed-length bit-pack signed integers (8/6/4/2 bit) into a byte stream."""
    if bit_width not in (8, 6, 4, 2):
        raise ValueError(f"Unsupported bit_width for packing: {bit_width}")
    flat = values.astype(np.int32).reshape(-1)
    if bit_width == 8:
        return flat.astype(np.int8).tobytes()

    # Offset to unsigned [0, 2^bit_width - 1]
    offset = 1 << (bit_width - 1)
    mask = (1 << bit_width) - 1
    uvals = (flat + offset) & mask

    out = bytearray()
    acc = 0
    acc_bits = 0
    for v in uvals.tolist():
        acc |= v << acc_bits
        acc_bits += bit_width
        while acc_bits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            acc_bits -= 8
    if acc_bits > 0:
        out.append(acc & 0xFF)
    return bytes(out)


def unpack_bits(data: bytes, count: int, bit_width: int) -> np.ndarray:
    """Unpack fixed-length bit-packed bytes back to signed int32 array."""
    if bit_width not in (8, 6, 4, 2):
        raise ValueError(f"Unsupported bit_width for unpacking: {bit_width}")
    if bit_width == 8:
        return np.frombuffer(data, dtype=np.int8, count=count).astype(np.int32)

    offset = 1 << (bit_width - 1)
    mask = (1 << bit_width) - 1
    out = np.empty(count, dtype=np.int32)
    acc = 0
    acc_bits = 0
    byte_idx = 0
    for i in range(count):
        while acc_bits < bit_width:
            acc |= data[byte_idx] << acc_bits
            acc_bits += 8
            byte_idx += 1
        uval = acc & mask
        acc >>= bit_width
        acc_bits -= bit_width
        out[i] = uval - offset
    return out


def quantize_model_ptq(
    model: nn.Module,
    bit_widths_by_layer: dict[str, int] | None = None,
    default_bits: int = 8,
    per_channel: bool = True,
) -> nn.Module:
    """Apply simulated per-layer mixed-precision weight quantization (PTQ)."""
    q_model = copy.deepcopy(model)
    bw_map = bit_widths_by_layer or {}
    with torch.no_grad():
        for name, mod in q_model.named_modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)):
                bits = bw_map.get(name, default_bits)
                deq, _, _ = quantize_tensor(
                    mod.weight.data,
                    bit_width=bits,
                    symmetric=True,
                    per_channel=per_channel,
                    channel_dim=0,
                )
                mod.weight.data.copy_(deq)
    return q_model


def distill_finetune(
    student: nn.Module,
    teacher: nn.Module,
    train_loader: DataLoader[tuple[torch.Tensor, ...]],
    task_type: str = "classification",
    epochs: int = 3,
    lr: float = 1e-3,
    temperature: float = 2.0,
    alpha: float = 0.5,
    seed: int = 42,
) -> nn.Module:
    """Fine-tune a compressed student model with knowledge distillation from FP32 teacher."""
    torch.manual_seed(seed)
    teacher.eval()
    student.train()
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)

    for _ in range(epochs):
        for xb, yb in train_loader:
            optimizer.zero_grad()
            with torch.no_grad():
                t_out = teacher(xb)
            s_out = student(xb)
            if task_type == "classification":
                ce_loss = F.cross_entropy(s_out, yb)
                kd_loss = F.kl_div(
                    F.log_softmax(s_out / temperature, dim=1),
                    F.softmax(t_out / temperature, dim=1),
                    reduction="batchmean",
                ) * (temperature**2)
                loss = (1.0 - alpha) * ce_loss + alpha * kd_loss
            else:
                mse_task = F.mse_loss(s_out, xb)
                mse_kd = F.mse_loss(s_out, t_out)
                loss = (1.0 - alpha) * mse_task + alpha * mse_kd
            loss.backward()
            optimizer.step()

    student.eval()
    return student
