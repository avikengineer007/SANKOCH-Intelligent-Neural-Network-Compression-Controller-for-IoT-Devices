"""Structured channel/filter pruning with dependency propagation."""

from __future__ import annotations

import copy
from typing import Literal

import torch
import torch.nn as nn

ImportanceCriterion = Literal["l1", "taylor", "activation"]


def compute_channel_importance(
    module: nn.Module,
    criterion: ImportanceCriterion = "l1",
    activations: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-output-channel importance scores for Conv2d or Linear."""
    if isinstance(module, nn.Conv2d):
        w = module.weight.detach()
        if criterion == "l1":
            return w.abs().mean(dim=(1, 2, 3))
        if criterion == "taylor":
            if module.weight.grad is not None:
                return (w * module.weight.grad.detach()).abs().mean(dim=(1, 2, 3))
            return w.abs().mean(dim=(1, 2, 3))
        if criterion == "activation" and activations is not None:
            return activations.detach().abs().mean(dim=(0, 2, 3))
        return w.abs().mean(dim=(1, 2, 3))

    if isinstance(module, nn.Linear):
        w = module.weight.detach()
        if criterion == "l1":
            return w.abs().mean(dim=1)
        if criterion == "taylor":
            if module.weight.grad is not None:
                return (w * module.weight.grad.detach()).abs().mean(dim=1)
            return w.abs().mean(dim=1)
        if criterion == "activation" and activations is not None:
            return activations.detach().abs().mean(dim=0)
        return w.abs().mean(dim=1)

    raise TypeError(f"Unsupported module for channel importance: {type(module)}")


def _collect_activations(
    model: nn.Module, example_input: torch.Tensor
) -> dict[str, torch.Tensor]:
    acts: dict[str, torch.Tensor] = {}
    hooks = []

    def _hook(name: str):
        def fn(_m: nn.Module, _in: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            acts[name] = out.detach()

        return fn

    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            hooks.append(mod.register_forward_hook(_hook(name)))

    model.eval()
    with torch.no_grad():
        model(example_input)
    for h in hooks:
        h.remove()
    return acts


def _set_submodule(root: nn.Module, name: str, new_mod: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _slice_conv2d(
    conv: nn.Conv2d, keep_out: torch.Tensor | None, keep_in: torch.Tensor | None
) -> nn.Conv2d:
    w = conv.weight.detach()
    b = conv.bias.detach() if conv.bias is not None else None

    is_depthwise = conv.groups == conv.in_channels and conv.groups > 1
    if is_depthwise:
        idx = keep_out if keep_out is not None else keep_in
        if idx is None:
            return copy.deepcopy(conv)
        new_c = int(idx.numel())
        new_conv = nn.Conv2d(
            new_c,
            new_c,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=new_c,
            bias=b is not None,
        )
        new_conv.weight.data.copy_(w[idx])
        if b is not None and new_conv.bias is not None:
            new_conv.bias.data.copy_(b[idx])
        return new_conv

    if keep_out is not None:
        w = w[keep_out]
        if b is not None:
            b = b[keep_out]
    if keep_in is not None:
        w = w[:, keep_in]

    new_conv = nn.Conv2d(
        w.shape[1] * conv.groups,
        w.shape[0],
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=b is not None,
    )
    new_conv.weight.data.copy_(w)
    if b is not None and new_conv.bias is not None:
        new_conv.bias.data.copy_(b)
    return new_conv


def _slice_bn2d(bn: nn.BatchNorm2d, keep: torch.Tensor) -> nn.BatchNorm2d:
    new_c = int(keep.numel())
    new_bn = nn.BatchNorm2d(
        new_c,
        eps=bn.eps,
        momentum=bn.momentum,
        affine=bn.affine,
        track_running_stats=bn.track_running_stats,
    )
    if bn.affine:
        new_bn.weight.data.copy_(bn.weight.detach()[keep])
        new_bn.bias.data.copy_(bn.bias.detach()[keep])
    if bn.track_running_stats and bn.running_mean is not None and bn.running_var is not None:
        assert new_bn.running_mean is not None and new_bn.running_var is not None
        new_bn.running_mean.data.copy_(bn.running_mean.detach()[keep])
        new_bn.running_var.data.copy_(bn.running_var.detach()[keep])
        if new_bn.num_batches_tracked is not None and bn.num_batches_tracked is not None:
            new_bn.num_batches_tracked.data.copy_(bn.num_batches_tracked.detach())
    return new_bn


def _slice_linear(
    lin: nn.Linear, keep_out: torch.Tensor | None, keep_in: torch.Tensor | None
) -> nn.Linear:
    w = lin.weight.detach()
    b = lin.bias.detach() if lin.bias is not None else None
    if keep_out is not None:
        w = w[keep_out]
        if b is not None:
            b = b[keep_out]
    if keep_in is not None:
        w = w[:, keep_in]
    new_lin = nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
    new_lin.weight.data.copy_(w)
    if b is not None and new_lin.bias is not None:
        new_lin.bias.data.copy_(b)
    return new_lin


def prune_model(
    model: nn.Module,
    ratios_by_layer: dict[str, float],
    example_input: torch.Tensor,
    criterion: ImportanceCriterion = "l1",
    min_channels: int = 2,
) -> nn.Module:
    """Physically prune channels/filters in sequential-compatible PyTorch models.

    Propagates channel indices through Conv2d -> BatchNorm2d -> DepthwiseConv2d ->
    next Conv2d -> AdaptiveAvgPool2d/Flatten -> Linear.
    """
    pruned = copy.deepcopy(model)
    acts = _collect_activations(pruned, example_input) if criterion == "activation" else {}

    # Record execution order of leaf modules
    exec_order: list[tuple[str, nn.Module, tuple[int, ...], tuple[int, ...]]] = []
    hooks = []

    def _order_hook(name: str):
        def fn(m: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            exec_order.append((name, m, tuple(inp[0].shape), tuple(out.shape)))

        return fn

    tracked = (nn.Conv2d, nn.BatchNorm2d, nn.Linear, nn.AdaptiveAvgPool2d, nn.Flatten)
    for name, mod in pruned.named_modules():
        if isinstance(mod, tracked):
            hooks.append(mod.register_forward_hook(_order_hook(name)))

    pruned.eval()
    with torch.no_grad():
        pruned(example_input)
    for h in hooks:
        h.remove()

    # Walk execution order and propagate keep_idx
    keep_idx: torch.Tensor | None = None
    last_spatial: tuple[int, int] = (1, 1)

    for idx, (name, mod, _in_shape, out_shape) in enumerate(exec_order):
        is_last_linear = isinstance(mod, nn.Linear) and not any(
            isinstance(m2, nn.Linear) for _, m2, _, _ in exec_order[idx + 1 :]
        )
        ratio = float(ratios_by_layer.get(name, 0.0))
        ratio = max(0.0, min(0.9, ratio))

        if isinstance(mod, nn.Conv2d):
            is_dw = mod.groups == mod.in_channels and mod.groups > 1
            if is_dw:
                # Depthwise inherits keep_idx from preceding pointwise/stem conv
                if keep_idx is not None:
                    _set_submodule(pruned, name, _slice_conv2d(mod, keep_idx, keep_idx))
                last_spatial = (out_shape[2], out_shape[3])
            else:
                new_keep_out: torch.Tensor | None = None
                if ratio > 0.0 and mod.out_channels > min_channels:
                    scores = compute_channel_importance(mod, criterion, acts.get(name))
                    n_keep = max(min_channels, int(round(mod.out_channels * (1.0 - ratio))))
                    n_keep = min(n_keep, mod.out_channels)
                    _, top_idx = torch.topk(scores, n_keep, largest=True, sorted=False)
                    new_keep_out = torch.sort(top_idx).values
                _set_submodule(pruned, name, _slice_conv2d(mod, new_keep_out, keep_idx))
                if new_keep_out is not None:
                    keep_idx = new_keep_out
                else:
                    keep_idx = torch.arange(mod.out_channels)
                last_spatial = (out_shape[2], out_shape[3])

        elif isinstance(mod, nn.BatchNorm2d):
            if keep_idx is not None and keep_idx.numel() != mod.num_features:
                _set_submodule(pruned, name, _slice_bn2d(mod, keep_idx))

        elif isinstance(mod, nn.AdaptiveAvgPool2d):
            last_spatial = (out_shape[2], out_shape[3])

        elif isinstance(mod, nn.Linear):
            lin_keep_in: torch.Tensor | None = None
            if keep_idx is not None:
                spatial_area = last_spatial[0] * last_spatial[1]
                if keep_idx.numel() * spatial_area != mod.in_features:
                    # Expand channel indices across flattened spatial positions
                    if spatial_area == 1:
                        lin_keep_in = keep_idx
                    else:
                        offsets = torch.arange(spatial_area)
                        lin_keep_in = (keep_idx.unsqueeze(1) * spatial_area + offsets).reshape(-1)
            new_keep_out = None
            if not is_last_linear and ratio > 0.0 and mod.out_features > min_channels:
                scores = compute_channel_importance(mod, criterion, acts.get(name))
                n_keep = max(min_channels, int(round(mod.out_features * (1.0 - ratio))))
                n_keep = min(n_keep, mod.out_features)
                _, top_idx = torch.topk(scores, n_keep, largest=True, sorted=False)
                new_keep_out = torch.sort(top_idx).values
            _set_submodule(pruned, name, _slice_linear(mod, new_keep_out, lin_keep_in))
            keep_idx = new_keep_out if new_keep_out is not None else torch.arange(mod.out_features)
            last_spatial = (1, 1)

    return pruned
