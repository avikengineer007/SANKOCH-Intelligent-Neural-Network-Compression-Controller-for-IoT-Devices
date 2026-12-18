"""PyTorch model ingest and internal layer graph representation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn


@dataclass
class LayerInfo:
    """Statistics and shape metadata for a single network layer."""

    name: str
    op_type: str
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    params: int
    macs: int
    weight_bytes: int
    activation_bytes: int
    in_channels: int = 0
    out_channels: int = 0
    kernel_size: tuple[int, ...] = ()
    stride: tuple[int, ...] = ()
    groups: int = 1
    bit_width: int = 32
    pruned_ratio: float = 0.0
    parents: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize layer info to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "op_type": self.op_type,
            "input_shape": list(self.input_shape),
            "output_shape": list(self.output_shape),
            "params": self.params,
            "macs": self.macs,
            "weight_bytes": self.weight_bytes,
            "activation_bytes": self.activation_bytes,
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "kernel_size": list(self.kernel_size),
            "stride": list(self.stride),
            "groups": self.groups,
            "bit_width": self.bit_width,
            "pruned_ratio": self.pruned_ratio,
            "parents": list(self.parents),
        }


@dataclass
class ModelGraph:
    """Internal representation of an ingested neural network."""

    name: str
    input_shape: tuple[int, ...]
    layers: list[LayerInfo] = field(default_factory=list)

    @property
    def total_params(self) -> int:
        return sum(layer.params for layer in self.layers)

    @property
    def total_macs(self) -> int:
        return sum(layer.macs for layer in self.layers)

    @property
    def total_weight_bytes(self) -> int:
        return sum(layer.weight_bytes for layer in self.layers)

    @property
    def peak_activation_bytes(self) -> int:
        """Conservative peak activation RAM estimate (input + output of each layer)."""
        if not self.layers:
            return 0
        peak = 0
        for layer in self.layers:
            elem_bytes = layer.bit_width // 8 if layer.bit_width >= 8 else 1
            in_bytes = _numel(layer.input_shape) * elem_bytes
            out_bytes = layer.activation_bytes
            peak = max(peak, in_bytes + out_bytes)
        return peak

    def summary(self) -> dict[str, Any]:
        """Return aggregate graph metrics."""
        return {
            "name": self.name,
            "input_shape": list(self.input_shape),
            "num_layers": len(self.layers),
            "total_params": self.total_params,
            "total_macs": self.total_macs,
            "total_weight_bytes": self.total_weight_bytes,
            "peak_activation_bytes": self.peak_activation_bytes,
        }


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _bytes_per_elem(bit_width: int) -> float:
    return bit_width / 8.0


def extract_model_graph(
    model: nn.Module,
    input_shape: tuple[int, ...],
    name: str = "model",
    bit_width: int = 32,
) -> ModelGraph:
    """Trace a PyTorch nn.Module with a dummy forward pass to build a ModelGraph."""
    model_eval = model.eval()
    layers: list[LayerInfo] = []
    hooks: list[Any] = []
    prev_layer_name: str | None = None

    leaf_types = (
        nn.Conv2d,
        nn.Conv1d,
        nn.Linear,
        nn.BatchNorm2d,
        nn.BatchNorm1d,
        nn.ReLU,
        nn.ReLU6,
        nn.MaxPool2d,
        nn.AvgPool2d,
        nn.AdaptiveAvgPool2d,
        nn.Flatten,
        nn.ConvTranspose2d,
    )

    def _make_hook(layer_name: str, mod: nn.Module) -> Any:
        def hook(
            _module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
        ) -> None:
            nonlocal prev_layer_name
            in_t = inputs[0]
            in_shape = tuple(int(x) for x in in_t.shape)
            out_shape = tuple(int(x) for x in output.shape)
            params = sum(p.numel() for p in mod.parameters(recurse=False))
            macs = 0
            in_ch = 0
            out_ch = 0
            k_size: tuple[int, ...] = ()
            stride: tuple[int, ...] = ()
            groups = 1
            op_type = type(mod).__name__

            if isinstance(mod, nn.Conv2d):
                k_h, k_w = mod.kernel_size
                out_h, out_w = out_shape[2], out_shape[3]
                macs = (
                    out_shape[0]
                    * mod.out_channels
                    * out_h
                    * out_w
                    * (mod.in_channels // mod.groups)
                    * k_h
                    * k_w
                )
                in_ch = mod.in_channels
                out_ch = mod.out_channels
                k_size = tuple(mod.kernel_size)
                stride = tuple(mod.stride)
                groups = mod.groups
                if mod.groups == mod.in_channels and mod.groups > 1:
                    op_type = "DepthwiseConv2d"
            elif isinstance(mod, nn.Conv1d):
                k_l = mod.kernel_size[0]
                out_l = out_shape[2]
                macs = (
                    out_shape[0]
                    * mod.out_channels
                    * out_l
                    * (mod.in_channels // mod.groups)
                    * k_l
                )
                in_ch = mod.in_channels
                out_ch = mod.out_channels
                k_size = tuple(mod.kernel_size)
                stride = tuple(mod.stride)
                groups = mod.groups
            elif isinstance(mod, nn.ConvTranspose2d):
                k_h, k_w = mod.kernel_size
                in_h, in_w = in_shape[2], in_shape[3]
                macs = (
                    in_shape[0]
                    * mod.in_channels
                    * in_h
                    * in_w
                    * (mod.out_channels // mod.groups)
                    * k_h
                    * k_w
                )
                in_ch = mod.in_channels
                out_ch = mod.out_channels
                k_size = tuple(mod.kernel_size)
                stride = tuple(mod.stride)
                groups = mod.groups
            elif isinstance(mod, nn.Linear):
                macs = out_shape[0] * mod.in_features * mod.out_features
                in_ch = mod.in_features
                out_ch = mod.out_features
            elif isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm1d)):
                macs = _numel(out_shape) * 2
                in_ch = mod.num_features
                out_ch = mod.num_features

            weight_bytes = int(round(params * _bytes_per_elem(bit_width)))
            # Activations on MCU are typically int8 or fp32 (never sub-byte packed in arena)
            act_bytes_per_elem = 4 if bit_width == 32 else 1
            activation_bytes = _numel(out_shape) * act_bytes_per_elem

            parents = [prev_layer_name] if prev_layer_name is not None else []
            layers.append(
                LayerInfo(
                    name=layer_name,
                    op_type=op_type,
                    input_shape=in_shape,
                    output_shape=out_shape,
                    params=params,
                    macs=macs,
                    weight_bytes=weight_bytes,
                    activation_bytes=activation_bytes,
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=k_size,
                    stride=stride,
                    groups=groups,
                    bit_width=bit_width,
                    parents=parents,
                )
            )
            prev_layer_name = layer_name

        return hook

    for mod_name, mod in model_eval.named_modules():
        if isinstance(mod, leaf_types):
            hooks.append(mod.register_forward_hook(_make_hook(mod_name, mod)))

    try:
        dummy = torch.zeros(*input_shape, dtype=torch.float32)
        with torch.no_grad():
            model_eval(dummy)
    finally:
        for h in hooks:
            h.remove()

    return ModelGraph(name=name, input_shape=input_shape, layers=layers)
