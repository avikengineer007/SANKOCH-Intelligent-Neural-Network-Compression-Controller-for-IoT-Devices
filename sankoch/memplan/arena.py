"""Tensor-arena memory planner: lifetime analysis, op fusion, and greedy-by-size packing."""

from __future__ import annotations

from dataclasses import dataclass

from sankoch.analyze.graph import ModelGraph


@dataclass
class TensorSpec:
    """Lifetime and size specification for an activation tensor."""

    name: str
    size_bytes: int
    birth_step: int
    death_step: int
    can_inplace: bool = False


@dataclass
class MemoryPlan:
    """Result of tensor-arena offset assignment."""

    arena_bytes: int
    naive_bytes: int
    savings_ratio: float
    allocations: dict[str, tuple[int, int]]  # tensor_name -> (offset, size)
    fused_ops_count: int = 0


def compute_tensor_lifetimes(
    graph: ModelGraph, fuse_conv_bn_relu: bool = True
) -> tuple[list[TensorSpec], int]:
    """Compute activation tensor lifetimes from a ModelGraph with optional Conv+BN+ReLU fusion."""
    if not graph.layers:
        return [], 0

    # Build effective execution sequence after fusing Conv/Linear + BN + ReLU
    effective_layers: list[tuple[str, int]] = []
    fused_count = 0
    i = 0
    layers = graph.layers
    while i < len(layers):
        cur = layers[i]
        act_bytes = cur.activation_bytes
        if fuse_conv_bn_relu and cur.op_type in ("Conv2d", "DepthwiseConv2d", "Linear"):
            j = i + 1
            while j < len(layers) and layers[j].op_type in (
                "BatchNorm2d",
                "BatchNorm1d",
                "ReLU",
                "ReLU6",
            ):
                act_bytes = layers[j].activation_bytes
                fused_count += 1
                j += 1
            effective_layers.append((cur.name, act_bytes))
            i = j
        else:
            effective_layers.append((cur.name, act_bytes))
            i += 1

    # Input tensor is live at step 0 and dies after step 0
    in_bytes = 1
    for d in layers[0].input_shape:
        in_bytes *= int(d)
    in_bytes *= 4 if layers[0].bit_width == 32 else 1

    tensors: list[TensorSpec] = [
        TensorSpec(name="input", size_bytes=max(1, in_bytes), birth_step=0, death_step=0)
    ]
    for step, (lname, abytes) in enumerate(effective_layers):
        # Output of step is produced at step and consumed by step + 1
        death = step + 1 if step + 1 < len(effective_layers) else step
        tensors.append(
            TensorSpec(
                name=f"{lname}_out",
                size_bytes=max(1, abytes),
                birth_step=step,
                death_step=death,
            )
        )
    return tensors, fused_count


def _intervals_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return not (a_end < b_start or b_end < a_start)


def plan_arena_greedy(tensors: list[TensorSpec], fused_count: int = 0) -> MemoryPlan:
    """Greedy-by-size (largest-first) tensor-arena offset assignment."""
    if not tensors:
        return MemoryPlan(
            arena_bytes=0, naive_bytes=0, savings_ratio=1.0, allocations={}, fused_ops_count=0
        )

    naive_bytes = sum(t.size_bytes for t in tensors)
    # Sort largest tensors first, tie-break by earliest birth_step
    ordered = sorted(tensors, key=lambda t: (-t.size_bytes, t.birth_step, t.name))

    placed: list[tuple[TensorSpec, int]] = []
    allocations: dict[str, tuple[int, int]] = {}
    arena_bytes = 0

    for t in ordered:
        # Collect occupied [start, end) byte ranges for tensors with overlapping lifetimes
        conflicts: list[tuple[int, int]] = []
        for other, off in placed:
            if _intervals_overlap(t.birth_step, t.death_step, other.birth_step, other.death_step):
                conflicts.append((off, off + other.size_bytes))
        conflicts.sort()

        # Find lowest valid offset
        candidate_off = 0
        for c_start, c_end in conflicts:
            if candidate_off + t.size_bytes <= c_start:
                break
            if candidate_off < c_end:
                candidate_off = c_end

        placed.append((t, candidate_off))
        allocations[t.name] = (candidate_off, t.size_bytes)
        arena_bytes = max(arena_bytes, candidate_off + t.size_bytes)

    savings = naive_bytes / max(arena_bytes, 1)
    return MemoryPlan(
        arena_bytes=arena_bytes,
        naive_bytes=naive_bytes,
        savings_ratio=round(savings, 3),
        allocations=allocations,
        fused_ops_count=fused_count,
    )


def verify_no_overlaps(
    tensors: list[TensorSpec], allocations: dict[str, tuple[int, int]]
) -> bool:
    """Verify that no two tensors with overlapping lifetimes share any arena byte."""
    for i in range(len(tensors)):
        for j in range(i + 1, len(tensors)):
            t1, t2 = tensors[i], tensors[j]
            if _intervals_overlap(t1.birth_step, t1.death_step, t2.birth_step, t2.death_step):
                off1, sz1 = allocations[t1.name]
                off2, sz2 = allocations[t2.name]
                if not (off1 + sz1 <= off2 or off2 + sz2 <= off1):
                    return False
    return True


def plan_model_arena(graph: ModelGraph, fuse_conv_bn_relu: bool = True) -> MemoryPlan:
    """Convenience wrapper: compute lifetimes and plan arena for a ModelGraph."""
    tensors, fused_count = compute_tensor_lifetimes(graph, fuse_conv_bn_relu=fuse_conv_bn_relu)
    return plan_arena_greedy(tensors, fused_count=fused_count)
