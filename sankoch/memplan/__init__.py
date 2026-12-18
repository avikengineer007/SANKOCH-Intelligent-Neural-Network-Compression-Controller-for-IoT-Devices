"""Tensor-arena memory planner with lifetime analysis, fusion, and offset assignment."""

from sankoch.memplan.arena import (
    MemoryPlan,
    TensorSpec,
    compute_tensor_lifetimes,
    plan_arena_greedy,
    plan_model_arena,
    verify_no_overlaps,
)

__all__ = [
    "MemoryPlan",
    "TensorSpec",
    "compute_tensor_lifetimes",
    "plan_arena_greedy",
    "plan_model_arena",
    "verify_no_overlaps",
]
