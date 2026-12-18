"""Tests for tensor-arena memory planner and NSGA-II multi-objective search."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from benchmarks.tasks import build_task, train_task_model
from sankoch.analyze.graph import extract_model_graph
from sankoch.cost.surrogate import SurrogateCostModel
from sankoch.memplan.arena import (
    TensorSpec,
    plan_arena_greedy,
    plan_model_arena,
    verify_no_overlaps,
)
from sankoch.profile.backends import SimulatorBackend
from sankoch.profile.device import load_device_profile
from sankoch.search.nsga2 import run_nsga2_search, run_random_search


def test_arena_hand_built_optimal_and_no_overlaps() -> None:
    """Verify hand-built graph arena size and zero overlapping live tensors."""
    # T0: 100B [0..1], T1: 200B [1..2], T2: 100B [2..3]
    # T0 and T2 do NOT overlap in time -> T2 can reuse T0's space, so peak = 100 + 200 = 300B
    tensors = [
        TensorSpec("t0", 100, 0, 1),
        TensorSpec("t1", 200, 1, 2),
        TensorSpec("t2", 100, 2, 3),
    ]
    plan = plan_arena_greedy(tensors)
    assert plan.naive_bytes == 400
    assert plan.arena_bytes == 300
    assert verify_no_overlaps(tensors, plan.allocations)


def test_arena_property_random_lifetimes() -> None:
    """Property test: planner never produces overlapping live tensors across 20 random graphs."""
    rng = np.random.default_rng(123)
    for _ in range(20):
        tensors = []
        for i in range(15):
            b = int(rng.integers(0, 10))
            d = b + int(rng.integers(0, 5))
            sz = int(rng.integers(64, 4096))
            tensors.append(TensorSpec(f"t{i}", sz, b, d))
        plan = plan_arena_greedy(tensors)
        assert verify_no_overlaps(tensors, plan.allocations)
        assert plan.arena_bytes <= plan.naive_bytes


def test_arena_saves_ram_on_kws_baseline() -> None:
    bundle = build_task("kws", seed=42)
    graph = extract_model_graph(bundle.model, bundle.input_shape, bit_width=8)
    plan = plan_model_arena(graph, fuse_conv_bn_relu=True)
    assert plan.arena_bytes < plan.naive_bytes
    assert plan.fused_ops_count > 0


def test_nsga2_finds_feasible_pareto_on_rp2040(tmp_path: Path) -> None:
    profile = load_device_profile("rp2040")
    backend = SimulatorBackend(profile, noise_std=0.0, seed=42)
    bundle = build_task("kws", seed=42)
    teacher = train_task_model(bundle, epochs=6, seed=42)
    graph = extract_model_graph(teacher, bundle.input_shape, bit_width=8)

    surrogate = SurrogateCostModel(seed=42)
    surrogate.fit_from_backend(graph, profile, backend, budget=60)

    res = run_nsga2_search(
        teacher, bundle, profile, surrogate, backend,
        pop_size=8, generations=2, proxy_kd_epochs=1, final_kd_epochs=2, seed=42,
    )
    assert len(res.pareto_front) >= 2
    for c in res.pareto_front:
        assert c.feasible
        assert c.flash_bytes <= profile.flash_bytes
        assert c.peak_ram_bytes <= profile.ram_bytes

    out_json = tmp_path / "pareto.json"
    out_png = tmp_path / "pareto.png"
    res.save(out_json, out_png)
    assert out_json.is_file()
    assert out_png.is_file()

    rand_res = run_random_search(
        teacher, bundle, profile, surrogate, backend, n_evals=8, proxy_kd_epochs=1, seed=42
    )
    assert len(rand_res.all_candidates) == 8
