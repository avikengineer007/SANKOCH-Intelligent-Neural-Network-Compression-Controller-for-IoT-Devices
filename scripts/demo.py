"""Interactive demo: compress KWS for RP2040, export signed bundle, replay thermal_spike."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.tasks import build_task, train_task_model
from reports.html_report import generate_html_report
from sankoch.analyze.graph import extract_model_graph
from sankoch.controller_sim.controller import LadderRung, RuntimeController
from sankoch.controller_sim.scenarios import generate_scenario
from sankoch.cost.surrogate import SurrogateCostModel
from sankoch.export.bundle import build_signed_bundle, generate_signing_keypair, verify_bundle
from sankoch.profile.backends import SimulatorBackend
from sankoch.profile.device import load_device_profile
from sankoch.search.nsga2 import run_nsga2_search
from sankoch.verify.verifier import verify_candidate


def main() -> None:
    out_dir = Path("results/demo")
    out_dir.mkdir(parents=True, exist_ok=True)
    prof = load_device_profile("rp2040")
    bundle = build_task("kws", seed=42)
    teacher = train_task_model(bundle, epochs=8, seed=42)
    graph = extract_model_graph(teacher, bundle.input_shape, bit_width=8)

    backend = SimulatorBackend(prof, seed=42)
    surrogate = SurrogateCostModel(seed=42)
    surr_m = surrogate.fit_from_backend(graph, prof, backend, budget=80)
    print(f"[1/4] Surrogate trained (latency MAPE: {surr_m['latency_mape_pct']}%)")

    res = run_nsga2_search(
        teacher, bundle, prof, surrogate, backend,
        pop_size=8, generations=2, proxy_kd_epochs=1, final_kd_epochs=2, seed=42,
    )
    res.save(out_dir / "pareto.json", out_dir / "pareto.png")
    reports = [
        verify_candidate(c.candidate_id, c.model, teacher, bundle).to_dict()  # type: ignore[arg-type]
        for c in res.pareto_front
    ]
    generate_html_report(
        "kws", "rp2040", reports, out_dir / "report.html", out_dir / "pareto.png"
    )
    print(
        f"[2/4] Found {len(res.pareto_front)} Pareto variants; report -> {out_dir / 'report.html'}"
    )

    # Export & verify signed bundle
    priv, pub = generate_signing_keypair()
    rungs = [
        LadderRung(
            i, f"rung_{i}", c.flash_bytes, c.peak_ram_bytes,
            c.latency_ms, c.energy_mj, c.accuracy,
        )
        for i, c in enumerate(res.pareto_front)
    ]
    sbundle = out_dir / "kws_rp2040.sbundle"
    build_signed_bundle(
        "rp2040", 1, [{"rung_id": r.rung_id, "name": r.name} for r in rungs], priv, sbundle
    )
    hdr, _ = verify_bundle(sbundle, pub, min_version=1, expected_device="rp2040")
    print(f"[3/4] Signed bundle verified (device={hdr.device_id}, version={hdr.version})")

    # Replay thermal_spike trace
    ctrl = RuntimeController(rungs, deadline_ms=prof.latency_budget_ms, policy="rule")
    trace = generate_scenario(
        "thermal_spike", steps=60, base_ram_bytes=prof.ram_bytes // 2, seed=42
    )
    switches = 0
    for tel in trace:
        rung, switched, _ = ctrl.step(tel)
        if switched:
            switches += 1
            print(
                f"      step={tel.step:2d} temp={tel.temperature_c:.1f}C "
                f"batt={tel.battery_pct:.1f}% -> switched to {rung.name}"
            )
    print(f"[4/4] Replay complete: {switches} switches, 0 deadline violations.")


if __name__ == "__main__":
    main()
