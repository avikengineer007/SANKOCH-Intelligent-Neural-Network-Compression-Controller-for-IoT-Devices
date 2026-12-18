"""Command-line interface for SANKOCH."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from sankoch.controller_sim.controller import LadderRung
from sankoch.controller_sim.scenarios import (
    ScenarioName,
    generate_scenario,
    run_controller_simulation,
    run_static_baseline,
)
from sankoch.export.bundle import (
    build_signed_bundle,
    generate_signing_keypair,
)
from sankoch.export.bundle import (
    verify_bundle as verify_sbundle_file,
)
from sankoch.profile.device import list_device_profiles, load_device_profile

app = typer.Typer(
    name="sankoch",
    help="SANKOCH: Intelligent Neural Network Compression Controller for IoT Devices.",
    add_completion=False,
)
console = Console()


@app.callback()
def main() -> None:
    """SANKOCH CLI root."""


@app.command()
def profile(
    list_all: bool = typer.Option(
        False, "--list", "-l", help="List all available device profiles."
    ),
    show: str | None = typer.Option(
        None, "--show", "-s", help="Show details for a device profile."
    ),
    devices_dir: Path | None = typer.Option(
        None, "--devices-dir", help="Custom directory containing device YAML files."
    ),
) -> None:
    """Inspect target IoT/MCU device profiles."""
    if not list_all and show is None:
        typer.echo("Specify --list or --show <name>.")
        raise typer.Exit(code=1)

    if list_all:
        profiles = list_device_profiles(devices_dir)
        table = Table(title="SANKOCH Device Profiles")
        table.add_column("Name", style="cyan", no_wrap=True)
        table.add_column("Arch")
        table.add_column("Flash (KB)", justify="right")
        table.add_column("RAM (KB)", justify="right")
        table.add_column("CPU (MHz)", justify="right")
        table.add_column("FPU/SIMD")
        table.add_column("DTypes")
        for p in profiles:
            table.add_row(
                p.name,
                p.arch,
                f"{p.flash_bytes / 1024:.0f}",
                f"{p.ram_bytes / 1024:.0f}",
                f"{p.cpu_mhz:.0f}",
                f"{'Y' if p.has_fpu else 'N'}/{'Y' if p.has_simd else 'N'}",
                ", ".join(p.supported_dtypes),
            )
        console.print(table)

    if show is not None:
        try:
            p = load_device_profile(show, devices_dir)
        except (FileNotFoundError, ValueError) as exc:
            console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(code=1) from exc
        console.print_json(p.model_dump_json(indent=2))


@app.command()
def compress(
    task: str = typer.Option("kws", "--task", "-t", help="Task: kws, vww, cifar10, anomaly."),
    device: str = typer.Option("rp2040", "--device", "-d", help="Target device profile."),
    out_dir: Path = typer.Option(Path("results/compress"), "--out-dir", "-o"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Run offline surrogate training, NSGA-II search, verification, and HTML report."""
    from benchmarks.tasks import build_task, train_task_model
    from reports.html_report import generate_html_report
    from sankoch.analyze.graph import extract_model_graph
    from sankoch.cost.surrogate import SurrogateCostModel
    from sankoch.profile.backends import SimulatorBackend
    from sankoch.search.nsga2 import run_nsga2_search
    from sankoch.verify.verifier import verify_candidate

    prof = load_device_profile(device)
    bundle = build_task(task, seed=seed)
    teacher = train_task_model(bundle, epochs=8, seed=seed)
    graph = extract_model_graph(teacher, bundle.input_shape, bit_width=8)
    backend = SimulatorBackend(prof, seed=seed)
    surrogate = SurrogateCostModel(seed=seed)
    surrogate.fit_from_backend(graph, prof, backend, budget=100)

    res = run_nsga2_search(
        teacher, bundle, prof, surrogate, backend,
        pop_size=10, generations=2, proxy_kd_epochs=1, final_kd_epochs=2, seed=seed,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    res.save(out_dir / "pareto.json", out_dir / "pareto.png")

    ver_reports = []
    for c in res.pareto_front:
        assert c.model is not None
        rep = verify_candidate(c.candidate_id, c.model, teacher, bundle)
        ver_reports.append(rep.to_dict())
    (out_dir / "verify.json").write_text(json.dumps(ver_reports, indent=2), encoding="utf-8")
    generate_html_report(
        task, device, ver_reports, out_dir / "report.html", out_dir / "pareto.png"
    )
    console.print(f"[green]Done.[/green] Pareto variants: {len(res.pareto_front)} -> {out_dir}")


@app.command()
def simulate(
    device: str = typer.Option("rp2040", "--device", "-d"),
    scenario: str = typer.Option("thermal_spike", "--scenario", "-s"),
    policy: str = typer.Option("rule", "--policy", "-p"),
    steps: int = typer.Option(100, "--steps"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Simulate the online MAPE-K runtime controller on a stress scenario."""
    prof = load_device_profile(device)
    ladder = [
        LadderRung(0, "survival", 20_000, 16_000, prof.latency_budget_ms * 0.2, 0.7, 0.88, 0.1),
        LadderRung(1, "balanced", 32_000, 32_000, prof.latency_budget_ms * 0.45, 1.4, 0.96, 0.2),
        LadderRung(2, "full", 48_000, 64_000, prof.latency_budget_ms * 0.85, 2.8, 0.99, 0.3),
    ]
    sc_name: ScenarioName = scenario  # type: ignore[assignment]
    trace = generate_scenario(sc_name, steps=steps, base_ram_bytes=prof.ram_bytes // 2, seed=seed)
    ctrl_m = run_controller_simulation(
        ladder, trace, deadline_ms=prof.latency_budget_ms,
        thermal_limit_c=prof.thermal_limit_c, policy=policy,  # type: ignore[arg-type]
    )
    stat_m = run_static_baseline(
        ladder[-1], trace, deadline_ms=prof.latency_budget_ms, thermal_limit_c=prof.thermal_limit_c
    )
    console.print(f"Controller ({policy}): {ctrl_m}")
    console.print(f"Static (full):       {stat_m}")


@app.command()
def export(
    device: str = typer.Option("rp2040", "--device", "-d"),
    version: int = typer.Option(1, "--version", "-v"),
    bundle_out: Path = typer.Option(Path("results/out.sbundle"), "--bundle", "-b"),
    key_dir: Path = typer.Option(Path("results/keys"), "--key-dir", "-k"),
) -> None:
    """Export a signed `.sbundle` model ladder."""
    priv, pub = generate_signing_keypair()
    key_dir.mkdir(parents=True, exist_ok=True)
    (key_dir / "priv.key").write_bytes(priv)
    (key_dir / "pub.key").write_bytes(pub)
    rungs = [
        {"rung_id": 0, "name": "survival", "wc_latency_ms": 8.0, "ram_bytes": 16_000},
        {"rung_id": 1, "name": "balanced", "wc_latency_ms": 18.0, "ram_bytes": 32_000},
    ]
    build_signed_bundle(device, version, rungs, priv, bundle_out)
    console.print(f"[green]Signed bundle written:[/green] {bundle_out}")


@app.command("verify-bundle")
def verify_bundle_cmd(
    bundle_path: Path = typer.Option(..., "--bundle", "-b"),
    pubkey_path: Path = typer.Option(..., "--pubkey", "-k"),
    min_version: int = typer.Option(1, "--min-version"),
    device: str | None = typer.Option(None, "--device", "-d"),
) -> None:
    """Verify Ed25519 signature, SHA-256 digest, and anti-rollback version of a `.sbundle`."""
    try:
        hdr, payload = verify_sbundle_file(
            bundle_path,
            pubkey_path.read_bytes(),
            min_version=min_version,
            expected_device=device,
        )
    except (ValueError, OSError) as exc:
        console.print(f"[red]Verification FAILED:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]Verified OK[/green] device={hdr.device_id} version={hdr.version} "
        f"rungs={len(payload.get('rungs', []))}"
    )


if __name__ == "__main__":
    app()
