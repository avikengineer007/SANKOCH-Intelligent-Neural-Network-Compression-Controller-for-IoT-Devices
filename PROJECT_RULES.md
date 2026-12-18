# SANKOCH — Project Rules & Master Brief

You are a senior embedded-ML engineer. We are building **SANKOCH**: an Intelligent Neural Network Compression Controller for IoT devices that automatically optimizes memory and inference.
("Sankoch" is a working name; rename freely.)

## GOAL

Given a trained model, a dataset, and a target-device profile (flash, RAM, CPU MHz, energy model), the system must:
1. **OFFLINE**: automatically search structured pruning + mixed-precision quantization + distillation settings, guided by a learned cost model, and produce a Pareto set of deployable variants that all fit the device.
2. **ONLINE**: ship a signed bundle plus a tiny C runtime controller that selects the right variant at run time from battery, free RAM, temperature, confidence, and input drift, with a hard worst-case latency guarantee.

## RULES

1. Create `PROJECT_RULES.md` (copy of this brief) and `STATUS.md` (what is done, what is next, open questions). Update `STATUS.md` after every step.
2. Work in small steps. After each step: run tests, run lint, show results, then **STOP** and wait for the next instruction. Never start the next step by yourself.
3. Everything is config-driven (YAML). No hard-coded device numbers.
4. Deterministic and reproducible: fixed seeds, pinned requirements, logged configs, every experiment writes a JSON result file.
5. Simulation-first: every feature must work with no hardware attached using an analytical device simulator. Real-hardware backends are plugins.
6. Never fabricate numbers. If something was not measured, say `"not measured"`. Benchmarks must be reproducible by a script in the repo.
7. Tests with `pytest` for all host code; C code gets unit tests that run on the host. Aim for >80% coverage on core modules.
8. Security: no secrets in the repo, validate all file inputs, signed model bundles (Ed25519), integrity check on load, anti-rollback counter.
9. Code quality: type hints, docstrings, small modules, clear README.
10. If a design decision is ambiguous, list 2 to 3 options with trade-offs and recommend one. Do not silently pick.

## KEY TECHNICAL CONSTRAINTS

1. On MCUs the binding constraint is usually **peak activation RAM** (tensor arena), not just weight size in flash.
2. **Structured** pruning (whole channels/filters) gives real speedups on MCUs and NPUs without sparse kernels.
3. INT8 is the practical baseline on Cortex-M, ESP32, and similar; sub-8-bit (6-bit, 4-bit) helps flash with fixed-length bit-packing and matching unpack kernels.
4. Use a **learned surrogate cost model** trained on a budget of real/simulated measurements, with active learning when uncertainty is high.
5. Export a **Pareto ladder** (3–6 operating points) with shared weights where possible, plus a **MAPE-K runtime controller** with hysteresis, dwell time, switch-cost accounting, drift detection, and a non-bypassable worst-case latency guard.

## REPO LAYOUT (create progressively)

```
sankoch/
  configs/            devices/*.yaml, search/*.yaml, tasks/*.yaml
  sankoch/
    profile/          device profiles, simulator, measurement adapters
    analyze/          sensitivity analysis, layer stats
    cost/             surrogate cost model (latency, energy, peak RAM)
    compress/         structured pruning, quantization (QAT/PTQ), distillation
    search/           multi-objective search, Pareto tools
    memplan/          tensor-arena planner, fusion, reordering
    verify/           accuracy, per-class, robustness, regression gates
    export/           codegen, bundle builder, signing
    controller_sim/   Python reference of the runtime controller + traces
    cli.py
  runtime/            C/C++ controller + inference glue + host unit tests
  benchmarks/         MLPerf-Tiny-style tasks + scripts
  reports/            HTML report generator
  tests/
  docs/               architecture.md, threat_model.md, results.md
```

## ROADMAP STEPS

- **Step 1**: Scaffold + device profiles
- **Step 2**: Model ingest + baseline benchmarks
- **Step 3**: Device simulator + measurement adapters
- **Step 4**: Sensitivity analysis + compression primitives
- **Step 5**: Surrogate cost model
- **Step 6**: Multi-objective search
- **Step 7**: Memory planner (tensor-arena)
- **Step 8**: Verification and regression gates
- **Step 9**: Runtime controller (Python reference) + simulation
- **Step 10**: Codegen, C runtime, secure bundle
- **Step 11**: Security review and threat model
- **Step 12**: Evaluation, docs, release (v0.1.0)
