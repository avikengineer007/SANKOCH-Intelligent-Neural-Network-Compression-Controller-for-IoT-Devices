# SANKOCH: Intelligent Neural Network Compression Controller for IoT Devices

Automatic memory and inference optimization for microcontrollers and edge IoT devices, combining **offline multi-objective compression search** with a **signed Pareto model ladder** and an **online C11 MAPE-K runtime controller**.

## Quickstart

```bash
pip install -e ".[dev]"
sankoch profile --list
python scripts/demo.py
```

## CLI Commands

- `sankoch profile --list` / `--show rp2040` — inspect target MCU YAML profiles
- `sankoch compress --task kws --device rp2040` — surrogate + NSGA-II + verifier + HTML report
- `sankoch simulate --device rp2040 --scenario thermal_spike --policy rule` — replay stress trace
- `sankoch export --device rp2040 --bundle results/out.sbundle` — build Ed25519-signed bundle
- `sankoch verify-bundle --bundle results/out.sbundle --pubkey results/keys/pub.key`

## Reproduce Benchmarks & Tests

```bash
python scripts/run_baselines.py
python scripts/run_evaluation.py
pytest tests/ -v
ruff check sankoch reports benchmarks scripts tests
```

## Honest Limitations

- **Simulation-first**: All latency and energy numbers come from `AnalyticalSimulator` (`docs/simulator.md`). `SerialBoardBackend`, `RenodeQemuBackend`, and `runtime/examples/pico_esp32_skeleton.c` are **untested on physical hardware**.
- **Proxy datasets**: Benchmark tasks (`kws`, `vww`, `cifar10`, `anomaly`) use deterministic synthetic proxy datasets by default so the entire suite runs offline in seconds.
- **Sequential pruning**: `prune_model` propagates channel indices across `Conv2d`/`DepthwiseConv2d`/`BatchNorm2d`/`Linear` sequential chains; arbitrary skip-connection graphs require manual group mapping.
