# Surrogate Cost Model

The `SurrogateCostModel` (`sankoch/cost/surrogate.py`) trains a `RandomForestRegressor` ensemble on a configurable budget (default 300) of space-filling Latin Hypercube samples queried from a `MeasurementBackend`.

## Features & Targets
- **Model features**: total MACs, total params, weight bytes, peak activation bytes, layer count, mean/min bit-width, depthwise MAC fraction, sub-8-bit MAC fraction.
- **Device features**: CPU MHz, RAM bytes, flash bytes, FPU flag, SIMD flag, active power mW.
- **Targets**: `latency_ms`, `energy_mj`, `peak_ram_bytes`.

## Active Learning Hook
- Ensemble tree standard deviation estimates prediction uncertainty.
- When `relative_uncertainty > uncertainty_threshold`, `predict_or_measure()` automatically queries the `MeasurementBackend` and increments `real_measurements_count`.

## Limitations
- Trained per `(model_family, device)` operating regime; extrapolating to completely unseen architectures (e.g. Transformers when trained on CNNs) triggers high uncertainty and falls back to real measurements.
