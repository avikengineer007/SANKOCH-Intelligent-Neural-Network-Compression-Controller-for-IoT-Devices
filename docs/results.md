# SANKOCH Evaluation Results (v0.1.0)

All latency/energy numbers below are **simulated** via `AnalyticalSimulator` (real hardware backends are stubs and marked untested on hardware). All benchmarks use deterministic synthetic MLPerf-Tiny-style proxy datasets.

## 1. End-to-End Matrix (4 Tasks × 3 Devices)

| Task | Device | FP32 Acc | Best Comp Acc | Worst-Class Drop | Flash Red. | RAM Red. | Sim Latency (ms) | Surr. Lat MAPE (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| kws | rp2040 | 1.000 | 1.000 | 0.000 | 4.14x | 8.25x | 2.81 | 6.20% |
| kws | esp32-s3 | 1.000 | 1.000 | 0.000 | 4.12x | 6.6x | 0.44 | 8.72% |
| kws | stm32f4 | 1.000 | 1.000 | 0.000 | 4.12x | 6.6x | 0.62 | 9.49% |
| vww | rp2040 | 1.000 | 1.000 | 0.000 | 3.39x | 11.53x | 2.25 | 6.31% |
| vww | esp32-s3 | 1.000 | 1.000 | 0.000 | 3.39x | 11.53x | 0.36 | 9.80% |
| vww | stm32f4 | 1.000 | 1.000 | 0.000 | 3.39x | 11.53x | 0.51 | 9.63% |
| cifar10 | rp2040 | 1.000 | 1.000 | 0.000 | 13.69x | 11.73x | 21.20 | 5.97% |
| cifar10 | esp32-s3 | 1.000 | 1.000 | 0.000 | 13.69x | 11.73x | 2.83 | 9.49% |
| cifar10 | stm32f4 | 1.000 | 1.000 | 0.000 | 13.69x | 11.73x | 4.08 | 9.81% |
| anomaly | rp2040 | 0.669 | 0.725 | 0.000 | 2.77x | 1.13x | 0.08 | 5.95% |
| anomaly | esp32-s3 | 0.669 | 0.725 | 0.000 | 2.77x | 1.13x | 0.01 | 9.30% |
| anomaly | stm32f4 | 0.669 | 0.725 | 0.000 | 2.77x | 1.13x | 0.02 | 9.32% |

## 2. Ablations (`kws` on `rp2040`)

### Search Methods
| Method | Pareto Variants | Wall Time (s) |
|---|---:|---:|
| nsga2 | 6 | 2.51 |
| random | 5 | 2.00 |
| rl_reinforce | 6 | 1.90 |

### Tensor-Arena Memory Planner (`kws` INT8)
- Naive activation sum: `21132 B`
- Planned arena size: `12288 B` (`1.72x` reduction, `10` fused ops)

### Online Controller vs. Static (`thermal_spike`, 100 steps)
| Policy | Deadline Violations | Total Energy (mJ) | Mean Acc | Switches |
|---|---:|---:|---:|---:|
| static_full | 26 | 280.00 | 1.0000 | 0 |
| controller_rule | 0 | 190.60 | 0.9633 | 10 |
| controller_cascade | 0 | 110.40 | 0.9213 | 15 |
| controller_bandit | 0 | 189.10 | 0.9700 | 14 |
