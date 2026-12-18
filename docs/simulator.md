# Analytical Device Simulator Assumptions

The `AnalyticalSimulator` (`sankoch/profile/simulator.py`) provides deterministic, simulation-first estimates of latency, energy, flash, and peak RAM without requiring attached hardware.

## Model Equations

1. **Compute & Memory Cycles**:
   - `compute_cycles = MACs / macs_per_cycle(dtype, has_fpu, has_simd)`
   - `mem_cycles = 0.5 * activation_bytes` (multiplied by `1.35` when layer working set exceeds 25% of `ram_bytes` to model flash-XIP / cache-miss stalls).
   - `latency_ms = (compute_cycles + mem_cycles) / (effective_cpu_mhz * 1000)`

2. **Thermal Throttling**:
   - Below `thermal_limit_c - 15 °C`: full `cpu_mhz`.
   - Linearly ramps down to `45%` of `cpu_mhz` at `thermal_limit_c`.

3. **Energy**:
   - `energy_mj = MACs * energy_per_mac_nj[dtype] * 1e-6 + active_power_mw * (latency_ms / 1000)`

4. **Memory Overheads**:
   - Flash adds `8192 B` fixed runtime/bundle overhead.
   - Peak RAM adds `2048 B` fixed stack/controller overhead.

5. **Limitations**:
   - Does not model DMA overlap, instruction-cache hit rates per kernel, or flash wait-states in detail.
   - Hardware stubs (`SerialBoardBackend`, `RenodeQemuBackend`) raise `NotImplementedError` until connected to a real board or emulator.
