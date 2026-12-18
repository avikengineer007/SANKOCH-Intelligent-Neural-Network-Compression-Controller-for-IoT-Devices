# SANKOCH Security Threat Model (STRIDE)

## Scope
Covers the offline compression/signing pipeline (`sankoch/export`), the `.sbundle` OTA artifact, and the on-device C runtime controller (`runtime/src/sankoch_runtime.c`).

## STRIDE Analysis

| Threat | Category | Severity | Mitigation in SANKOCH | Status |
|---|---|---|---|---|
| **Bundle Tampering** | Tampering | Critical | Ed25519 signature over `header + payload` + SHA-256 payload digest compared via constant-time `hmac.compare_digest` / `sankoch_consttime_eq`. | Implemented & tested |
| **Firmware/Model Rollback** | Elevation / Downgrade | High | Monotonic `uint32_t version` in header; `verify_bundle(..., min_version=N)` rejects `version < min_version`. | Implemented & tested |
| **Malformed Bundle Parser Crash** | DoS / Memory Corruption | High | Exact length check (`HEADER_SIZE + payload_len + SIGNATURE_SIZE`) before JSON parsing; host fuzz tests (`tests/test_security_and_fuzz.py`). | Implemented & fuzzed |
| **Adversarial Battery-Drain Attack** | Denial of Service | Medium | Attacker crafts noisy/low-confidence inputs to force frequent switching or full-rung execution. Mitigated by `min_dwell_steps`, sliding-window rate limit (`max_switches_per_window`), and battery floor (`<20%` forces survival rung). | Implemented & tested |
| **Telemetry / Sensor Poisoning** | Spoofing / Tampering | Medium | Worst-case latency guard clamps any policy choice; emergency eviction if `free_ram` or `temp` breaches bounds. | Mitigated |
| **Flash Model Extraction** | Information Disclosure | Medium | Recommend enabling MCU flash read-out protection (RDP Level 1/2 on STM32, flash encryption on ESP32-S3) at provisioning. | Guidance documented (hardware-dependent) |
| **Timing Side-Channel on Tag Check** | Information Disclosure | Low | Constant-time `sankoch_consttime_eq()` in C and `hmac.compare_digest()` in Python. | Implemented |
