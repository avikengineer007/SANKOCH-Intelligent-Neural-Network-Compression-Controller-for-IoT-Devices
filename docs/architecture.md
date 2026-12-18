# SANKOCH Architecture

SANKOCH unifies **offline hardware-aware neural network compression** with an **online MAPE-K runtime controller** under a hard worst-case latency guarantee.

```
            HOST (Python)                                  DEVICE (C11)
 +--------------------------------------+        +--------------------------------+
 | 1. PyTorch ingest -> ModelGraph      |        | Runtime Controller (MAPE-K)    |
 | 2. YAML DeviceProfile (flash/RAM/MHz)|        |  Monitor: batt, RAM, temp, conf|
 | 3. Sensitivity analyzer (L1/Taylor)  |        |  Analyze: RAM + WC latency guard|
 | 4. Surrogate cost model (RF + AL)    |        |  Plan: rule / cascade / bandit |
 | 5. NSGA-II search (prune+quant+KD)   | -----> |  Execute: hysteresis + dwell   |
 | 6. Tensor-arena memory planner       | .sbundle| Inference kernels:             |
 | 7. Verifier (ECE, FGSM, YAML gates)  | (Ed25519)|  fixed-len bit-unpack + int8   |
 | 8. C header codegen + Ed25519 sign   |        |  constant-time verify helpers  |
 +--------------------------------------+        +--------------------------------+
```
