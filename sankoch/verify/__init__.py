"""Verification, calibration (ECE), robustness checks, and YAML regression gates."""

from sankoch.verify.verifier import (
    GateConfig,
    VerificationReport,
    compute_ece,
    load_gate_config,
    verify_candidate,
    verify_quant_equivalence,
)

__all__ = [
    "GateConfig",
    "VerificationReport",
    "compute_ece",
    "load_gate_config",
    "verify_candidate",
    "verify_quant_equivalence",
]
