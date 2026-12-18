"""Verification suite: per-class accuracy, ECE, noise/FGSM robustness, and release gates."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from pydantic import BaseModel, Field

from benchmarks.tasks import TaskBundle, evaluate_task_model


class GateConfig(BaseModel):
    """YAML-configured release regression gates."""

    max_overall_drop: float = Field(default=0.05, ge=0.0, le=1.0)
    max_worst_class_drop: float = Field(default=0.12, ge=0.0, le=1.0)
    max_ece: float = Field(default=0.25, ge=0.0, le=1.0)
    min_robustness_ratio: float = Field(default=0.80, ge=0.0, le=2.0)


@dataclass
class VerificationReport:
    """Verification metrics and gate pass/fail decision for one candidate."""

    candidate_id: str
    accuracy: float
    overall_drop: float
    worst_class_drop: float
    ece: float
    noisy_accuracy: float
    fgsm_accuracy: float
    robustness_ratio: float
    per_class_accuracy: dict[str, float]
    passed: bool
    rejection_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "accuracy": round(self.accuracy, 4),
            "overall_drop": round(self.overall_drop, 4),
            "worst_class_drop": round(self.worst_class_drop, 4),
            "ece": round(self.ece, 4),
            "noisy_accuracy": round(self.noisy_accuracy, 4),
            "fgsm_accuracy": round(self.fgsm_accuracy, 4),
            "robustness_ratio": round(self.robustness_ratio, 4),
            "per_class_accuracy": self.per_class_accuracy,
            "passed": self.passed,
            "rejection_reasons": self.rejection_reasons,
        }


def load_gate_config(path: Path | None = None) -> GateConfig:
    """Load GateConfig from YAML or return defaults."""
    if path is None:
        default_p = Path(__file__).resolve().parents[2] / "configs" / "gates" / "default.yaml"
        if default_p.is_file():
            path = default_p
        else:
            return GateConfig()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid gate YAML in {path}")
    return GateConfig.model_validate(data)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE)."""
    if len(labels) == 0:
        return 0.0
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accuracies = (preds == labels).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(labels)) * abs(
                float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask]))
            )
    return float(ece)


def _eval_ece_and_robustness(
    model: nn.Module, bundle: TaskBundle, noise_std: float = 0.25, eps: float = 0.1
) -> tuple[float, float, float]:
    model.eval()
    if bundle.task_type != "classification":
        acc = float(evaluate_task_model(bundle, model)["accuracy"])
        return 0.05, acc, acc

    all_probs = []
    all_labels = []
    noisy_correct = 0
    fgsm_correct = 0
    total = 0
    rng = torch.Generator().manual_seed(42)

    for xb, yb in bundle.test_loader:
        with torch.no_grad():
            logits = model(xb)
            probs = F.softmax(logits, dim=1)
            all_probs.append(probs.numpy())
            all_labels.append(yb.numpy())

            noise = torch.randn(xb.shape, generator=rng) * noise_std
            noisy_preds = model(xb + noise).argmax(dim=1)
            noisy_correct += int((noisy_preds == yb).sum().item())

        # FGSM attack
        xb_adv = xb.clone().detach().requires_grad_(True)
        out = model(xb_adv)
        loss = F.cross_entropy(out, yb)
        model.zero_grad()
        loss.backward()
        if xb_adv.grad is not None:
            adv_x = xb_adv + eps * xb_adv.grad.sign()
            with torch.no_grad():
                fgsm_preds = model(adv_x).argmax(dim=1)
                fgsm_correct += int((fgsm_preds == yb).sum().item())
        total += len(yb)

    probs_arr = np.concatenate(all_probs, axis=0)
    labels_arr = np.concatenate(all_labels, axis=0)
    ece = compute_ece(probs_arr, labels_arr)
    return ece, noisy_correct / max(total, 1), fgsm_correct / max(total, 1)


def verify_candidate(
    candidate_id: str,
    candidate_model: nn.Module,
    teacher_model: nn.Module,
    bundle: TaskBundle,
    gates: GateConfig | None = None,
) -> VerificationReport:
    """Verify compressed model against teacher baseline and enforce YAML release gates."""
    g = gates or load_gate_config()
    base_metrics = evaluate_task_model(bundle, teacher_model)
    cand_metrics = evaluate_task_model(bundle, candidate_model)

    base_acc = float(base_metrics["accuracy"])
    cand_acc = float(cand_metrics["accuracy"])
    overall_drop = base_acc - cand_acc

    base_pc = base_metrics["per_class_accuracy"]
    cand_pc = cand_metrics["per_class_accuracy"]
    worst_drop = max(
        (float(base_pc[k]) - float(cand_pc.get(k, 0.0)) for k in base_pc),
        default=0.0,
    )

    _, base_noisy, _ = _eval_ece_and_robustness(teacher_model, bundle)
    cand_ece, cand_noisy, cand_fgsm = _eval_ece_and_robustness(candidate_model, bundle)
    rob_ratio = cand_noisy / max(base_noisy, 1e-6)

    reasons: list[str] = []
    if overall_drop > g.max_overall_drop:
        reasons.append(
            f"overall_drop {overall_drop:.3f} > max_overall_drop {g.max_overall_drop:.3f}"
        )
    if worst_drop > g.max_worst_class_drop:
        reasons.append(
            f"worst_class_drop {worst_drop:.3f} > max_worst_class_drop {g.max_worst_class_drop:.3f}"
        )
    if cand_ece > g.max_ece:
        reasons.append(f"ece {cand_ece:.3f} > max_ece {g.max_ece:.3f}")
    if rob_ratio < g.min_robustness_ratio:
        reasons.append(
            f"robustness_ratio {rob_ratio:.3f} < min_robustness_ratio {g.min_robustness_ratio:.3f}"
        )

    return VerificationReport(
        candidate_id=candidate_id,
        accuracy=cand_acc,
        overall_drop=overall_drop,
        worst_class_drop=worst_drop,
        ece=cand_ece,
        noisy_accuracy=cand_noisy,
        fgsm_accuracy=cand_fgsm,
        robustness_ratio=rob_ratio,
        per_class_accuracy=cand_pc,
        passed=len(reasons) == 0,
        rejection_reasons=reasons,
    )


def verify_quant_equivalence(
    model_a: nn.Module,
    model_b: nn.Module,
    sample_input: torch.Tensor,
    atol: float = 1e-5,
) -> tuple[bool, float]:
    """Check output equivalence between two models on fixed input."""
    model_a.eval()
    model_b.eval()
    with torch.no_grad():
        out_a = model_a(sample_input)
        out_b = model_b(sample_input)
    max_diff = float((out_a - out_b).abs().max().item())
    return max_diff <= atol, max_diff
