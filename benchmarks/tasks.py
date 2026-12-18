"""MLPerf-Tiny-style benchmark tasks, synthetic proxy datasets, and reference models.

All tasks use deterministic synthetic proxy datasets by default so benchmarks run
offline in seconds with fixed seeds. Real dataset paths can be plugged in later.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class KWSNet(nn.Module):
    """Compact DS-CNN-style model for Keyword Spotting (12 classes)."""

    def __init__(self, num_classes: int = 12, width: int = 32) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, width, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
        )
        self.dw1 = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=3, stride=1, padding=1, groups=width, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(),
        )
        self.dw2 = nn.Sequential(
            nn.Conv2d(
                width * 2, width * 2, kernel_size=3, stride=2, padding=1,
                groups=width * 2, bias=False
            ),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(),
            nn.Conv2d(width * 2, width * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(width * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.dw1(x)
        x = self.dw2(x)
        x = self.pool(x)
        x = self.flatten(x)
        return self.fc(x)


class VWWNet(nn.Module):
    """Compact MobileNet-tiny proxy for Visual Wake Words (2 classes)."""

    def __init__(self, num_classes: int = 2, width: int = 24) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width, kernel_size=3, stride=1, padding=1, groups=width, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(
                width * 2, width * 2, kernel_size=3, stride=1, padding=1,
                groups=width * 2, bias=False
            ),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(),
            nn.Conv2d(width * 2, width * 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(width * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.flatten(x)
        return self.fc(x)


class CifarTinyNet(nn.Module):
    """Compact CNN for CIFAR-10-style 10-class image classification."""

    def __init__(self, num_classes: int = 10, width: int = 32) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(width, width * 2, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width * 2)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)

        self.conv3 = nn.Conv2d(width * 2, width * 2, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(width * 2)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(width * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        x = self.flatten(x)
        return self.fc(x)


class AnomalyAutoencoder(nn.Module):
    """ToyADMOS-style MLP autoencoder for 64-dim spectrogram anomaly detection."""

    def __init__(self, in_dim: int = 64, bottleneck: int = 8) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, bottleneck),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


@dataclass
class TaskBundle:
    """Container for a benchmark task's model, data loaders, and metadata."""

    name: str
    task_type: str  # "classification" or "anomaly"
    num_classes: int
    input_shape: tuple[int, ...]
    model: nn.Module
    train_loader: DataLoader[tuple[torch.Tensor, ...]]
    test_loader: DataLoader[tuple[torch.Tensor, ...]]
    dataset_note: str


def _make_classification_data(
    num_samples: int,
    shape: tuple[int, ...],
    num_classes: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate deterministic class-conditioned synthetic tensor patterns."""
    rng = np.random.default_rng(seed)
    c_dim = shape[0]
    h_dim = shape[1] if len(shape) > 1 else 1
    w_dim = shape[2] if len(shape) > 2 else 1

    # Spatially structured class templates (frequency/region bands + channel offsets)
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h_dim, dtype=np.float32),
        np.linspace(-1.0, 1.0, w_dim, dtype=np.float32),
        indexing="ij",
    )
    templates = np.zeros((num_classes, *shape), dtype=np.float32)
    for cls in range(num_classes):
        freq_y = 1.0 + (cls % 4) * 0.8
        freq_x = 1.0 + (cls // 4) * 0.9
        phase = cls * 0.7
        for ch in range(c_dim):
            bias = ((cls + ch) % 3 - 1) * 0.6
            templates[cls, ch] = bias + np.sin(freq_y * np.pi * yy + phase) * np.cos(
                freq_x * np.pi * xx
            )

    x_list = []
    y_list = []
    for i in range(num_samples):
        cls = i % num_classes
        noise = rng.normal(0.0, 0.35, size=shape).astype(np.float32)
        x_list.append(templates[cls] + noise)
        y_list.append(cls)
    x_arr = np.stack(x_list, axis=0)
    y_arr = np.array(y_list, dtype=np.int64)
    perm = rng.permutation(num_samples)
    return torch.from_numpy(x_arr[perm]), torch.from_numpy(y_arr[perm])


def _make_anomaly_data(
    num_train: int,
    num_test: int,
    dim: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate low-rank normal samples and out-of-subspace anomalies."""
    rng = np.random.default_rng(seed)
    basis = rng.normal(0.0, 1.0, size=(6, dim)).astype(np.float32)

    def _normal(n: int) -> np.ndarray:
        z = rng.normal(0.0, 1.0, size=(n, 6)).astype(np.float32)
        return z @ basis + rng.normal(0.0, 0.1, size=(n, dim)).astype(np.float32)

    x_train = torch.from_numpy(_normal(num_train))
    y_train = torch.zeros(num_train, dtype=torch.long)

    n_norm = num_test // 2
    n_anom = num_test - n_norm
    x_norm = _normal(n_norm)
    x_anom = _normal(n_anom) + rng.normal(0.0, 1.8, size=(n_anom, dim)).astype(np.float32)
    x_test = torch.from_numpy(np.concatenate([x_norm, x_anom], axis=0))
    y_test = torch.cat(
        [torch.zeros(n_norm, dtype=torch.long), torch.ones(n_anom, dtype=torch.long)]
    )
    return x_train, y_train, x_test, y_test


def build_task(task_name: str, seed: int = 42, batch_size: int = 32) -> TaskBundle:
    """Create a benchmark task by name ('kws', 'vww', 'cifar10', 'anomaly')."""
    torch.manual_seed(seed)
    name = task_name.lower()
    if name == "kws":
        in_shape = (1, 1, 32, 16)
        x_tr, y_tr = _make_classification_data(480, in_shape[1:], 12, seed=seed)
        x_te, y_te = _make_classification_data(240, in_shape[1:], 12, seed=seed + 100)
        return TaskBundle(
            name="kws",
            task_type="classification",
            num_classes=12,
            input_shape=in_shape,
            model=KWSNet(num_classes=12, width=32),
            train_loader=DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True),
            test_loader=DataLoader(TensorDataset(x_te, y_te), batch_size=batch_size),
            dataset_note="Synthetic 12-class spectrogram proxy for Speech Commands",
        )
    if name == "vww":
        in_shape = (1, 3, 32, 32)
        x_tr, y_tr = _make_classification_data(360, in_shape[1:], 2, seed=seed)
        x_te, y_te = _make_classification_data(160, in_shape[1:], 2, seed=seed + 100)
        return TaskBundle(
            name="vww",
            task_type="classification",
            num_classes=2,
            input_shape=in_shape,
            model=VWWNet(num_classes=2, width=24),
            train_loader=DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True),
            test_loader=DataLoader(TensorDataset(x_te, y_te), batch_size=batch_size),
            dataset_note="Synthetic 2-class 32x32 proxy for Visual Wake Words",
        )
    if name == "cifar10":
        in_shape = (1, 3, 32, 32)
        x_tr, y_tr = _make_classification_data(500, in_shape[1:], 10, seed=seed)
        x_te, y_te = _make_classification_data(200, in_shape[1:], 10, seed=seed + 100)
        return TaskBundle(
            name="cifar10",
            task_type="classification",
            num_classes=10,
            input_shape=in_shape,
            model=CifarTinyNet(num_classes=10, width=32),
            train_loader=DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True),
            test_loader=DataLoader(TensorDataset(x_te, y_te), batch_size=batch_size),
            dataset_note="Synthetic 10-class 32x32 proxy for CIFAR-10",
        )
    if name == "anomaly":
        in_shape = (1, 64)
        x_tr, y_tr, x_te, y_te = _make_anomaly_data(360, 160, 64, seed=seed)
        return TaskBundle(
            name="anomaly",
            task_type="anomaly",
            num_classes=2,
            input_shape=in_shape,
            model=AnomalyAutoencoder(in_dim=64, bottleneck=8),
            train_loader=DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True),
            test_loader=DataLoader(TensorDataset(x_te, y_te), batch_size=batch_size),
            dataset_note="Synthetic 64-dim subspace proxy for ToyADMOS",
        )
    raise ValueError(f"Unknown benchmark task: {task_name}")


def train_task_model(
    bundle: TaskBundle, epochs: int = 8, lr: float = 3e-3, seed: int = 42
) -> nn.Module:
    """Train a benchmark model deterministically."""
    torch.manual_seed(seed)
    model = bundle.model
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    if bundle.task_type == "classification":
        criterion: nn.Module = nn.CrossEntropyLoss()
        for _ in range(epochs):
            for xb, yb in bundle.train_loader:
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
    else:
        criterion = nn.MSELoss()
        for _ in range(epochs):
            for xb, _ in bundle.train_loader:
                optimizer.zero_grad()
                recon = model(xb)
                loss = criterion(recon, xb)
                loss.backward()
                optimizer.step()
    return model


def evaluate_task_model(bundle: TaskBundle, model: nn.Module | None = None) -> dict[str, Any]:
    """Evaluate top-1 accuracy and per-class accuracy (or anomaly detection accuracy)."""
    m = model or bundle.model
    m.eval()

    if bundle.task_type == "classification":
        correct = 0
        total = 0
        cls_correct = [0] * bundle.num_classes
        cls_total = [0] * bundle.num_classes
        with torch.no_grad():
            for xb, yb in bundle.test_loader:
                preds = m(xb).argmax(dim=1)
                for p, y in zip(preds.tolist(), yb.tolist(), strict=True):
                    total += 1
                    cls_total[y] += 1
                    if p == y:
                        correct += 1
                        cls_correct[y] += 1
        per_class = {
            str(c): (cls_correct[c] / cls_total[c] if cls_total[c] > 0 else 0.0)
            for c in range(bundle.num_classes)
        }
        return {
            "accuracy": correct / max(total, 1),
            "per_class_accuracy": per_class,
            "total_samples": total,
        }

    # Anomaly detection: compute MSE per sample, threshold at 95th percentile of train MSE
    train_errs = []
    with torch.no_grad():
        for xb, _ in bundle.train_loader:
            recon = m(xb)
            mse = ((recon - xb) ** 2).mean(dim=1)
            train_errs.extend(mse.tolist())
    threshold = float(np.percentile(train_errs, 95))

    correct = 0
    total = 0
    cls_correct = [0, 0]
    cls_total = [0, 0]
    with torch.no_grad():
        for xb, yb in bundle.test_loader:
            recon = m(xb)
            mse = ((recon - xb) ** 2).mean(dim=1)
            preds = (mse > threshold).long()
            for p, y in zip(preds.tolist(), yb.tolist(), strict=True):
                total += 1
                cls_total[y] += 1
                if p == y:
                    correct += 1
                    cls_correct[y] += 1
    per_class = {
        "0_normal": cls_correct[0] / max(cls_total[0], 1),
        "1_anomaly": cls_correct[1] / max(cls_total[1], 1),
    }
    return {
        "accuracy": correct / max(total, 1),
        "per_class_accuracy": per_class,
        "total_samples": total,
        "threshold": threshold,
    }
