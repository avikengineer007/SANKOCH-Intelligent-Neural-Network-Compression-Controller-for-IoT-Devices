"""Learned surrogate cost model with uncertainty and active-learning hook."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import qmc
from sklearn.ensemble import RandomForestRegressor

from sankoch.analyze.graph import ModelGraph
from sankoch.profile.backends import MeasurementBackend
from sankoch.profile.device import DeviceProfile


@dataclass
class SurrogatePrediction:
    """Predicted hardware cost with ensemble uncertainty."""

    latency_ms: float
    energy_mj: float
    peak_ram_bytes: float
    latency_std: float
    energy_std: float
    peak_ram_std: float
    used_real_measurement: bool = False

    @property
    def relative_uncertainty(self) -> float:
        return max(
            self.latency_std / max(self.latency_ms, 1e-6),
            self.energy_std / max(self.energy_mj, 1e-6),
        )


def extract_features(graph: ModelGraph, profile: DeviceProfile) -> np.ndarray:
    """Extract fixed-length numerical feature vector from (ModelGraph, DeviceProfile)."""
    total_macs = float(graph.total_macs)
    total_params = float(graph.total_params)
    total_w_bytes = float(graph.total_weight_bytes)
    peak_act = float(graph.peak_activation_bytes)

    bit_widths = [lyr.bit_width for lyr in graph.layers if lyr.params > 0]
    mean_bw = float(np.mean(bit_widths)) if bit_widths else 8.0
    min_bw = float(np.min(bit_widths)) if bit_widths else 8.0
    dw_macs = sum(lyr.macs for lyr in graph.layers if lyr.op_type == "DepthwiseConv2d")
    dw_frac = dw_macs / max(total_macs, 1.0)
    int4_macs = sum(lyr.macs for lyr in graph.layers if lyr.bit_width <= 4)
    int4_frac = int4_macs / max(total_macs, 1.0)

    return np.array(
        [
            total_macs,
            total_params,
            total_w_bytes,
            peak_act,
            float(len(graph.layers)),
            mean_bw,
            min_bw,
            dw_frac,
            int4_frac,
            float(profile.cpu_mhz),
            float(profile.ram_bytes),
            float(profile.flash_bytes),
            1.0 if profile.has_fpu else 0.0,
            1.0 if profile.has_simd else 0.0,
            float(profile.active_power_mw),
        ],
        dtype=np.float64,
    )


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true), 1e-6)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)


class SurrogateCostModel:
    """Random-forest ensemble surrogate predicting latency, energy, and peak RAM."""

    def __init__(
        self,
        uncertainty_threshold: float = 0.25,
        n_estimators: int = 40,
        seed: int = 42,
    ) -> None:
        self.uncertainty_threshold = uncertainty_threshold
        self.seed = seed
        self.lat_model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=seed, n_jobs=1
        )
        self.eng_model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=seed + 1, n_jobs=1
        )
        self.ram_model = RandomForestRegressor(
            n_estimators=n_estimators, random_state=seed + 2, n_jobs=1
        )
        self.is_fitted = False
        self.real_measurements_count = 0
        self.X_train: list[np.ndarray] = []
        self.y_lat: list[float] = []
        self.y_eng: list[float] = []
        self.y_ram: list[float] = []

    def fit_from_backend(
        self,
        base_graph: ModelGraph,
        profile: DeviceProfile,
        backend: MeasurementBackend,
        budget: int = 300,
    ) -> dict[str, Any]:
        """Collect space-filling samples from backend and train surrogate models."""
        sampler = qmc.LatinHypercube(d=3, seed=self.seed)
        samples = sampler.random(n=budget)
        # Scale factors for synthetic graph variants:
        # col 0: channel/mac scale [0.15, 1.0], col 1: bit_width choice, col 2: act scale [0.2, 1.0]
        bw_choices = [4, 6, 8, 32] if "fp32" in profile.supported_dtypes else [4, 6, 8]

        X_list: list[np.ndarray] = []
        y_lat: list[float] = []
        y_eng: list[float] = []
        y_ram: list[float] = []

        for row in samples:
            mac_scale = 0.15 + 0.85 * float(row[0])
            bw = bw_choices[min(len(bw_choices) - 1, int(row[1] * len(bw_choices)))]
            act_scale = 0.2 + 0.8 * float(row[2])

            variant = _scale_graph(
                base_graph, mac_scale=mac_scale, act_scale=act_scale, bit_width=bw
            )
            rec = backend.measure_all(variant)
            X_list.append(extract_features(variant, profile))
            y_lat.append(rec.latency_ms)
            y_eng.append(rec.energy_mj)
            y_ram.append(float(rec.peak_ram_bytes))
            self.real_measurements_count += 1

        X = np.vstack(X_list)
        lat_arr = np.array(y_lat, dtype=np.float64)
        eng_arr = np.array(y_eng, dtype=np.float64)
        ram_arr = np.array(y_ram, dtype=np.float64)

        # 80/20 deterministic split for honest held-out MAPE
        n_train = max(10, int(0.8 * len(X)))
        self.X_train = list(X[:n_train])
        self.y_lat = list(lat_arr[:n_train])
        self.y_eng = list(eng_arr[:n_train])
        self.y_ram = list(ram_arr[:n_train])

        self._fit_arrays(X[:n_train], lat_arr[:n_train], eng_arr[:n_train], ram_arr[:n_train])

        # Evaluate on held-out 20%
        X_val = X[n_train:]
        lat_pred = self.lat_model.predict(X_val)
        eng_pred = self.eng_model.predict(X_val)
        ram_pred = self.ram_model.predict(X_val)
        metrics = {
            "budget": budget,
            "train_samples": n_train,
            "val_samples": len(X_val),
            "latency_mape_pct": round(_mape(lat_arr[n_train:], lat_pred), 2),
            "energy_mape_pct": round(_mape(eng_arr[n_train:], eng_pred), 2),
            "peak_ram_mape_pct": round(_mape(ram_arr[n_train:], ram_pred), 2),
        }
        # Refit on all budget samples for downstream search
        self.X_train = list(X)
        self.y_lat = list(lat_arr)
        self.y_eng = list(eng_arr)
        self.y_ram = list(ram_arr)
        self._fit_arrays(X, lat_arr, eng_arr, ram_arr)
        return metrics

    def _fit_arrays(
        self, X: np.ndarray, y_lat: np.ndarray, y_eng: np.ndarray, y_ram: np.ndarray
    ) -> None:
        self.lat_model.fit(X, y_lat)
        self.eng_model.fit(X, y_eng)
        self.ram_model.fit(X, y_ram)
        self.is_fitted = True

    def predict(self, graph: ModelGraph, profile: DeviceProfile) -> SurrogatePrediction:
        """Predict cost and ensemble standard deviation across trees."""
        if not self.is_fitted:
            raise RuntimeError("SurrogateCostModel must be fitted before calling predict().")
        feat = extract_features(graph, profile).reshape(1, -1)
        lat_trees = np.array([t.predict(feat)[0] for t in self.lat_model.estimators_])
        eng_trees = np.array([t.predict(feat)[0] for t in self.eng_model.estimators_])
        ram_trees = np.array([t.predict(feat)[0] for t in self.ram_model.estimators_])
        return SurrogatePrediction(
            latency_ms=float(np.mean(lat_trees)),
            energy_mj=float(np.mean(eng_trees)),
            peak_ram_bytes=float(np.mean(ram_trees)),
            latency_std=float(np.std(lat_trees)),
            energy_std=float(np.std(eng_trees)),
            peak_ram_std=float(np.std(ram_trees)),
            used_real_measurement=False,
        )

    def predict_or_measure(
        self,
        graph: ModelGraph,
        profile: DeviceProfile,
        backend: MeasurementBackend | None = None,
    ) -> SurrogatePrediction:
        """Active-learning hook: fall back to real measurement when uncertainty is high."""
        pred = self.predict(graph, profile)
        if backend is not None and pred.relative_uncertainty > self.uncertainty_threshold:
            rec = backend.measure_all(graph)
            self.real_measurements_count += 1
            return SurrogatePrediction(
                latency_ms=rec.latency_ms,
                energy_mj=rec.energy_mj,
                peak_ram_bytes=float(rec.peak_ram_bytes),
                latency_std=0.0,
                energy_std=0.0,
                peak_ram_std=0.0,
                used_real_measurement=True,
            )
        return pred


def _scale_graph(
    base_graph: ModelGraph, mac_scale: float, act_scale: float, bit_width: int
) -> ModelGraph:
    """Create a scaled ModelGraph copy for surrogate space-filling sampling."""
    from sankoch.analyze.graph import LayerInfo

    new_layers: list[LayerInfo] = []
    for lyr in base_graph.layers:
        new_macs = int(round(lyr.macs * mac_scale))
        new_params = int(round(lyr.params * mac_scale))
        new_w_bytes = int(round(new_params * (bit_width / 8.0)))
        new_act = max(1, int(round(lyr.activation_bytes * act_scale)))
        new_layers.append(
            LayerInfo(
                name=lyr.name,
                op_type=lyr.op_type,
                input_shape=lyr.input_shape,
                output_shape=lyr.output_shape,
                params=new_params,
                macs=new_macs,
                weight_bytes=new_w_bytes,
                activation_bytes=new_act,
                in_channels=lyr.in_channels,
                out_channels=lyr.out_channels,
                kernel_size=lyr.kernel_size,
                stride=lyr.stride,
                groups=lyr.groups,
                bit_width=bit_width,
                pruned_ratio=1.0 - mac_scale,
                parents=list(lyr.parents),
            )
        )
    return ModelGraph(name=base_graph.name, input_shape=base_graph.input_shape, layers=new_layers)
