"""Pydantic-validated target device profile and YAML loader."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

DType = Literal["fp32", "fp16", "int8", "int6", "int4", "int2"]


class DeviceProfile(BaseModel):
    """Hardware and energy specification for a target IoT/MCU device."""

    name: str = Field(..., min_length=1, max_length=64)
    arch: str = Field(default="generic", min_length=1)
    flash_bytes: int = Field(..., gt=0)
    ram_bytes: int = Field(..., gt=0)
    cpu_mhz: float = Field(..., gt=0)
    has_fpu: bool = False
    has_simd: bool = False
    supported_dtypes: list[DType] = Field(..., min_length=1)
    energy_per_mac_nj: dict[DType, float] = Field(..., min_length=1)
    idle_power_mw: float = Field(..., ge=0)
    active_power_mw: float = Field(..., gt=0)
    thermal_limit_c: float = Field(..., gt=0, le=150.0)
    battery_mah: float = Field(..., gt=0)
    voltage: float = Field(..., gt=0, le=24.0)
    latency_budget_ms: float = Field(default=100.0, gt=0)

    @field_validator("energy_per_mac_nj")
    @classmethod
    def _validate_positive_energy(cls, v: dict[DType, float]) -> dict[DType, float]:
        for dtype, val in v.items():
            if val <= 0:
                raise ValueError(f"energy_per_mac_nj[{dtype}] must be > 0, got {val}")
        return v

    @model_validator(mode="after")
    def _validate_consistency(self) -> DeviceProfile:
        if self.active_power_mw < self.idle_power_mw:
            raise ValueError(
                f"active_power_mw ({self.active_power_mw}) must be >= "
                f"idle_power_mw ({self.idle_power_mw})"
            )
        missing = [dt for dt in self.supported_dtypes if dt not in self.energy_per_mac_nj]
        if missing:
            raise ValueError(
                f"energy_per_mac_nj missing entries for supported_dtypes: {missing}"
            )
        return self

    @property
    def battery_energy_mwh(self) -> float:
        """Total nominal battery energy in mWh."""
        return self.battery_mah * self.voltage

    @property
    def battery_energy_mj(self) -> float:
        """Total nominal battery energy in mJ (1 mWh = 3600 mJ)."""
        return self.battery_energy_mwh * 3600.0


def get_default_devices_dir() -> Path:
    """Return the default configs/devices directory relative to the repo root."""
    return Path(__file__).resolve().parents[2] / "configs" / "devices"


def load_device_profile(name_or_path: str | Path, devices_dir: Path | None = None) -> DeviceProfile:
    """Load and validate a DeviceProfile from a YAML file path or profile name."""
    candidate = Path(name_or_path)
    if candidate.is_file():
        path = candidate
    else:
        base = devices_dir or get_default_devices_dir()
        stem = str(name_or_path)
        if not stem.endswith((".yaml", ".yml")):
            path = base / f"{stem}.yaml"
        else:
            path = base / stem
        if not path.is_file():
            raise FileNotFoundError(f"Device profile not found: {name_or_path} (checked {path})")

    raw_text = path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        raise ValueError(
            f"Invalid device profile YAML in {path}: expected mapping, got {type(data)}"
        )
    return DeviceProfile.model_validate(data)


def list_device_profiles(devices_dir: Path | None = None) -> list[DeviceProfile]:
    """Load all valid YAML device profiles from the devices directory."""
    base = devices_dir or get_default_devices_dir()
    if not base.is_dir():
        return []
    profiles: list[DeviceProfile] = []
    for path in sorted(base.glob("*.yaml")):
        profiles.append(load_device_profile(path))
    return profiles
