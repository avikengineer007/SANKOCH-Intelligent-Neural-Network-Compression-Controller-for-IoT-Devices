"""Tests for DeviceProfile schema, YAML loading, and CLI profile commands."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from sankoch.cli import app
from sankoch.profile.device import (
    DeviceProfile,
    list_device_profiles,
    load_device_profile,
)

runner = CliRunner()

EXPECTED_PROFILES = ["esp32-s3", "nrf52840", "rp2040", "rpi-class", "stm32f4", "stm32h7"]


def test_load_all_default_profiles() -> None:
    profiles = list_device_profiles()
    names = sorted(p.name for p in profiles)
    assert names == EXPECTED_PROFILES
    for p in profiles:
        assert p.flash_bytes > 0
        assert p.ram_bytes > 0
        assert p.battery_energy_mj > 0


@pytest.mark.parametrize("name", EXPECTED_PROFILES)
def test_load_each_profile_by_name(name: str) -> None:
    p = load_device_profile(name)
    assert isinstance(p, DeviceProfile)
    assert p.name == name


def test_missing_profile_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_device_profile("nonexistent-board-xyz")


def test_invalid_yaml_rejected(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("- not a mapping\n- 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected mapping"):
        load_device_profile(bad_file)


def test_invalid_negative_flash_rejected(tmp_path: Path) -> None:
    bad_file = tmp_path / "neg.yaml"
    bad_file.write_text(
        """
name: bad-board
flash_bytes: -1024
ram_bytes: 1024
cpu_mhz: 100
supported_dtypes: [int8]
energy_per_mac_nj: {int8: 1.0}
idle_power_mw: 1.0
active_power_mw: 10.0
thermal_limit_c: 85.0
battery_mah: 500.0
voltage: 3.3
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_device_profile(bad_file)


def test_missing_energy_dtype_rejected(tmp_path: Path) -> None:
    bad_file = tmp_path / "missing_dtype.yaml"
    bad_file.write_text(
        """
name: bad-board
flash_bytes: 1024
ram_bytes: 1024
cpu_mhz: 100
supported_dtypes: [int8, int4]
energy_per_mac_nj: {int8: 1.0}
idle_power_mw: 1.0
active_power_mw: 10.0
thermal_limit_c: 85.0
battery_mah: 500.0
voltage: 3.3
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_device_profile(bad_file)


def test_cli_profile_list_and_show() -> None:
    res = runner.invoke(app, ["profile", "--list"])
    assert res.exit_code == 0
    for name in EXPECTED_PROFILES:
        assert name in res.stdout

    res_show = runner.invoke(app, ["profile", "--show", "rp2040"])
    assert res_show.exit_code == 0
    assert '"name": "rp2040"' in res_show.stdout
