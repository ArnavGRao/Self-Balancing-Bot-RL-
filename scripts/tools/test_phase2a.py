"""Tests for Phase 2A modular hardware_connection/ folder and firmware scaffold."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HW_DIR = PROJECT_ROOT / "hardware_connection"


def test_hardware_connection_layout_and_includes() -> None:
    expected_files = (
        "hardware_connection.ino",
        "policy_weights.h",
        "policy_net.h",
        "imu.h",
        "motors.h",
        "rl_logger.py",
    )
    for fname in expected_files:
        assert (HW_DIR / fname).is_file(), f"Missing hardware_connection/{fname}"

    ino_text = (HW_DIR / "hardware_connection.ino").read_text(encoding="utf-8")
    for hdr in ("policy_weights.h", "policy_net.h", "imu.h", "motors.h"):
        assert f'#include "{hdr}"' in ino_text
    assert 'BT_DEVICE_NAME = "ESP32_Balance_Bot"' in ino_text
    assert "CONTROL_PERIOD_US = 10000" in ino_text
    assert "FALL_LIMIT_ANGLE = 45.0f" in ino_text


def test_imu_and_motors_match_reference_constants() -> None:
    imu_text = (HW_DIR / "imu.h").read_text(encoding="utf-8")
    for snippet in (
        "MPU_ADDR = 0x68",
        "I2C_SDA_PIN = 21",
        "I2C_SCL_PIN = 22",
        "I2C_FREQ_HZ = 400000",
        "COMP_FILTER_ALPHA = 0.98f",
        "I2C_MAX_CONSEC_FAILS = 10",
    ):
        assert snippet in imu_text

    motors_text = (HW_DIR / "motors.h").read_text(encoding="utf-8")
    for snippet in (
        "#define PIN_MOTOR_ENA 25",
        "#define PIN_MOTOR_IN1 26",
        "#define PIN_MOTOR_IN2 27",
        "#define PIN_MOTOR_IN3 32",
        "#define PIN_MOTOR_IN4 33",
        "#define PIN_MOTOR_ENB 14",
        "#define PIN_ENCODER_L 34",
        "#define PIN_ENCODER_R 35",
        "PWM_MAX_DEFAULT = 140",
        "MAX_SLEW_STEP = 20.0f",
        "EFFORT_ZERO_ZONE = 1.0f",
        "KICK_MS = 40",
        "STALL_TIMEOUT_MS = 2000",
    ):
        assert snippet in motors_text


def test_rl_logger_scaffold_import_and_csv_columns() -> None:
    spec = importlib.util.spec_from_file_location("rl_logger", HW_DIR / "rl_logger.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rl_logger"] = mod
    spec.loader.exec_module(mod)

    assert mod.ESP32_MAC == "6C:C8:40:06:41:52"
    assert mod.CSV_COLUMNS == [
        "t_ms",
        "dt_us",
        "raw_ax",
        "raw_ay",
        "raw_az",
        "raw_gx",
        "raw_gy",
        "raw_gz",
        "pitch_deg",
        "gyro_pitch_dps",
        "gyro_yaw_dps",
        "rl_action",
        "eff_L",
        "eff_R",
        "signed_pwm_L",
        "signed_pwm_R",
        "enc_delta_L",
        "enc_delta_R",
        "speed_L",
        "speed_R",
        "armed",
        "tripped",
    ]
    args = mod.parse_args([])
    assert args.mac == "6C:C8:40:06:41:52"
    assert args.port == 1


def test_policy_headers_cpp_syntax_clean() -> None:
    gxx = shutil.which("g++")
    if gxx is None:
        return
    res = subprocess.run(
        [
            gxx,
            "-std=c++17",
            "-fsyntax-only",
            "-Wall",
            "-Wextra",
            "-x",
            "c++",
            str(HW_DIR / "policy_net.h"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"g++ failed:\n{res.stderr}"
