"""Phase 1 verification tests: URDF migration, physical checks, timing, and ESP32 actuator limits."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaac_lab.self_balancing_bot.mdp.actuators import Esp32MotorDriverModel  # noqa: E402
from isaac_lab.self_balancing_bot.robot_cfg import (  # noqa: E402
    CONTROL_DT,
    CONTROL_FREQ_HZ,
    DECIMATION,
    PWM_CAP,
    PWM_MAX,
    PWM_SLEW_PER_STEP,
    SIM_DT,
    UNLOADED_MASS_KG,
    WHEEL_DRIVE_SIGNS,
    WHEEL_RADIUS_M,
)
from scripts.tools.verify_urdf import verify_urdf  # noqa: E402


def test_urdf_migrated_and_old_folder_removed() -> None:
    assert not (PROJECT_ROOT / "UrdfFiles").exists(), "UrdfFiles/ should have been deleted"

    urdf_path = PROJECT_ROOT / "assets" / "urdf" / "self_balancing_bot.urdf"
    assert urdf_path.is_file()
    assert (PROJECT_ROOT / "assets" / "urdf" / "robot_meta.xml").is_file()

    urdf_text = urdf_path.read_text(encoding="utf-8")
    assert "package://" not in urdf_text
    assert "meshes/" in urdf_text

    meshes_dir = PROJECT_ROOT / "assets" / "urdf" / "meshes"
    dae_files = list(meshes_dir.glob("*.dae"))
    assert len(dae_files) == 14


def test_verify_urdf_script_and_physical_properties() -> None:
    urdf_path = PROJECT_ROOT / "assets" / "urdf" / "self_balancing_bot.urdf"
    summary = verify_urdf(urdf_path, verbose=False)

    assert not summary.missing_meshes
    assert not summary.inertia_errors
    assert np.isclose(summary.total_mass_kg, UNLOADED_MASS_KG, atol=1e-6)
    assert np.isclose(summary.wheel_radius_m, WHEEL_RADIUS_M, atol=1e-6)
    # CoM must be above wheel axle (+Z) for an inverted pendulum
    assert summary.com_rel_axle_m[2] > 0.04

    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "tools" / "verify_urdf.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "0.5000 kg" in proc.stdout
    assert "0.0325 m" in proc.stdout


def test_simulation_timing_matches_100hz_loop() -> None:
    assert np.isclose(CONTROL_FREQ_HZ, 100.0)
    assert np.isclose(CONTROL_DT, 0.01)
    assert np.isclose(SIM_DT * DECIMATION, CONTROL_DT)


def test_esp32_pwm_cap_and_slew_rate_limiter() -> None:
    driver = Esp32MotorDriverModel(num_envs=2, max_motor_torque_nm=0.25)

    # Ramp from 0 to +1.0 -> target 140 PWM, limited to 20 PWM per 10 ms step
    expected_ramp = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 140.0]
    for exp_pwm in expected_ramp:
        cmd = driver.step(np.array([1.5, -1.5], dtype=np.float32))
        assert np.allclose(cmd.pwm, [exp_pwm, -exp_pwm], atol=1e-5)
        assert np.allclose(cmd.duty, [exp_pwm / PWM_MAX, -exp_pwm / PWM_MAX], atol=1e-6)

    # Reset only env 0, keep env 1 at -140 PWM
    driver.reset(env_ids=np.array([0]))
    assert np.allclose(driver.prev_pwm, [0.0, -PWM_CAP], atol=1e-5)

    # Step env 0 to -1.0 (0 -> -30) and env 1 to +1.0 (-140 -> -110)
    cmd = driver.step(np.array([-1.0, 1.0], dtype=np.float32))
    assert np.allclose(cmd.pwm, [-PWM_SLEW_PER_STEP, -PWM_CAP + PWM_SLEW_PER_STEP], atol=1e-5)

    # Check wheel torque signs match WHEEL_DRIVE_SIGNS
    assert cmd.wheel_torques.shape == (2, 2)
    expected_t0 = cmd.duty[0] * 0.25 * np.array(WHEEL_DRIVE_SIGNS, dtype=np.float32)
    assert np.allclose(cmd.wheel_torques[0], expected_t0, atol=1e-6)


def test_colab_and_converter_scripts_exist() -> None:
    assert (PROJECT_ROOT / "scripts" / "tools" / "convert_urdf_to_usd.py").is_file()
    assert (PROJECT_ROOT / "colab" / "setup_colab.sh").is_file()
    assert (PROJECT_ROOT / "colab" / "detect_gpu.py").is_file()
    assert (PROJECT_ROOT / "colab" / "README.md").is_file()


@pytest.mark.parametrize(
    ("mock_spec", "expected_tier", "expected_envs"),
    [
        ("NVIDIA A100-SXM4-40GB,40960", "a100", "2048"),
        ("NVIDIA L4,23034", "l4", "1536"),
        ("Tesla T4,15360", "t4_or_16gb", "512"),
    ],
)
def test_colab_gpu_fallback_tiers(
    tmp_path: Path, mock_spec: str, expected_tier: str, expected_envs: str
) -> None:
    env_file = tmp_path / "runtime_profile.env"
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "colab" / "detect_gpu.py"),
            "--mock-gpu",
            mock_spec,
            "--write-env",
            str(env_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert f"GPU_TIER={expected_tier}" in proc.stdout
    assert f"RECOMMENDED_NUM_ENVS={expected_envs}" in proc.stdout
    env_text = env_file.read_text(encoding="utf-8")
    assert f"GPU_TIER={expected_tier}" in env_text
    assert f"RECOMMENDED_NUM_ENVS={expected_envs}" in env_text


def test_colab_gpu_insufficient_vram_fails() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "colab" / "detect_gpu.py"),
            "--mock-gpu",
            "LowVRAM GPU,4096",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "L4 -> T4 (or A100 if available)" in proc.stderr
