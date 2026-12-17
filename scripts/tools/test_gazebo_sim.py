"""Tests for Gazebo Harmonic SDF generation, NumpyActorPolicy, and headless Gazebo smoke run."""

from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gazebo_sim.build_gazebo_model import (  # noqa: E402
    GZ_LEFT_WHEEL_JOINT,
    GZ_RIGHT_WHEEL_JOINT,
    build_gazebo_sdf,
)
from scripts.eval.gazebo_rl_controller import (  # noqa: E402
    BaselinePDController,
    NumpyActorPolicy,
)


def test_build_gazebo_sdf_resolves_meshes_and_plugins(tmp_path: Path) -> None:
    out_sdf = tmp_path / "self_balancing_bot.sdf"
    res = build_gazebo_sdf(
        urdf_path=PROJECT_ROOT / "assets" / "urdf" / "self_balancing_bot.urdf",
        output_path=out_sdf,
    )
    assert res.is_file()

    root = ET.parse(res).getroot()
    uris = [el.text for el in root.findall(".//mesh/uri")]
    assert len(uris) == 14
    for uri in uris:
        assert uri is not None and uri.startswith("file://")
        assert "%20" not in uri
        assert Path(uri[len("file://") :]).is_file()

    imu = root.find(".//sensor[@name='imu_sensor']")
    assert imu is not None and imu.attrib.get("type") == "imu"
    assert imu.findtext("topic") == "/imu"

    plugins = [p.attrib.get("filename") for p in root.findall(".//plugin")]
    assert "gz-sim-joint-state-publisher-system" in plugins
    assert plugins.count("gz-sim-apply-joint-force-system") == 2

    joint_names = [el.text for el in root.findall(".//plugin[@filename='gz-sim-apply-joint-force-system']/joint_name")]
    assert joint_names == [GZ_LEFT_WHEEL_JOINT, GZ_RIGHT_WHEEL_JOINT]


def test_numpy_actor_policy_and_pd_controller(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    w0 = rng.normal(0.0, 0.1, size=(64, 5)).astype(np.float32)
    b0 = rng.normal(0.0, 0.05, size=(64,)).astype(np.float32)
    w1 = rng.normal(0.0, 0.1, size=(32, 64)).astype(np.float32)
    b1 = rng.normal(0.0, 0.05, size=(32,)).astype(np.float32)
    w2 = rng.normal(0.0, 0.1, size=(1, 32)).astype(np.float32)
    b2 = np.array([0.02], dtype=np.float32)
    obs_mean = np.array([0.01, -0.02, 0.1, 0.0, 0.0], dtype=np.float32)
    obs_std = np.array([0.2, 0.5, 2.0, 0.5, 0.2], dtype=np.float32)

    npz_path = tmp_path / "actor_weights.npz"
    np.savez(
        str(npz_path),
        weights_0=w0,
        bias_0=b0,
        weights_1=w1,
        bias_1=b1,
        weights_2=w2,
        bias_2=b2,
        obs_mean=obs_mean,
        obs_std=obs_std,
        activation=np.array("elu"),
        obs_dim=np.array(5, dtype=np.int64),
    )

    policy = NumpyActorPolicy(npz_path)
    obs = np.array([0.05, -0.1, 0.5, 0.1, -0.03], dtype=np.float32)
    out = policy(obs)

    def _elu(z: np.ndarray) -> np.ndarray:
        return np.where(z > 0.0, z, np.exp(z) - 1.0)

    x = (obs - obs_mean) / (obs_std + 1e-8)
    expected = float(np.clip((w2 @ _elu(w1 @ _elu(w0 @ x + b0) + b1) + b2)[0], -1.0, 1.0))
    assert np.isclose(out, expected, atol=1e-6)

    pd = BaselinePDController()
    assert pd(np.array([0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)) < 0.0
    assert pd(np.array([-0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)) > 0.0


def test_gazebo_headless_world_smoke() -> None:
    world_sdf = PROJECT_ROOT / "gazebo_sim" / "balance_world.sdf"
    cmd = f"source /opt/ros/jazzy/setup.bash && gz sim -s -r --iterations 20 '{world_sdf}'"
    proc = subprocess.run(
        ["bash", "-lc", cmd],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ},
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
