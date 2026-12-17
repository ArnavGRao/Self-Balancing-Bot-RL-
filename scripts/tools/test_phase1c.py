"""Sub-Phase 1C verification tests: Asymmetric PPO config, obs/filter/history, rewards, terminations, and actuator safety."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaac_lab.self_balancing_bot.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    SelfBalancingBotPPORunnerCfg,
)
from isaac_lab.self_balancing_bot.envs.balance_env import (  # noqa: E402
    extract_pitch_from_quat_wxyz,
    extract_pitch_from_quat_xyzw,
)
from isaac_lab.self_balancing_bot.envs.balance_env_cfg import BalanceEnvSpec  # noqa: E402
from isaac_lab.self_balancing_bot.mdp.actuators import Esp32MotorDriverModel  # noqa: E402
from isaac_lab.self_balancing_bot.mdp.observations import (  # noqa: E402
    ACTOR_OBS_DIM,
    CRITIC_OBS_DIM,
    ComplementaryFilter98_2,
    ObservationHistoryBuffer,
    compute_actor_obs,
    compute_critic_obs,
)
from isaac_lab.self_balancing_bot.mdp.rewards import (  # noqa: E402
    RewardWeightsCfg,
    compute_rewards,
)
from isaac_lab.self_balancing_bot.mdp.terminations import compute_terminations  # noqa: E402
from isaac_lab.self_balancing_bot.robot_cfg import (  # noqa: E402
    EFFORT_ZERO_ZONE,
    PWM_CAP,
    PWM_SLEW_PER_STEP,
    TIP_OVER_ANGLE_RAD,
)


def test_actuator_deadzone_and_tip_over_cutoff() -> None:
    assert PWM_SLEW_PER_STEP == 20.0
    assert EFFORT_ZERO_ZONE == 1.0

    driver = Esp32MotorDriverModel(num_envs=2, max_motor_torque_nm=0.25)

    # Action giving target_pwm = 0.005 * 140 = 0.7 < EFFORT_ZERO_ZONE (1.0) -> zeroed
    cmd_tiny = driver.step(np.array([0.005, -0.005], dtype=np.float32))
    assert np.allclose(cmd_tiny.pwm, [0.0, 0.0])
    assert np.allclose(cmd_tiny.wheel_torques, 0.0)

    # Ramp env 0 and env 1 normally for 2 steps (20 -> 40 PWM), then trip tip_over on env 1
    driver.step(np.array([1.0, 1.0], dtype=np.float32))
    cmd_tip = driver.step(
        np.array([1.0, 1.0], dtype=np.float32),
        tip_over=np.array([False, True]),
    )
    assert np.allclose(cmd_tip.pwm, [40.0, 0.0])
    assert np.allclose(cmd_tip.wheel_torques[1], [0.0, 0.0])
    assert np.isclose(driver.prev_pwm[1], 0.0)


def test_complementary_filter_and_history_buffer() -> None:
    flt = ComplementaryFilter98_2(num_envs=2, dt=0.01, alpha=0.98)
    flt.reset(init_pitch=np.array([0.1, -0.1], dtype=np.float32))
    out = flt.update(
        gyro_pitch_rad_s=np.array([1.0, -2.0], dtype=np.float32),
        accel_pitch_rad=np.array([0.2, 0.0], dtype=np.float32),
    )
    expected0 = 0.98 * (0.1 + 1.0 * 0.01) + 0.02 * 0.2
    expected1 = 0.98 * (-0.1 - 2.0 * 0.01) + 0.02 * 0.0
    assert np.allclose(out, [expected0, expected1], atol=1e-6)

    # history_len=1 passthrough
    buf1 = ObservationHistoryBuffer(num_envs=2, obs_dim=4, history_len=1)
    obs1 = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.float32)
    assert np.allclose(buf1.update(obs1), obs1)

    # history_len=3 FIFO and selective reset
    buf3 = ObservationHistoryBuffer(num_envs=2, obs_dim=4, history_len=3)
    s1 = np.ones((2, 4), dtype=np.float32)
    s2 = 2.0 * np.ones((2, 4), dtype=np.float32)
    s3 = 3.0 * np.ones((2, 4), dtype=np.float32)
    buf3.update(s1)
    buf3.update(s2)
    stacked = buf3.update(s3)
    assert stacked.shape == (2, 12)
    assert np.allclose(stacked[0], [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])
    buf3.reset(env_ids=np.array([0]))
    stacked_after = buf3.update(4.0 * np.ones((2, 4), dtype=np.float32))
    assert np.allclose(stacked_after[0], [0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4])
    assert np.allclose(stacked_after[1], [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4])


def test_actor_critic_obs_and_quat_to_pitch() -> None:
    actor_obs = compute_actor_obs(
        pitch_rad=np.array([0.05, -0.05], dtype=np.float32),
        pitch_vel_rad_s=np.array([0.1, -0.1], dtype=np.float32),
        wheel_speed_rad_s=np.array([1.2, -0.8], dtype=np.float32),
        prev_action=np.array([0.25, -0.25], dtype=np.float32),
        est_pos_m=np.array([0.05, -0.02], dtype=np.float32),
    )
    assert ACTOR_OBS_DIM == 5
    assert actor_obs.shape == (2, ACTOR_OBS_DIM)
    assert np.allclose(actor_obs[:, 4], [0.05, -0.02])

    critic_obs = compute_critic_obs(
        true_pitch_rad=np.array([0.05, -0.05], dtype=np.float32),
        true_pitch_vel_rad_s=np.array([0.1, -0.1], dtype=np.float32),
        left_wheel_vel_rad_s=np.array([1.2, -0.8], dtype=np.float32),
        right_wheel_vel_rad_s=np.array([1.2, -0.8], dtype=np.float32),
        yaw_vel_rad_s=np.array([0.0, 0.05], dtype=np.float32),
        floor_static_friction=np.array([0.8, 0.6], dtype=np.float32),
        floor_dynamic_friction=np.array([0.6, 0.4], dtype=np.float32),
        left_motor_scale=np.array([1.0, 0.9], dtype=np.float32),
        right_motor_scale=np.array([1.0, 1.1], dtype=np.float32),
    )
    assert critic_obs.shape == (2, CRITIC_OBS_DIM)

    # Pure X-axis tilt of +0.2 rad and combined Z-yaw (pi/2) + X-tilt (+0.2 rad)
    theta = 0.2
    q_x = np.array([math.cos(theta / 2), math.sin(theta / 2), 0.0, 0.0], dtype=np.float32)
    yaw = math.pi / 2.0
    q_z = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], dtype=np.float32)
    # Quaternion product q_z * q_x
    w1, x1, y1, z1 = q_z
    w2, x2, y2, z2 = q_x
    q_zx = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float32,
    )
    pitches = extract_pitch_from_quat_wxyz(np.stack([q_x, q_zx], axis=0))
    assert np.allclose(pitches, [theta, theta], atol=1e-5)

    # Same orientation in Isaac Lab 3.0 (x, y, z, w) convention
    q_x_xyzw = np.array([q_x[1], q_x[2], q_x[3], q_x[0]], dtype=np.float32)
    q_zx_xyzw = np.array([q_zx[1], q_zx[2], q_zx[3], q_zx[0]], dtype=np.float32)
    pitches_xyzw = extract_pitch_from_quat_xyzw(np.stack([q_x_xyzw, q_zx_xyzw], axis=0))
    assert np.allclose(pitches_xyzw, [theta, theta], atol=1e-5)


def test_rewards_and_terminations() -> None:
    cfg = RewardWeightsCfg()
    # Env 0: upright & smooth; Env 1: tilted & high speed; Env 2: jerky; Env 3: tipped over
    total, terms = compute_rewards(
        true_pitch_rad=np.array([0.0, 0.35, 0.0, 0.9], dtype=np.float32),
        wheel_speed_rad_s=np.array([0.0, 5.0, 0.0, 0.0], dtype=np.float32),
        action=np.array([0.1, 0.1, 1.0, 0.0], dtype=np.float32),
        prev_action=np.array([0.1, 0.1, -1.0, 0.0], dtype=np.float32),
        tipped_over=np.array([False, False, False, True]),
        cfg=cfg,
    )
    assert total[0] > total[1]
    assert total[0] > total[2]
    assert terms["tip_over"][3] == cfg.tip_over_penalty
    assert total[3] < -40.0

    # Drifting away from starting position reduces total reward
    total_origin, terms_origin = compute_rewards(
        true_pitch_rad=np.array([0.0, 0.0], dtype=np.float32),
        wheel_speed_rad_s=np.array([0.0, 0.0], dtype=np.float32),
        action=np.array([0.0, 0.0], dtype=np.float32),
        prev_action=np.array([0.0, 0.0], dtype=np.float32),
        tipped_over=np.array([False, False]),
        cfg=cfg,
        pos_error_m=np.array([0.0, 0.5], dtype=np.float32),
    )
    assert total_origin[0] > total_origin[1]
    assert terms_origin["position"][0] > terms_origin["position"][1] >= 0.0

    # Bounded bonus never turns upright reward negative even at large displacement
    total_far, _ = compute_rewards(
        true_pitch_rad=np.array([0.0], dtype=np.float32),
        wheel_speed_rad_s=np.array([0.0], dtype=np.float32),
        action=np.array([0.0], dtype=np.float32),
        prev_action=np.array([0.0], dtype=np.float32),
        tipped_over=np.array([False]),
        cfg=cfg,
        pos_error_m=np.array([5.0], dtype=np.float32),
    )
    assert total_far[0] > 0.0

    term, timeout = compute_terminations(
        true_pitch_rad=np.array([0.1, TIP_OVER_ANGLE_RAD + 0.01, -TIP_OVER_ANGLE_RAD - 0.01, 0.0]),
        episode_length_buf=np.array([10, 10, 10, 2000]),
        max_episode_length=2000,
    )
    assert list(term) == [False, True, True, False]
    assert list(timeout) == [False, False, False, True]


def test_asymmetric_ppo_runner_cfg_and_env_spec() -> None:
    runner_cfg = SelfBalancingBotPPORunnerCfg()
    d = runner_cfg.to_rsl_rl_dict()

    assert d["obs_groups"] == {"actor": ["policy"], "critic": ["critic"]}
    assert d["actor"]["hidden_dims"] == [64, 32]
    assert d["critic"]["hidden_dims"] == [128, 128]
    assert d["actor"]["activation"] == "elu"
    assert d["critic"]["activation"] == "elu"
    assert d["actor"]["obs_normalization"] is True
    assert d["critic"]["obs_normalization"] is True
    assert d["algorithm"]["class_name"] == "PPO"

    spec = BalanceEnvSpec()
    assert spec.action_space == 1
    assert spec.obs_history_len == 5
    assert spec.actor_obs_dim == 5
    assert spec.critic_obs_dim == 9
    assert np.isclose(spec.sim_dt * spec.decimation, 0.01)
    assert PWM_CAP == 140.0
