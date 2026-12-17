"""Isaac Lab 100 Hz DirectRLEnv for the unloaded self-balancing robot with domain randomization."""

from __future__ import annotations

import logging
from typing import Any

from isaac_lab.self_balancing_bot.envs.balance_env_cfg import BalanceEnvSpec
from isaac_lab.self_balancing_bot.mdp.actuators import Esp32MotorDriverModel
from isaac_lab.self_balancing_bot.mdp.domain_randomization import (
    ActionDelayBuffer,
    DomainRandomizer,
)
from isaac_lab.self_balancing_bot.mdp.observations import (
    ComplementaryFilter98_2,
    ObservationHistoryBuffer,
    compute_actor_obs,
    compute_critic_obs,
    extract_pitch_from_quat_wxyz,
    extract_pitch_from_quat_xyzw,
)
from isaac_lab.self_balancing_bot.mdp.rewards import compute_rewards
from isaac_lab.self_balancing_bot.mdp.terminations import compute_terminations
from isaac_lab.self_balancing_bot.robot_cfg import (
    CONTROL_DT,
    LEFT_WHEEL_JOINT,
    RIGHT_WHEEL_JOINT,
    WHEEL_DRIVE_SIGNS,
    WHEEL_RADIUS_M,
)

__all__ = [
    "create_balance_env_class",
    "extract_pitch_from_quat_wxyz",
    "extract_pitch_from_quat_xyzw",
]

_LOGGER = logging.getLogger(__name__)


def _as_torch(value: Any):
    return value.torch if hasattr(value, "torch") else value


def create_balance_env_class():
    """Create the ``DirectRLEnv`` subclass lazily so non-Isaac tests can import this module."""
    import torch
    from isaaclab.assets import Articulation
    from isaaclab.envs import DirectRLEnv

    def _quat_mul_xyzw(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
        x1, y1, z1, w1 = q1.unbind(-1)
        x2, y2, z2, w2 = q2.unbind(-1)
        return torch.stack(
            [
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            ],
            dim=-1,
        )

    class SelfBalancingBotEnv(DirectRLEnv):
        """Unloaded two-wheeled self-balancing robot environment running at 100 Hz."""

        def __init__(self, cfg, render_mode: str | None = None, **kwargs):
            self.spec: BalanceEnvSpec = getattr(cfg, "spec", BalanceEnvSpec())
            super().__init__(cfg, render_mode=render_mode, **kwargs)

            self._left_idx, _ = self.robot.find_joints(LEFT_WHEEL_JOINT)
            self._right_idx, _ = self.robot.find_joints(RIGHT_WHEEL_JOINT)
            self._wheel_joint_ids = [self._left_idx[0], self._right_idx[0]]

            self.motor_driver = Esp32MotorDriverModel(
                num_envs=self.num_envs,
                max_motor_torque_nm=self.spec.max_motor_torque_nm,
                device=str(self.device),
            )
            self.comp_filter = ComplementaryFilter98_2(
                num_envs=self.num_envs,
                dt=CONTROL_DT,
                device=str(self.device),
            )
            self.obs_history = ObservationHistoryBuffer(
                num_envs=self.num_envs,
                obs_dim=self.spec.actor_obs_dim,
                history_len=self.spec.obs_history_len,
                device=str(self.device),
            )
            self.dr = DomainRandomizer(
                num_envs=self.num_envs,
                cfg=self.spec.dr_cfg,
                device=str(self.device),
            )
            self.action_delay = ActionDelayBuffer(
                num_envs=self.num_envs,
                max_delay_steps=3,
                device=str(self.device),
            )
            self.curriculum_scale: float = float(self.spec.curriculum_scale)

            self.actions = torch.zeros(self.num_envs, 1, dtype=torch.float32, device=self.device)
            self.prev_actions = torch.zeros(
                self.num_envs, 1, dtype=torch.float32, device=self.device
            )
            self.est_pos_m = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self._latest_torques = torch.zeros(
                self.num_envs, 2, dtype=torch.float32, device=self.device
            )
            self._default_body_mass: torch.Tensor | None = None
            self._default_body_inertia: torch.Tensor | None = None
            self._default_body_com: torch.Tensor | None = None
            self._dr_warned_apis: set[str] = set()
            self.extras.setdefault("log", {})

        def set_curriculum_scale(self, scale: float) -> None:
            self.curriculum_scale = float(max(0.0, scale))

        def _setup_scene(self) -> None:
            self.robot = Articulation(self.cfg.robot)
            self.cfg.terrain.num_envs = self.scene.cfg.num_envs
            self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
            self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)
            self.scene.clone_environments(copy_from_source=False)
            self.scene.articulations["robot"] = self.robot

        def _pre_physics_step(self, actions: torch.Tensor) -> None:
            self.prev_actions.copy_(self.actions)
            self.actions = torch.clamp(actions.reshape(self.num_envs, 1), -1.0, 1.0)
            delayed_action = self.action_delay.step(
                self.actions.squeeze(-1), self.dr.action_delay_steps
            )

            true_pitch = extract_pitch_from_quat_xyzw(_as_torch(self.robot.data.root_quat_w))
            tipped = torch.abs(true_pitch) > self.spec.tip_over_angle_rad
            cmd = self.motor_driver.step(delayed_action, tip_over=tipped)

            effective_pwm = self.dr.apply_deadband_residual(cmd.pwm)
            effective_pwm = torch.where(tipped, torch.zeros_like(effective_pwm), effective_pwm)
            duty = effective_pwm / self.motor_driver.pwm_max
            signs = self.motor_driver._get_signs(True, duty)
            self._latest_torques = (
                duty.unsqueeze(-1)
                * self.motor_driver.max_motor_torque_nm
                * signs.unsqueeze(0)
                * self.dr.effective_motor_scales
            )

            push_mask, dv_xy = self.dr.sample_push_velocity(
                self.episode_length_buf, self.curriculum_scale
            )
            if torch.any(push_mask):
                push_ids = torch.nonzero(push_mask, as_tuple=False).squeeze(-1)
                root_vel = _as_torch(self.robot.data.root_vel_w)[push_ids].clone()
                root_vel[:, :2] += dv_xy[push_ids]
                self.robot.write_root_velocity_to_sim(root_vel, push_ids)

        def _apply_action(self) -> None:
            self.robot.set_joint_effort_target(
                self._latest_torques, joint_ids=self._wheel_joint_ids
            )

        def _compute_wheel_speeds(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            joint_vel = _as_torch(self.robot.data.joint_vel)[:, self._wheel_joint_ids]
            left_vel = joint_vel[:, 0] * WHEEL_DRIVE_SIGNS[0]
            right_vel = joint_vel[:, 1] * WHEEL_DRIVE_SIGNS[1]
            avg_vel = 0.5 * (left_vel + right_vel)
            return left_vel, right_vel, avg_vel

        def _get_observations(self) -> dict[str, torch.Tensor]:
            true_pitch = extract_pitch_from_quat_xyzw(_as_torch(self.robot.data.root_quat_w))
            ang_vel_b = _as_torch(self.robot.data.root_ang_vel_b)
            true_pitch_vel = ang_vel_b[:, 0]
            yaw_vel = ang_vel_b[:, 2]

            noisy_pitch, noisy_pitch_vel = self.dr.apply_sensor_noise(
                true_pitch, true_pitch_vel, self.curriculum_scale
            )
            filtered_pitch = self.comp_filter.update(noisy_pitch_vel, noisy_pitch)
            left_vel, right_vel, avg_wheel_vel = self._compute_wheel_speeds()
            self.est_pos_m += avg_wheel_vel * WHEEL_RADIUS_M * CONTROL_DT

            actor_step = compute_actor_obs(
                pitch_rad=filtered_pitch,
                pitch_vel_rad_s=noisy_pitch_vel,
                wheel_speed_rad_s=avg_wheel_vel,
                prev_action=self.actions.squeeze(-1),
                est_pos_m=self.est_pos_m,
            )
            actor_obs = self.obs_history.update(actor_step)

            critic_obs = compute_critic_obs(
                true_pitch_rad=true_pitch,
                true_pitch_vel_rad_s=true_pitch_vel,
                left_wheel_vel_rad_s=left_vel,
                right_wheel_vel_rad_s=right_vel,
                yaw_vel_rad_s=yaw_vel,
                floor_static_friction=self.dr.floor_static_friction,
                floor_dynamic_friction=self.dr.floor_dynamic_friction,
                left_motor_scale=self.dr.effective_motor_scales[:, 0],
                right_motor_scale=self.dr.effective_motor_scales[:, 1],
            )
            return {"policy": actor_obs, "critic": critic_obs}

        def _get_rewards(self) -> torch.Tensor:
            true_pitch = extract_pitch_from_quat_xyzw(_as_torch(self.robot.data.root_quat_w))
            _, _, avg_wheel_vel = self._compute_wheel_speeds()
            tipped = torch.abs(true_pitch) > self.spec.tip_over_angle_rad
            root_pos = _as_torch(self.robot.data.root_pos_w)
            env_origins = _as_torch(self.scene.env_origins)
            pos_error_m = torch.norm(root_pos[:, :2] - env_origins[:, :2], dim=-1)
            total, terms = compute_rewards(
                true_pitch_rad=true_pitch,
                wheel_speed_rad_s=avg_wheel_vel,
                action=self.actions.squeeze(-1),
                prev_action=self.prev_actions.squeeze(-1),
                tipped_over=tipped,
                cfg=self.spec.reward_weights,
                pos_error_m=pos_error_m,
            )
            for name, val in terms.items():
                self.extras["log"][f"reward/{name}"] = val.mean()
            self.extras["log"]["dr/curriculum_scale"] = torch.tensor(
                self.curriculum_scale, device=self.device
            )
            return total

        def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
            true_pitch = extract_pitch_from_quat_xyzw(_as_torch(self.robot.data.root_quat_w))
            return compute_terminations(
                true_pitch_rad=true_pitch,
                episode_length_buf=self.episode_length_buf,
                max_episode_length=self.max_episode_length,
                tip_over_angle_rad=self.spec.tip_over_angle_rad,
            )

        def _warn_once(self, key: str, exc: Exception) -> None:
            if key not in self._dr_warned_apis:
                self._dr_warned_apis.add(key)
                _LOGGER.warning("Skipping DR hook '%s': %s", key, exc)

        def _apply_physics_randomization(self, env_ids: torch.Tensor) -> None:
            env_ids_i32 = env_ids.to(device=self.device, dtype=torch.int32)
            body_ids = torch.tensor([0], dtype=torch.int32, device=self.device)

            if self._default_body_mass is None:
                self._default_body_mass = _as_torch(self.robot.data.body_mass).clone()
                self._default_body_inertia = _as_torch(self.robot.data.body_inertia).clone()
                self._default_body_com = _as_torch(self.robot.data.body_com_pose_b).clone()

            try:
                if hasattr(self.robot, "set_masses_index"):
                    masses = (
                        self._default_body_mass[env_ids_i32[:, None], body_ids]
                        * self.dr.mass_scale[env_ids_i32].unsqueeze(-1)
                    )
                    inertias = (
                        self._default_body_inertia[env_ids_i32[:, None], body_ids]
                        * self.dr.mass_scale[env_ids_i32].view(-1, 1, 1)
                    )
                    self.robot.set_masses_index(masses=masses, body_ids=body_ids, env_ids=env_ids_i32)
                    self.robot.set_inertias_index(
                        inertias=inertias, body_ids=body_ids, env_ids=env_ids_i32
                    )
            except Exception as exc:
                self._warn_once("mass_inertia", exc)

            try:
                if hasattr(self.robot, "set_coms_index"):
                    coms = self._default_body_com[env_ids_i32[:, None], body_ids].clone()
                    coms[:, 0, :3] += self.dr.com_shift_m[env_ids_i32]
                    self.robot.set_coms_index(coms=coms, body_ids=body_ids, env_ids=env_ids_i32)
            except Exception as exc:
                self._warn_once("com_shift", exc)

            try:
                joint_ids = torch.tensor(self._wheel_joint_ids, dtype=torch.int32, device=self.device)
                if hasattr(self.robot, "write_joint_friction_coefficient_to_sim_index"):
                    self.robot.write_joint_friction_coefficient_to_sim_index(
                        joint_friction_coeff=self.dr.joint_friction[env_ids_i32],
                        joint_ids=joint_ids,
                        env_ids=env_ids_i32,
                    )
                if hasattr(self.robot, "write_joint_damping_to_sim_index"):
                    self.robot.write_joint_damping_to_sim_index(
                        damping=self.dr.joint_damping[env_ids_i32],
                        joint_ids=joint_ids,
                        env_ids=env_ids_i32,
                    )
            except Exception as exc:
                self._warn_once("joint_friction", exc)

        def _reset_idx(self, env_ids: torch.Tensor | None) -> None:
            if env_ids is None:
                env_ids = self.robot._ALL_INDICES
            super()._reset_idx(env_ids)

            self.dr.sample_reset(env_ids, self.curriculum_scale)
            self._apply_physics_randomization(env_ids)

            default_root_state = _as_torch(self.robot.data.default_root_state)[env_ids].clone()
            default_root_state[:, :3] += _as_torch(self.scene.env_origins)[env_ids]
            half_p = 0.5 * self.dr.init_pitch_rad[env_ids]
            q_tilt = torch.zeros(len(env_ids), 4, dtype=torch.float32, device=self.device)
            q_tilt[:, 0] = torch.sin(half_p)
            q_tilt[:, 3] = torch.cos(half_p)
            default_root_state[:, 3:7] = _quat_mul_xyzw(default_root_state[:, 3:7], q_tilt)

            self.robot.write_root_pose_to_sim(default_root_state[:, :7], env_ids)
            self.robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)

            default_joint_pos = _as_torch(self.robot.data.default_joint_pos)[env_ids]
            default_joint_vel = _as_torch(self.robot.data.default_joint_vel)[env_ids]
            self.robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel, None, env_ids)

            self.actions[env_ids] = 0.0
            self.prev_actions[env_ids] = 0.0
            self.est_pos_m[env_ids] = 0.0
            self._latest_torques[env_ids] = 0.0
            self.motor_driver.reset(env_ids)
            self.action_delay.reset(env_ids)
            init_pitch = extract_pitch_from_quat_xyzw(default_root_state[:, 3:7])
            self.comp_filter.reset(env_ids, init_pitch=init_pitch)
            self.obs_history.reset(env_ids)

    return SelfBalancingBotEnv
