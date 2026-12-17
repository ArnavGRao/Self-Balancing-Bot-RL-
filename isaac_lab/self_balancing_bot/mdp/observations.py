"""Actor and privileged Critic observations, 98/2 complementary filter, and history buffer."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

from isaac_lab.self_balancing_bot.robot_cfg import COMP_FILTER_ALPHA, CONTROL_DT

ACTOR_OBS_DIM: int = 5
CRITIC_OBS_DIM: int = 9


def _is_torch_tensor(value: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(value, torch_mod.Tensor)


def _stack_last_dim(items: list[Any], use_torch: bool) -> Any:
    if use_torch:
        import torch

        return torch.stack([x.reshape(-1) for x in items], dim=-1)
    return np.stack([np.asarray(x, dtype=np.float32).reshape(-1) for x in items], axis=-1)


def _unwrap_proxy(value: Any) -> Any:
    return value.torch if hasattr(value, "torch") else value


def _extract_pitch_from_components(x: Any, y: Any, z: Any, w: Any, use_torch: bool) -> Any:
    up_y = 2.0 * (y * z + w * x)
    up_z = 1.0 - 2.0 * (x * x + y * y)
    if use_torch:
        import torch

        return torch.atan2(up_y, up_z)
    return np.arctan2(up_y, up_z).astype(np.float32)


def extract_pitch_from_quat_xyzw(quat_xyzw: Any) -> Any:
    """Extract sagittal tilt angle (rad) from an ``(x, y, z, w)`` quaternion (Isaac Lab 3.x)."""
    q = _unwrap_proxy(quat_xyzw)
    if _is_torch_tensor(q):
        return _extract_pitch_from_components(q[..., 0], q[..., 1], q[..., 2], q[..., 3], True)
    q_np = np.asarray(q, dtype=np.float32)
    return _extract_pitch_from_components(
        q_np[..., 0], q_np[..., 1], q_np[..., 2], q_np[..., 3], False
    )


def extract_pitch_from_quat_wxyz(quat_wxyz: Any) -> Any:
    """Extract sagittal tilt angle (rad) from a ``(w, x, y, z)`` quaternion."""
    q = _unwrap_proxy(quat_wxyz)
    if _is_torch_tensor(q):
        return _extract_pitch_from_components(q[..., 1], q[..., 2], q[..., 3], q[..., 0], True)
    q_np = np.asarray(q, dtype=np.float32)
    return _extract_pitch_from_components(
        q_np[..., 1], q_np[..., 2], q_np[..., 3], q_np[..., 0], False
    )


class ComplementaryFilter98_2:
    """98/2 complementary filter mirroring the ESP32 MPU6050 pitch estimator."""

    def __init__(
        self,
        num_envs: int,
        dt: float = CONTROL_DT,
        alpha: float = COMP_FILTER_ALPHA,
        device: str | None = None,
    ) -> None:
        if num_envs <= 0:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.num_envs = int(num_envs)
        self.dt = float(dt)
        self.alpha = float(alpha)
        self.device = device
        self._pitch: Any = None

    def _init_state(self, use_torch: bool, like: Any = None) -> None:
        if use_torch:
            import torch

            dev = like.device if like is not None else (self.device or "cpu")
            dtype = like.dtype if like is not None else torch.float32
            self._pitch = torch.zeros(self.num_envs, dtype=dtype, device=dev)
        else:
            self._pitch = np.zeros(self.num_envs, dtype=np.float32)

    @property
    def pitch(self) -> Any:
        if self._pitch is None:
            self._init_state(use_torch=self.device is not None)
        return self._pitch

    def reset(self, env_ids: Any = None, init_pitch: Any = None) -> None:
        use_torch = (init_pitch is not None and _is_torch_tensor(init_pitch)) or (
            self._pitch is not None and _is_torch_tensor(self._pitch)
        )
        if self._pitch is None:
            self._init_state(use_torch=use_torch or self.device is not None, like=init_pitch)

        if env_ids is None:
            if init_pitch is None:
                if _is_torch_tensor(self._pitch):
                    self._pitch.zero_()
                else:
                    self._pitch.fill(0.0)
            else:
                self._pitch[:] = init_pitch
            return

        if init_pitch is None:
            self._pitch[env_ids] = 0.0
        else:
            self._pitch[env_ids] = init_pitch

    def update(self, gyro_pitch_rad_s: Any, accel_pitch_rad: Any) -> Any:
        """Advance one 10 ms filter step: ``alpha * (pitch + gyro * dt) + (1 - alpha) * accel``."""
        use_torch = _is_torch_tensor(gyro_pitch_rad_s) or _is_torch_tensor(accel_pitch_rad)
        if self._pitch is None:
            like = gyro_pitch_rad_s if _is_torch_tensor(gyro_pitch_rad_s) else accel_pitch_rad
            self._init_state(use_torch=use_torch, like=like if use_torch else None)

        if use_torch:
            g = gyro_pitch_rad_s.reshape(self.num_envs)
            a = accel_pitch_rad.reshape(self.num_envs)
        else:
            g = np.asarray(gyro_pitch_rad_s, dtype=np.float32).reshape(self.num_envs)
            a = np.asarray(accel_pitch_rad, dtype=np.float32).reshape(self.num_envs)

        self._pitch = self.alpha * (self._pitch + g * self.dt) + (1.0 - self.alpha) * a
        return self._pitch


class ObservationHistoryBuffer:
    """FIFO stack of the last ``history_len`` actor observations (1 to 5 steps)."""

    def __init__(
        self,
        num_envs: int,
        obs_dim: int = ACTOR_OBS_DIM,
        history_len: int = 1,
        device: str | None = None,
    ) -> None:
        if num_envs <= 0 or obs_dim <= 0 or history_len <= 0:
            raise ValueError("num_envs, obs_dim, and history_len must be positive")
        self.num_envs = int(num_envs)
        self.obs_dim = int(obs_dim)
        self.history_len = int(history_len)
        self.device = device
        self._buffer: Any = None

    def _init_state(self, use_torch: bool, like: Any = None) -> None:
        shape = (self.num_envs, self.history_len, self.obs_dim)
        if use_torch:
            import torch

            dev = like.device if like is not None else (self.device or "cpu")
            dtype = like.dtype if like is not None else torch.float32
            self._buffer = torch.zeros(shape, dtype=dtype, device=dev)
        else:
            self._buffer = np.zeros(shape, dtype=np.float32)

    def reset(self, env_ids: Any = None) -> None:
        if self._buffer is None:
            self._init_state(use_torch=self.device is not None)
            return
        if env_ids is None:
            if _is_torch_tensor(self._buffer):
                self._buffer.zero_()
            else:
                self._buffer.fill(0.0)
        else:
            self._buffer[env_ids] = 0.0

    def update(self, obs: Any) -> Any:
        """Append ``obs`` of shape ``(num_envs, obs_dim)`` and return ``(num_envs, history_len * obs_dim)``."""
        use_torch = _is_torch_tensor(obs)
        if self._buffer is None:
            self._init_state(use_torch=use_torch, like=obs if use_torch else None)

        if self.history_len == 1:
            if use_torch:
                self._buffer[:, 0, :] = obs
                return obs.reshape(self.num_envs, self.obs_dim)
            obs_np = np.asarray(obs, dtype=np.float32).reshape(self.num_envs, self.obs_dim)
            self._buffer[:, 0, :] = obs_np
            return obs_np

        if use_torch:
            import torch

            self._buffer = torch.roll(self._buffer, shifts=-1, dims=1)
            self._buffer[:, -1, :] = obs
            return self._buffer.reshape(self.num_envs, self.history_len * self.obs_dim)

        obs_np = np.asarray(obs, dtype=np.float32).reshape(self.num_envs, self.obs_dim)
        self._buffer[:, :-1, :] = self._buffer[:, 1:, :]
        self._buffer[:, -1, :] = obs_np
        return self._buffer.reshape(self.num_envs, self.history_len * self.obs_dim)


def compute_actor_obs(
    pitch_rad: Any,
    pitch_vel_rad_s: Any,
    wheel_speed_rad_s: Any,
    prev_action: Any,
    est_pos_m: Any = None,
) -> Any:
    """Assemble the 5D ESP32-matchable Actor observation ``[pitch, pitch_vel, wheel_speed, prev_action, est_pos_m]``."""
    use_torch = _is_torch_tensor(pitch_rad)
    if est_pos_m is None:
        if use_torch:
            import torch

            est_pos = torch.zeros_like(pitch_rad)
        else:
            est_pos = np.zeros_like(np.asarray(pitch_rad, dtype=np.float32), dtype=np.float32)
    else:
        est_pos = est_pos_m
    return _stack_last_dim(
        [pitch_rad, pitch_vel_rad_s, wheel_speed_rad_s, prev_action, est_pos],
        use_torch,
    )


def compute_critic_obs(
    true_pitch_rad: Any,
    true_pitch_vel_rad_s: Any,
    left_wheel_vel_rad_s: Any,
    right_wheel_vel_rad_s: Any,
    yaw_vel_rad_s: Any,
    floor_static_friction: Any,
    floor_dynamic_friction: Any,
    left_motor_scale: Any,
    right_motor_scale: Any,
) -> Any:
    """Assemble the 9D privileged Critic observation (simulation only)."""
    use_torch = _is_torch_tensor(true_pitch_rad)
    return _stack_last_dim(
        [
            true_pitch_rad,
            true_pitch_vel_rad_s,
            left_wheel_vel_rad_s,
            right_wheel_vel_rad_s,
            yaw_vel_rad_s,
            floor_static_friction,
            floor_dynamic_friction,
            left_motor_scale,
            right_motor_scale,
        ],
        use_torch,
    )
