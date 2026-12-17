"""ESP32 motor driver mirror enforcing 140/255 PWM cap, 20 units/10 ms slew rate, zero-effort deadzone, and tip-over cutoff."""

from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import Any

import numpy as np

from isaac_lab.self_balancing_bot.robot_cfg import (
    EFFORT_ZERO_ZONE,
    NOMINAL_FULL_SCALE_TORQUE_NM,
    PWM_CAP,
    PWM_MAX,
    PWM_SLEW_PER_STEP,
    WHEEL_DRIVE_SIGNS,
)


@dataclass
class MotorCommand:
    """Output of one 100 Hz control step from the ESP32 motor driver model."""

    pwm: Any
    duty: Any
    wheel_torques: Any


def _is_torch_tensor(value: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(value, torch_mod.Tensor)


class Esp32MotorDriverModel:
    """Mirrors the ESP32 L298N PWM cap, slew-rate limiter, deadzone, and tip-over cutoff.

    Accepts a continuous shared drive action ``u`` in ``[-1.0, 1.0]``, scales it by
    ``pwm_cap`` (140), limits the per-step change to ``slew_per_step`` (20 PWM / 10 ms),
    zeroes outputs with ``|pwm| < zero_effort_zone`` (1.0 PWM), kills commands when
    ``tip_over`` is True, normalizes to duty ``pwm / pwm_max`` (``[-140/255, +140/255]``),
    and computes left/right wheel torques using ``wheel_drive_signs`` and ``max_motor_torque_nm``.
    """

    def __init__(
        self,
        num_envs: int,
        max_motor_torque_nm: float = NOMINAL_FULL_SCALE_TORQUE_NM,
        pwm_cap: float = PWM_CAP,
        pwm_max: float = PWM_MAX,
        slew_per_step: float = PWM_SLEW_PER_STEP,
        zero_effort_zone: float = EFFORT_ZERO_ZONE,
        wheel_drive_signs: tuple[float, float] = WHEEL_DRIVE_SIGNS,
        device: str | None = None,
    ) -> None:
        if num_envs <= 0:
            raise ValueError(f"num_envs must be positive, got {num_envs}")
        if pwm_cap <= 0.0 or pwm_cap > pwm_max:
            raise ValueError(f"pwm_cap ({pwm_cap}) must be in (0, pwm_max={pwm_max}]")
        if slew_per_step <= 0.0:
            raise ValueError(f"slew_per_step must be positive, got {slew_per_step}")
        if zero_effort_zone < 0.0:
            raise ValueError(f"zero_effort_zone must be non-negative, got {zero_effort_zone}")

        self.num_envs = int(num_envs)
        self.max_motor_torque_nm = float(max_motor_torque_nm)
        self.pwm_cap = float(pwm_cap)
        self.pwm_max = float(pwm_max)
        self.slew_per_step = float(slew_per_step)
        self.zero_effort_zone = float(zero_effort_zone)
        self.wheel_drive_signs = (float(wheel_drive_signs[0]), float(wheel_drive_signs[1]))
        self.device = device
        self._prev_pwm: Any = None
        self._signs_cache: dict[tuple[str, str], Any] = {}

    def _init_state(self, use_torch: bool, like: Any = None) -> None:
        if use_torch:
            import torch

            dev = like.device if like is not None else (self.device or "cpu")
            dtype = like.dtype if like is not None else torch.float32
            self._prev_pwm = torch.zeros(self.num_envs, dtype=dtype, device=dev)
        else:
            self._prev_pwm = np.zeros(self.num_envs, dtype=np.float32)

    @property
    def prev_pwm(self) -> Any:
        if self._prev_pwm is None:
            self._init_state(use_torch=self.device is not None)
        return self._prev_pwm

    def reset(self, env_ids: Any = None) -> None:
        """Zero slew-rate state for all or selected environments."""
        if self._prev_pwm is None:
            self._init_state(use_torch=self.device is not None)
            return

        if env_ids is None:
            if _is_torch_tensor(self._prev_pwm):
                self._prev_pwm.zero_()
            else:
                self._prev_pwm.fill(0.0)
        else:
            self._prev_pwm[env_ids] = 0.0

    def _get_signs(self, use_torch: bool, like: Any) -> Any:
        if use_torch:
            import torch

            key = ("torch", str(like.device))
            if key not in self._signs_cache:
                self._signs_cache[key] = torch.tensor(
                    self.wheel_drive_signs, dtype=like.dtype, device=like.device
                )
            return self._signs_cache[key]

        key = ("numpy", "cpu")
        if key not in self._signs_cache:
            self._signs_cache[key] = np.array(self.wheel_drive_signs, dtype=np.float32)
        return self._signs_cache[key]

    def step(self, action: Any, tip_over: Any = None) -> MotorCommand:
        """Advance one 100 Hz control step and return slew-limited PWM, duty, and wheel torques."""
        use_torch = _is_torch_tensor(action)
        if self._prev_pwm is None:
            self._init_state(use_torch=use_torch, like=action if use_torch else None)

        if use_torch:
            import torch

            u = action.reshape(self.num_envs) if action.ndim > 1 else action
            u = torch.clamp(u, -1.0, 1.0)
            target_pwm = u * self.pwm_cap
            delta = torch.clamp(
                target_pwm - self._prev_pwm,
                -self.slew_per_step,
                self.slew_per_step,
            )
            pwm = torch.clamp(self._prev_pwm + delta, -self.pwm_cap, self.pwm_cap)
            if self.zero_effort_zone > 0.0:
                pwm = torch.where(torch.abs(pwm) < self.zero_effort_zone, torch.zeros_like(pwm), pwm)
            if tip_over is not None:
                tipped = tip_over.reshape(self.num_envs).bool()
                pwm = torch.where(tipped, torch.zeros_like(pwm), pwm)
            self._prev_pwm = pwm.detach()
            duty = pwm / self.pwm_max
            signs = self._get_signs(True, pwm)
            wheel_torques = duty.unsqueeze(-1) * self.max_motor_torque_nm * signs.unsqueeze(0)
            return MotorCommand(pwm=pwm, duty=duty, wheel_torques=wheel_torques)

        u_np = np.asarray(action, dtype=np.float32).reshape(self.num_envs)
        u_np = np.clip(u_np, -1.0, 1.0)
        target_pwm = u_np * self.pwm_cap
        delta = np.clip(
            target_pwm - self._prev_pwm,
            -self.slew_per_step,
            self.slew_per_step,
        )
        pwm = np.clip(self._prev_pwm + delta, -self.pwm_cap, self.pwm_cap)
        if self.zero_effort_zone > 0.0:
            pwm = np.where(np.abs(pwm) < self.zero_effort_zone, 0.0, pwm).astype(np.float32)
        if tip_over is not None:
            tipped = np.asarray(tip_over, dtype=bool).reshape(self.num_envs)
            pwm = np.where(tipped, 0.0, pwm).astype(np.float32)
        self._prev_pwm = pwm
        duty = pwm / self.pwm_max
        signs = self._get_signs(False, pwm)
        wheel_torques = duty[:, None] * self.max_motor_torque_nm * signs[None, :]
        return MotorCommand(pwm=pwm, duty=duty, wheel_torques=wheel_torques)
