"""Episode termination conditions (45-degree tip-over cutoff and horizon timeout)."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np

from isaac_lab.self_balancing_bot.robot_cfg import TIP_OVER_ANGLE_RAD


def _is_torch_tensor(value: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(value, torch_mod.Tensor)


def compute_terminations(
    true_pitch_rad: Any,
    episode_length_buf: Any,
    max_episode_length: int,
    tip_over_angle_rad: float = TIP_OVER_ANGLE_RAD,
) -> tuple[Any, Any]:
    """Return ``(terminated, time_out)`` boolean masks for tip-over and max episode steps."""
    if _is_torch_tensor(true_pitch_rad):
        import torch

        terminated = torch.abs(true_pitch_rad.reshape(-1)) > tip_over_angle_rad
        time_out = episode_length_buf.reshape(-1) >= int(max_episode_length)
        return terminated, time_out

    pitch = np.asarray(true_pitch_rad, dtype=np.float32).reshape(-1)
    ep_len = np.asarray(episode_length_buf, dtype=np.int64).reshape(-1)
    terminated = np.abs(pitch) > tip_over_angle_rad
    time_out = ep_len >= int(max_episode_length)
    return terminated, time_out
