#!/usr/bin/env python3
"""Stress-test a trained PPO checkpoint under harsher domain randomization."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaac_lab.self_balancing_bot.agents.rsl_rl_ppo_cfg import (  # noqa: E402
    SelfBalancingBotPPORunnerCfg,
)
from isaac_lab.self_balancing_bot.envs.balance_env import (  # noqa: E402
    create_balance_env_class,
    extract_pitch_from_quat_xyzw,
)
from isaac_lab.self_balancing_bot.envs.balance_env_cfg import (  # noqa: E402
    BalanceEnvSpec,
    build_direct_rl_env_cfg,
)
from scripts.train.train_ppo import build_rsl_rl_vec_env  # noqa: E402


def parse_args() -> argparse.Namespace:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained .pt checkpoint")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=2000, help="Control steps (2000 = 20 s at 100 Hz)")
    parser.add_argument("--dr_scale", type=float, default=1.25, help="Harsher DR multiplier (>1.0)")
    parser.add_argument("--obs_history_len", type=int, default=1)
    parser.add_argument("--seed", type=int, default=123)
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    _simulation_app = app_launcher.app

    import math
    import torch
    from rsl_rl.runners import OnPolicyRunner

    spec = BalanceEnvSpec(
        num_envs=args.num_envs,
        obs_history_len=args.obs_history_len,
        curriculum_scale=args.dr_scale,
    )
    env_cfg = build_direct_rl_env_cfg(spec=spec)
    env_cfg.seed = args.seed

    env_cls = create_balance_env_class()
    base_env = env_cls(cfg=env_cfg)
    vec_env = build_rsl_rl_vec_env(base_env)

    runner_cfg = SelfBalancingBotPPORunnerCfg()
    eval_log_dir = PROJECT_ROOT / "logs" / "_eval_tmp"
    eval_log_dir.mkdir(parents=True, exist_ok=True)
    runner = OnPolicyRunner(
        vec_env,
        runner_cfg.to_rsl_rl_dict(),
        log_dir=str(eval_log_dir),
        device=str(base_env.device),
    )
    runner.load(str(args.checkpoint))
    policy = runner.get_inference_policy(device=str(base_env.device))

    obs = vec_env.get_observations()
    prev_action = torch.zeros(args.num_envs, dtype=torch.float32, device=base_env.device)

    ever_tipped = torch.zeros(args.num_envs, dtype=torch.bool, device=base_env.device)
    abs_pitch_samples = []
    abs_speed_samples = []
    action_delta_samples = []

    with torch.no_grad():
        for _ in range(args.steps):
            actions = policy(obs)
            act_flat = torch.clamp(actions.reshape(args.num_envs), -1.0, 1.0)
            action_delta_samples.append(torch.abs(act_flat - prev_action).mean().item())
            prev_action = act_flat

            obs, _rew, dones, extras = vec_env.step(actions)
            time_outs = extras["time_outs"].bool()
            tipped = dones.bool() & (~time_outs)
            ever_tipped |= tipped
            prev_action[dones.bool()] = 0.0

            root_quat = base_env.robot.data.root_quat_w
            if hasattr(root_quat, "torch"):
                root_quat = root_quat.torch
            pitch_rad = extract_pitch_from_quat_xyzw(root_quat)
            _, _, avg_speed = base_env._compute_wheel_speeds()
            abs_pitch_samples.append(torch.abs(pitch_rad) * (180.0 / math.pi))
            abs_speed_samples.append(torch.abs(avg_speed))

    pitch_all = torch.stack(abs_pitch_samples)
    speed_all = torch.stack(abs_speed_samples)
    survival_rate = 100.0 * (1.0 - ever_tipped.float().mean().item())
    mean_pitch_deg = pitch_all.mean().item()
    p95_pitch_deg = torch.quantile(pitch_all.reshape(-1), 0.95).item()
    mean_speed = speed_all.mean().item()
    max_speed = speed_all.max().item()
    mean_action_delta = sum(action_delta_samples) / max(1, len(action_delta_samples))

    print("=== Stress-Test Evaluation Summary ===")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Envs: {args.num_envs} | Steps: {args.steps} ({args.steps * 0.01:.1f} s) | DR scale: {args.dr_scale}")
    print(f"Survival rate (no tip-over): {survival_rate:.2f}%")
    print(f"Pitch |deg| mean / P95: {mean_pitch_deg:.2f} / {p95_pitch_deg:.2f} deg")
    print(f"Wheel speed |rad/s| mean / max: {mean_speed:.2f} / {max_speed:.2f} rad/s")
    print(f"Mean action delta |a_t - a_(t-1)|: {mean_action_delta:.4f}")
    verdict = "PASS" if survival_rate >= 85.0 and mean_pitch_deg <= 6.0 else "WARN"
    print(f"Verdict: {verdict}")

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
