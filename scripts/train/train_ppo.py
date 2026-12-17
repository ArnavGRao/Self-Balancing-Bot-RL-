#!/usr/bin/env python3
"""Train the Asymmetric Actor-Critic PPO v1 policy on Isaac Lab + RSL-RL."""

from __future__ import annotations

import argparse
import os
import re
import shutil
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
)
from isaac_lab.self_balancing_bot.envs.balance_env_cfg import (  # noqa: E402
    BalanceEnvSpec,
    build_direct_rl_env_cfg,
)
from isaac_lab.self_balancing_bot.mdp.domain_randomization import (  # noqa: E402
    CurriculumSchedule,
)
from isaac_lab.self_balancing_bot.robot_cfg import DEFAULT_NUM_ENVS  # noqa: E402


def resolve_default_num_envs() -> int:
    """Read RECOMMENDED_NUM_ENVS from colab/.runtime_profile.env if present, else L4 default."""
    profile_path = PROJECT_ROOT / "colab" / ".runtime_profile.env"
    if profile_path.is_file():
        match = re.search(
            r"^RECOMMENDED_NUM_ENVS=(\d+)$",
            profile_path.read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
        if match:
            return int(match.group(1))
    return DEFAULT_NUM_ENVS


def build_rsl_rl_vec_env(base_env):
    """Wrap ``DirectRLEnv`` into the ``TensorDict`` interface expected by ``rsl-rl-lib>=5.0``."""
    import torch
    from tensordict import TensorDict

    class RslRlBalanceVecEnv:
        def __init__(self, env) -> None:
            self.env = env
            self.unwrapped = env
            self.num_envs = env.num_envs
            self.num_actions = env.spec.action_space
            self.max_episode_length = env.max_episode_length
            self.device = env.device
            self.cfg = env.cfg
            self.episode_length_buf = env.episode_length_buf
            self._last_obs, _ = self.env.reset()

        def _to_tensordict(self, obs_dict: dict[str, torch.Tensor]) -> TensorDict:
            return TensorDict(obs_dict, batch_size=[self.num_envs], device=self.device)

        def get_observations(self) -> TensorDict:
            return self._to_tensordict(self._last_obs)

        def reset(self):
            obs_dict, extras = self.env.reset()
            self._last_obs = obs_dict
            return self._to_tensordict(obs_dict), extras

        def step(self, actions: torch.Tensor):
            obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
            dones = (terminated | truncated).to(dtype=torch.long)
            extras = dict(extras)
            extras["time_outs"] = truncated
            self._last_obs = obs_dict
            self.episode_length_buf = self.env.episode_length_buf
            return self._to_tensordict(obs_dict), rew, dones, extras

        def close(self) -> None:
            self.env.close()

    return RslRlBalanceVecEnv(base_env)


def parse_args() -> argparse.Namespace:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_envs", type=int, default=resolve_default_num_envs())
    parser.add_argument("--max_iterations", type=int, default=500)
    parser.add_argument("--curriculum_chunks", type=int, default=10)
    parser.add_argument("--obs_history_len", type=int, default=5)
    parser.add_argument("--run_name", type=str, default="v1_ppo_asymmetric")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint path to resume")
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    _simulation_app = app_launcher.app

    from rsl_rl.runners import OnPolicyRunner

    spec = BalanceEnvSpec(
        num_envs=args.num_envs,
        obs_history_len=args.obs_history_len,
        curriculum_scale=CurriculumSchedule().start_scale,
    )
    env_cfg = build_direct_rl_env_cfg(spec=spec)
    env_cfg.seed = args.seed

    env_cls = create_balance_env_class()
    base_env = env_cls(cfg=env_cfg)
    vec_env = build_rsl_rl_vec_env(base_env)

    runner_cfg = SelfBalancingBotPPORunnerCfg(
        run_name=args.run_name,
        max_iterations=args.max_iterations,
    )
    log_dir = PROJECT_ROOT / "logs" / args.run_name
    ckpt_dir = PROJECT_ROOT / "checkpoints" / args.run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    runner = OnPolicyRunner(
        vec_env,
        runner_cfg.to_rsl_rl_dict(),
        log_dir=str(log_dir),
        device=str(base_env.device),
    )
    if args.resume:
        runner.load(args.resume)

    schedule = CurriculumSchedule()
    num_chunks = max(1, int(args.curriculum_chunks))
    base_chunk = args.max_iterations // num_chunks
    remainder = args.max_iterations % num_chunks
    completed_iters = 0

    for idx in range(num_chunks):
        iters = base_chunk + (1 if idx < remainder else 0)
        if iters <= 0:
            continue
        progress = completed_iters / max(1, args.max_iterations)
        dr_scale = schedule.scale(progress)
        base_env.set_curriculum_scale(dr_scale)
        print(
            f"[Curriculum chunk {idx + 1}/{num_chunks}] "
            f"iters={iters}, dr_scale={dr_scale:.3f}, num_envs={args.num_envs}"
        )
        runner.learn(num_learning_iterations=iters, init_at_random_ep_len=(idx == 0))
        completed_iters += iters

    final_log_ckpt = log_dir / f"model_{runner.current_learning_iteration}.pt"
    runner.save(str(final_log_ckpt))
    final_ckpt = ckpt_dir / "model_final.pt"
    shutil.copy2(final_log_ckpt, final_ckpt)
    print(f"Saved final checkpoint: {final_ckpt}")

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
