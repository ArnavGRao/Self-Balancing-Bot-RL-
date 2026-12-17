"""Asymmetric Actor-Critic PPO configuration for RSL-RL (tiny Actor for ESP32, larger Critic for sim)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class SelfBalancingBotPPORunnerCfg:
    """RSL-RL PPO runner configuration with Asymmetric Actor-Critic MLPs.

    Matches ``rsl-rl-lib>=5.0`` (``OnPolicyRunner`` / ``MLPModel``) where:
    - Actor (``[64, 32]``, ELU) reads only ESP32-available ``policy`` observations.
    - Critic (``[128, 128]``, ELU) reads privileged simulation-only ``critic`` observations.
    """

    experiment_name: str = "self_balancing_bot_unloaded"
    run_name: str = "v1_ppo_asymmetric"
    logger: str = "tensorboard"

    # Rollout & training schedule
    num_steps_per_env: int = 24
    max_iterations: int = 1500
    save_interval: int = 100

    # Asymmetric Actor-Critic MLP architectures
    actor_hidden_dims: tuple[int, ...] = (64, 32)
    critic_hidden_dims: tuple[int, ...] = (128, 128)
    activation: str = "elu"
    init_noise_std: float = 0.5
    empirical_normalization: bool = True

    # PPO algorithm hyperparameters
    learning_rate: float = 1e-3
    schedule: str = "adaptive"
    desired_kl: float = 0.01
    clip_param: float = 0.2
    gamma: float = 0.99
    lam: float = 0.95
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    value_loss_coef: float = 1.0
    entropy_coef: float = 0.005
    max_grad_norm: float = 1.0
    use_clipped_value_loss: bool = True

    def to_rsl_rl_dict(self) -> dict[str, Any]:
        """Return a fresh config dict consumable by ``rsl_rl.runners.OnPolicyRunner``."""
        return {
            "experiment_name": self.experiment_name,
            "run_name": self.run_name,
            "logger": self.logger,
            "num_steps_per_env": self.num_steps_per_env,
            "max_iterations": self.max_iterations,
            "save_interval": self.save_interval,
            "obs_groups": {
                "actor": ["policy"],
                "critic": ["critic"],
            },
            "actor": {
                "class_name": "MLPModel",
                "hidden_dims": list(self.actor_hidden_dims),
                "activation": self.activation,
                "obs_normalization": self.empirical_normalization,
                "distribution_cfg": {
                    "class_name": "GaussianDistribution",
                    "init_std": self.init_noise_std,
                    "std_type": "scalar",
                },
            },
            "critic": {
                "class_name": "MLPModel",
                "hidden_dims": list(self.critic_hidden_dims),
                "activation": self.activation,
                "obs_normalization": self.empirical_normalization,
            },
            "algorithm": {
                "class_name": "PPO",
                "num_learning_epochs": self.num_learning_epochs,
                "num_mini_batches": self.num_mini_batches,
                "clip_param": self.clip_param,
                "gamma": self.gamma,
                "lam": self.lam,
                "value_loss_coef": self.value_loss_coef,
                "entropy_coef": self.entropy_coef,
                "learning_rate": self.learning_rate,
                "max_grad_norm": self.max_grad_norm,
                "use_clipped_value_loss": self.use_clipped_value_loss,
                "schedule": self.schedule,
                "desired_kl": self.desired_kl,
            },
            "multi_gpu": None,
        }
