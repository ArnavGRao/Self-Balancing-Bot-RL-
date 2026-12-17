"""Configuration for the 100 Hz unloaded self-balancing Isaac Lab environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from isaac_lab.self_balancing_bot.mdp.domain_randomization import DomainRandomizationCfg
from isaac_lab.self_balancing_bot.mdp.observations import ACTOR_OBS_DIM, CRITIC_OBS_DIM
from isaac_lab.self_balancing_bot.mdp.rewards import RewardWeightsCfg
from isaac_lab.self_balancing_bot.robot_cfg import (
    DECIMATION,
    DEFAULT_NUM_ENVS,
    DEFAULT_USD_PATH,
    NOMINAL_FULL_SCALE_TORQUE_NM,
    SIM_DT,
    TIP_OVER_ANGLE_RAD,
    build_robot_articulation_cfg,
)


@dataclass
class BalanceEnvSpec:
    """Plain-Python environment spec importable without Isaac Sim installed."""

    sim_dt: float = SIM_DT
    decimation: int = DECIMATION
    episode_length_s: float = 20.0
    num_envs: int = DEFAULT_NUM_ENVS
    env_spacing: float = 1.5
    action_space: int = 1
    obs_history_len: int = 1
    actor_obs_dim: int = ACTOR_OBS_DIM
    critic_obs_dim: int = CRITIC_OBS_DIM
    max_motor_torque_nm: float = NOMINAL_FULL_SCALE_TORQUE_NM
    tip_over_angle_rad: float = TIP_OVER_ANGLE_RAD
    static_friction: float = 0.8
    dynamic_friction: float = 0.6
    curriculum_scale: float = 1.0
    dr_cfg: DomainRandomizationCfg = field(default_factory=DomainRandomizationCfg)
    reward_weights: RewardWeightsCfg = field(default_factory=RewardWeightsCfg)


def build_direct_rl_env_cfg(
    spec: BalanceEnvSpec | None = None,
    usd_path: str | Path | None = None,
):
    """Build an Isaac Lab ``DirectRLEnvCfg`` instance lazily."""
    import isaaclab.sim as sim_utils
    from isaaclab.envs import DirectRLEnvCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg
    from isaaclab.terrains import TerrainImporterCfg
    from isaaclab.utils import configclass

    cfg_spec = spec or BalanceEnvSpec()
    resolved_usd = Path(usd_path) if usd_path is not None else DEFAULT_USD_PATH

    @configclass
    class SelfBalancingBotEnvCfg(DirectRLEnvCfg):
        decimation: int = cfg_spec.decimation
        episode_length_s: float = cfg_spec.episode_length_s
        action_space: int = cfg_spec.action_space
        observation_space: int = cfg_spec.actor_obs_dim * cfg_spec.obs_history_len
        state_space: int = cfg_spec.critic_obs_dim

        sim: SimulationCfg = SimulationCfg(
            dt=cfg_spec.sim_dt,
            render_interval=cfg_spec.decimation,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=cfg_spec.static_friction,
                dynamic_friction=cfg_spec.dynamic_friction,
                restitution=0.0,
            ),
        )

        terrain: TerrainImporterCfg = TerrainImporterCfg(
            prim_path="/World/ground",
            terrain_type="plane",
            collision_group=-1,
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=cfg_spec.static_friction,
                dynamic_friction=cfg_spec.dynamic_friction,
                restitution=0.0,
            ),
            debug_vis=False,
        )

        scene: InteractiveSceneCfg = InteractiveSceneCfg(
            num_envs=cfg_spec.num_envs,
            env_spacing=cfg_spec.env_spacing,
            replicate_physics=True,
        )

        robot = build_robot_articulation_cfg(usd_path=resolved_usd).replace(
            prim_path="/World/envs/env_.*/Robot"
        )

    env_cfg = SelfBalancingBotEnvCfg()
    env_cfg.spec = cfg_spec
    return env_cfg
