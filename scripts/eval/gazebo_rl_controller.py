#!/usr/bin/env python3
"""100 Hz ROS 2 Jazzy balance controller for Gazebo Harmonic (NumPy RL policy or PD baseline)."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaac_lab.self_balancing_bot.mdp.actuators import Esp32MotorDriverModel  # noqa: E402
from isaac_lab.self_balancing_bot.mdp.observations import (  # noqa: E402
    ACTOR_OBS_DIM,
    ComplementaryFilter98_2,
    ObservationHistoryBuffer,
    compute_actor_obs,
    extract_pitch_from_quat_xyzw,
)
from isaac_lab.self_balancing_bot.robot_cfg import (  # noqa: E402
    CONTROL_DT,
    LEFT_WHEEL_JOINT,
    NOMINAL_FULL_SCALE_TORQUE_NM,
    RIGHT_WHEEL_JOINT,
    TIP_OVER_ANGLE_RAD,
    WHEEL_DRIVE_SIGNS,
    WHEEL_RADIUS_M,
)


class NumpyActorPolicy:
    """Standalone PyTorch-free Actor MLP forward pass loaded from ``.npz``."""

    def __init__(self, weights_path: Path) -> None:
        data = np.load(str(weights_path), allow_pickle=False)
        self.w0 = data["weights_0"].astype(np.float32)
        self.b0 = data["bias_0"].astype(np.float32)
        self.w1 = data["weights_1"].astype(np.float32)
        self.b1 = data["bias_1"].astype(np.float32)
        self.w2 = data["weights_2"].astype(np.float32)
        self.b2 = data["bias_2"].astype(np.float32)
        self.obs_mean = data["obs_mean"].astype(np.float32)
        self.obs_std = data["obs_std"].astype(np.float32)
        self.activation = str(data["activation"].item()) if "activation" in data else "elu"
        self.obs_dim = int(data["obs_dim"].item()) if "obs_dim" in data else int(self.w0.shape[1])

    def _act_fn(self, x: np.ndarray) -> np.ndarray:
        if self.activation == "tanh":
            return np.tanh(x)
        return np.where(x > 0.0, x, np.expm1(np.clip(x, -40.0, 0.0)))

    def __call__(self, obs: np.ndarray) -> float:
        x = (obs.reshape(-1).astype(np.float32) - self.obs_mean) / (self.obs_std + 1e-8)
        h0 = self._act_fn(self.w0 @ x + self.b0)
        h1 = self._act_fn(self.w1 @ h0 + self.b1)
        out = self.w2 @ h1 + self.b2
        return float(np.clip(out[0], -1.0, 1.0))


class BaselinePDController:
    """PD baseline controller signed for the URDF chassis X-axle / Y-roll convention."""

    def __init__(self, kp: float = 2.0, kd: float = 0.20, kv: float = 0.003) -> None:
        self.kp = float(kp)
        self.kd = float(kd)
        self.kv = float(kv)
        self.obs_dim = ACTOR_OBS_DIM

    def __call__(self, obs: np.ndarray) -> float:
        pitch, pitch_vel, wheel_speed = obs.reshape(-1)[:3]
        # Positive pitch leans toward -Y; negative drive u rolls wheels toward -Y to catch the fall.
        u = -(self.kp * float(pitch) + self.kd * float(pitch_vel)) + self.kv * float(wheel_speed)
        return float(np.clip(u, -1.0, 1.0))


def resolve_controller(mode: str, weights_path: Path | None):
    if mode == "rl" or (mode == "auto" and weights_path is not None):
        if weights_path is None or not weights_path.is_file():
            raise FileNotFoundError(f"RL weights .npz file not found: {weights_path}")
        return f"RL Policy ({weights_path.name})", NumpyActorPolicy(weights_path)
    return "Baseline PD Controller", BaselinePDController()


def run_ros_node(args: argparse.Namespace) -> int:
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import Imu, JointState
    from std_msgs.msg import Float64

    ctrl_name, controller = resolve_controller(args.controller, args.weights)
    step_obs_dim = 5 if controller.obs_dim % 5 == 0 else 4
    history_len = max(1, controller.obs_dim // step_obs_dim)

    class GazeboBalanceNode(Node):
        def __init__(self) -> None:
            super().__init__(
                "gazebo_balance_controller",
                parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
            )
            self.driver = Esp32MotorDriverModel(
                num_envs=1, max_motor_torque_nm=NOMINAL_FULL_SCALE_TORQUE_NM
            )
            self.comp_filter = ComplementaryFilter98_2(num_envs=1, dt=CONTROL_DT)
            self.obs_history = ObservationHistoryBuffer(
                num_envs=1, obs_dim=step_obs_dim, history_len=history_len
            )

            self.has_imu = False
            self.filter_initialized = False
            self.raw_pitch = 0.0
            self.pitch_vel = 0.0
            self.avg_wheel_vel = 0.0
            self.prev_action = 0.0
            self.est_pos_m = 0.0
            self.tipped = False
            self.step_count = 0

            self.pub_left = self.create_publisher(Float64, "/left_wheel_effort", 10)
            self.pub_right = self.create_publisher(Float64, "/right_wheel_effort", 10)
            self.create_subscription(Imu, "/imu", self._on_imu, 10)
            self.create_subscription(JointState, "/joint_states", self._on_joint_states, 10)
            self.get_logger().info(f"Started 100 Hz Gazebo controller: {ctrl_name}")

        def _on_imu(self, msg: Imu) -> None:
            q = np.array(
                [
                    msg.orientation.x,
                    msg.orientation.y,
                    msg.orientation.z,
                    msg.orientation.w,
                ],
                dtype=np.float32,
            )
            self.raw_pitch = float(extract_pitch_from_quat_xyzw(q))
            self.pitch_vel = float(msg.angular_velocity.x)
            if not self.filter_initialized:
                self.comp_filter.reset(init_pitch=np.array([self.raw_pitch], dtype=np.float32))
                self.filter_initialized = True
            self.has_imu = True
            self._on_control_step()

        def _on_joint_states(self, msg: JointState) -> None:
            name_to_vel = dict(zip(msg.name, msg.velocity))
            left_key = LEFT_WHEEL_JOINT if LEFT_WHEEL_JOINT in name_to_vel else "left_wheel_joint"
            right_key = RIGHT_WHEEL_JOINT if RIGHT_WHEEL_JOINT in name_to_vel else "right_wheel_joint"
            if left_key in name_to_vel and right_key in name_to_vel:
                v_l = float(name_to_vel[left_key]) * WHEEL_DRIVE_SIGNS[0]
                v_r = float(name_to_vel[right_key]) * WHEEL_DRIVE_SIGNS[1]
                self.avg_wheel_vel = 0.5 * (v_l + v_r)

        def _on_control_step(self) -> None:
            if not self.has_imu:
                return

            filtered_pitch = float(
                self.comp_filter.update(
                    np.array([self.pitch_vel], dtype=np.float32),
                    np.array([self.raw_pitch], dtype=np.float32),
                )[0]
            )
            self.est_pos_m += self.avg_wheel_vel * WHEEL_RADIUS_M * CONTROL_DT
            obs_step = compute_actor_obs(
                pitch_rad=np.array([filtered_pitch], dtype=np.float32),
                pitch_vel_rad_s=np.array([self.pitch_vel], dtype=np.float32),
                wheel_speed_rad_s=np.array([self.avg_wheel_vel], dtype=np.float32),
                prev_action=np.array([self.prev_action], dtype=np.float32),
                est_pos_m=np.array([self.est_pos_m], dtype=np.float32),
            )
            obs = self.obs_history.update(obs_step[:, :step_obs_dim])[0]

            if not self.tipped and abs(self.raw_pitch) > TIP_OVER_ANGLE_RAD:
                self.tipped = True
                self.get_logger().warn(
                    f"45 deg tip-over cutoff triggered at pitch={math.degrees(self.raw_pitch):+.2f} deg"
                )

            action = 0.0 if self.tipped else float(controller(obs))
            cmd = self.driver.step(
                np.array([action], dtype=np.float32),
                tip_over=np.array([self.tipped], dtype=bool),
            )
            self.prev_action = action

            msg_l = Float64()
            msg_r = Float64()
            msg_l.data = float(cmd.wheel_torques[0, 0])
            msg_r.data = float(cmd.wheel_torques[0, 1])
            self.pub_left.publish(msg_l)
            self.pub_right.publish(msg_r)

            self.step_count += 1
            if self.step_count % 100 == 0:
                self.get_logger().info(
                    f"t={self.step_count * CONTROL_DT:.1f}s | pitch={math.degrees(self.raw_pitch):+.2f} deg | "
                    f"wheel={self.avg_wheel_vel:+.2f} rad/s | pos={self.est_pos_m:+.3f}m | "
                    f"pwm={float(cmd.pwm[0]):+.0f}/140"
                )

    rclpy.init()
    node = GazeboBalanceNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=None, help="Path to actor_weights.npz")
    parser.add_argument("--controller", choices=("auto", "rl", "pd"), default="auto")
    return parser.parse_args()


def main() -> int:
    return run_ros_node(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
