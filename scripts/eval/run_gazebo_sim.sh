#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

set +u
source /opt/ros/jazzy/setup.bash
set -u

python3 "${PROJECT_ROOT}/gazebo_sim/build_gazebo_model.py"

WORLD_SDF="${PROJECT_ROOT}/gazebo_sim/balance_world.sdf"
MODEL_SDF="${PROJECT_ROOT}/gazebo_sim/self_balancing_bot.sdf"

export GZ_PARTITION="self_balancing_bot_$$"
export GZ_SIM_RESOURCE_PATH="${PROJECT_ROOT}/assets/urdf:${GZ_SIM_RESOURCE_PATH:-}"

PIDS=()
GZ_PID=""
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    pkill -TERM -P "${pid}" 2>/dev/null || true
    kill -TERM "${pid}" 2>/dev/null || true
  done
  sleep 0.3
  for pid in "${PIDS[@]:-}"; do
    pkill -KILL -P "${pid}" 2>/dev/null || true
    kill -KILL "${pid}" 2>/dev/null || true
  done
  if [ -n "${GZ_PID}" ]; then
    wait "${GZ_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Launching Gazebo Harmonic 3D simulation (partition=${GZ_PARTITION})..."
gz sim -r "${WORLD_SDF}" &
GZ_PID=$!
PIDS+=("${GZ_PID}")

until gz topic -l 2>/dev/null | grep -q "^/clock$" \
  && gz service -l 2>/dev/null | grep -q "^/world/balance_world/create$"; do
  if ! kill -0 "${GZ_PID}" 2>/dev/null; then
    echo "ERROR: Gazebo exited before /world/balance_world/create became available." >&2
    exit 1
  fi
  sleep 0.3
done

echo "Starting ros_gz_bridge (clock, imu, joint_states, left/right wheel efforts)..."
ros2 run ros_gz_bridge parameter_bridge \
  /clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock \
  /imu@sensor_msgs/msg/Imu[gz.msgs.IMU \
  /joint_states@sensor_msgs/msg/JointState[gz.msgs.Model \
  /model/self_balancing_bot/joint/left_wheel_joint/cmd_force@std_msgs/msg/Float64]gz.msgs.Double \
  /model/self_balancing_bot/joint/right_wheel_joint/cmd_force@std_msgs/msg/Float64]gz.msgs.Double \
  --ros-args \
  -r /model/self_balancing_bot/joint/left_wheel_joint/cmd_force:=/left_wheel_effort \
  -r /model/self_balancing_bot/joint/right_wheel_joint/cmd_force:=/right_wheel_effort &
PIDS+=($!)

echo "Starting 100 Hz balance controller..."
python3 "${PROJECT_ROOT}/scripts/eval/gazebo_rl_controller.py" "$@" &
PIDS+=($!)

sleep 1.5

echo "Spawning self_balancing_bot upright at z=0.122 (tilt 0.05 rad)..."
ros2 run ros_gz_sim create \
  -world balance_world \
  -file "${MODEL_SDF}" \
  -name self_balancing_bot \
  -x 0.0 -y 0.0 -z 0.122 -R 0.05

wait "${GZ_PID}" || true
