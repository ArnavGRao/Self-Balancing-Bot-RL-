#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRIVE_ROOT="/content/drive/MyDrive/self_balancing_bot_rl"

echo "=== 1. Check GPU Availability & Select Runtime Profile ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Select a Colab Pro GPU runtime (A100 -> L4 -> T4) instead of CPU." >&2
  exit 1
fi
nvidia-smi

RUNTIME_PROFILE="${PROJECT_ROOT}/colab/.runtime_profile.env"
python3 "${PROJECT_ROOT}/colab/detect_gpu.py" --write-env "${RUNTIME_PROFILE}"
# shellcheck source=/dev/null
source "${RUNTIME_PROFILE}"
echo "Using GPU_TIER=${GPU_TIER} with RECOMMENDED_NUM_ENVS=${RECOMMENDED_NUM_ENVS}"

echo "=== 2. Configure Google Drive Persistence ==="
if [ -d "/content/drive/MyDrive" ]; then
  mkdir -p "${DRIVE_ROOT}/checkpoints" "${DRIVE_ROOT}/logs"

  for dir_name in checkpoints logs; do
    local_dir="${PROJECT_ROOT}/${dir_name}"
    drive_dir="${DRIVE_ROOT}/${dir_name}"
    if [ -L "${local_dir}" ]; then
      rm -f "${local_dir}"
    elif [ -d "${local_dir}" ]; then
      cp -rn "${local_dir}/." "${drive_dir}/" || true
      rm -rf "${local_dir}"
    fi
    ln -s "${drive_dir}" "${local_dir}"
    echo "Linked ${local_dir} -> ${drive_dir}"
  done
else
  echo "WARNING: /content/drive/MyDrive not mounted. Mount Drive in Colab to persist checkpoints and logs."
fi

echo "=== 3. Install Isaac Sim, Isaac Lab, and RSL-RL ==="
python3 -m pip install --upgrade pip
python3 -m pip install --upgrade "isaacsim[all,extscache]" --extra-index-url https://pypi.nvidia.com
python3 -m pip install --upgrade isaaclab rsl-rl-lib

echo "=== 4. Verify URDF & Convert to USD ==="
python3 "${PROJECT_ROOT}/scripts/tools/verify_urdf.py"
python3 "${PROJECT_ROOT}/scripts/tools/convert_urdf_to_usd.py" --headless

echo "Setup complete."
