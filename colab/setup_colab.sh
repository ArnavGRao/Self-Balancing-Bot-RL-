#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DRIVE_ROOT="/content/drive/MyDrive/Projects/self_balancing_bot_rl"
VENV_DIR="/content/isaac_venv"

echo "=== 1. Check GPU Availability & Select Runtime Profile ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. You must manually start/select a GPU runtime in Colab (Runtime -> Change runtime type -> L4 GPU, falling back to T4) before running setup." >&2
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
  mkdir -p "${DRIVE_ROOT}/checkpoints" "${DRIVE_ROOT}/logs" "${DRIVE_ROOT}/assets/usd"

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
  echo "WARNING: /content/drive/MyDrive not mounted. Mount Drive in Colab to persist checkpoints, logs, and USD assets."
fi

echo "=== 3. Install Isaac Lab, Isaac Sim, and RSL-RL (Python 3.12 via uv) ==="
export PATH="/root/.local/bin:${PATH}"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
if [ ! -d "${VENV_DIR}" ]; then
  uv venv --python 3.12 "${VENV_DIR}"
fi
uv pip install --python "${VENV_DIR}/bin/python" --upgrade pip
uv pip install --python "${VENV_DIR}/bin/python" \
  "isaaclab[isaacsim,all]" rsl-rl-lib \
  --extra-index-url https://pypi.nvidia.com \
  --index-strategy unsafe-best-match

echo "=== 4. Verify URDF & Convert to USD ==="
export OMNI_KIT_ACCEPT_EULA=YES
python3 "${PROJECT_ROOT}/scripts/tools/verify_urdf.py"
"${VENV_DIR}/bin/python" "${PROJECT_ROOT}/scripts/tools/convert_urdf_to_usd.py" --viz none

if [ -d "/content/drive/MyDrive" ]; then
  cp -a "${PROJECT_ROOT}/assets/usd/." "${DRIVE_ROOT}/assets/usd/"
  echo "Synced USD assets to ${DRIVE_ROOT}/assets/usd/"
fi

echo "Setup complete."
