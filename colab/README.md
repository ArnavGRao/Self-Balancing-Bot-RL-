# Google Colab & MCP Remote Training Setup

This directory contains the bootstrap script, GPU fallback detector, and documentation for running Isaac Lab + RSL-RL training on Google Colab Pro GPUs and persisting checkpoints, logs, and USD assets to Google Drive.

## Prerequisite: Start the GPU Runtime Manually

Colab notebooks default to a **CPU-only** runtime on open, and `colab-mcp` cannot change the hardware accelerator. Before running `colab-mcp` cells or `colab/setup_colab.sh`:

1. Open your Google Colab notebook in Chrome (signed in with your Colab Pro account).
2. Click **Runtime → Change runtime type** and select **L4 GPU** (default target; fall back to **T4 GPU** if L4 is temporarily unavailable).
3. Click **Save** and wait until the GPU runtime is connected in the top-right status bar.

## Colab MCP Connection (`colab-mcp`)

Once the GPU runtime is started manually, connect via `colab-mcp` (`open_colab_browser_connection`) to unlock notebook cell inspection, editing, and execution (`get_cells`, `add_code_cell`, `update_cell`, `run_code_cell`, etc.).

> **Note:** The separate `colab` REST MCP server requires separate OAuth authorization; `colab-mcp` works directly through your authenticated Colab browser session.

## Colab Pro GPU Target & Fallback Order (`L4 -> T4`)

Training assumes **NVIDIA L4 (24 GB)** by default (since A100 runtimes are rarely available on Colab Pro). If L4 is unavailable, fall back to T4:

1. **L4 (24 GB) — Primary Default:** `tier=l4`, `RECOMMENDED_NUM_ENVS=1536`
2. **V100 / T4 (16 GB) — Fallback:** `tier=t4_or_16gb`, `RECOMMENDED_NUM_ENVS=512` (1024 can be tested headless without cameras)
3. **A100 (40/80 GB) — Optional (if ever available):** `tier=a100`, `RECOMMENDED_NUM_ENVS=2048`

`colab/detect_gpu.py` automatically queries `nvidia-smi`, writes `colab/.runtime_profile.env`, and sets `GPU_TIER` and `RECOMMENDED_NUM_ENVS` so training scripts adapt cleanly to whichever GPU Colab assigns. If no GPU (or `< 14000 MiB` VRAM) is attached, `detect_gpu.py` fails fast rather than falling back to CPU.

Because checkpoints, TensorBoard logs, and generated USD assets are persisted to `/content/drive/MyDrive/Projects/self_balancing_bot_rl/`, you can stop on one GPU tier and resume seamlessly on another.

## Running Setup in Colab

1. Ensure the **L4 GPU** (or fallback **T4 GPU**) runtime is started and mount Google Drive:
   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   ```
2. Run the bootstrap script from the repository root:
   ```bash
   bash colab/setup_colab.sh
   ```

What `colab/setup_colab.sh` does:
- Verifies GPU allocation via `nvidia-smi` and runs `colab/detect_gpu.py` to generate `colab/.runtime_profile.env`.
- Creates `/content/drive/MyDrive/Projects/self_balancing_bot_rl/{checkpoints,logs,assets/usd}` and symlinks `checkpoints/` and `logs/` to Google Drive.
- Creates a Python 3.12 virtual environment at `/content/isaac_venv` via `uv` and installs `isaaclab[isaacsim,all]` and `rsl-rl-lib`.
- Runs `scripts/tools/verify_urdf.py` and `OMNI_KIT_ACCEPT_EULA=YES /content/isaac_venv/bin/python scripts/tools/convert_urdf_to_usd.py --viz none` to generate `assets/usd/self_balancing_bot/self_balancing_bot.usda`, then syncs `assets/usd/` to Drive.
