# Google Colab & MCP Remote Training Setup

This directory contains the bootstrap script, GPU fallback detector, and documentation for running Isaac Lab + RSL-RL training on Google Colab Pro GPUs and persisting checkpoints to Google Drive.

## Colab MCP Connection (`colab-mcp`)

This project connects to your active Google Colab notebook browser session via `colab-mcp` (`open_colab_browser_connection`), which unlocks notebook cell inspection, editing, and execution (`get_cells`, `add_code_cell`, `update_cell`, `run_code_cell`, etc.).

1. Open your Google Colab notebook in Chrome and sign in with your Colab Pro account.
2. Call `open_colab_browser_connection` via `colab-mcp` to bind the active notebook tab.

> **Note:** The separate `colab` REST MCP server requires separate OAuth authorization; `colab-mcp` works directly through your authenticated Colab browser session.

## Colab Pro GPU Fallback Order (`A100 -> L4 -> V100 -> T4`)

When a preferred Colab Pro GPU runtime is temporarily unavailable due to capacity limits, fall back in this order:

1. **A100 (40/80 GB)** — `tier=a100`, `RECOMMENDED_NUM_ENVS=2048` (fastest throughput)
2. **L4 (24 GB)** — `tier=l4`, `RECOMMENDED_NUM_ENVS=1536` (recommended fallback)
3. **V100 / T4 (16 GB)** — `tier=t4_or_16gb`, `RECOMMENDED_NUM_ENVS=512` (safe default when A100/L4 are unavailable; `1024` can be tested headless without cameras)

`colab/detect_gpu.py` automatically queries `nvidia-smi`, writes `colab/.runtime_profile.env`, and sets `GPU_TIER` and `RECOMMENDED_NUM_ENVS` so training scripts adapt cleanly to whichever GPU Colab assigns. If no GPU (or `< 14000 MiB` VRAM) is attached, `detect_gpu.py` fails fast rather than falling back to CPU.

Because checkpoints and TensorBoard logs are symlinked to Google Drive (`/content/drive/MyDrive/self_balancing_bot_rl/`), you can stop on one GPU tier and resume training seamlessly on another when a runtime becomes available.

## Running Setup in Colab

1. Mount Google Drive in your Colab notebook (or ensure `/content/drive/MyDrive` is mounted):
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
- Creates `/content/drive/MyDrive/self_balancing_bot_rl/{checkpoints,logs}` and symlinks `checkpoints/` and `logs/` to Google Drive so session disconnects or GPU switches do not lose training runs.
- Installs `isaacsim`, `isaaclab`, and `rsl-rl-lib` (RSL-RL).
- Runs `scripts/tools/verify_urdf.py` and `scripts/tools/convert_urdf_to_usd.py --headless` to generate `assets/usd/self_balancing_bot.usd`.
