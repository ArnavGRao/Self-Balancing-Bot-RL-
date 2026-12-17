# Self-Balancing Bot — Solo Sim-to-Real RL Project (Unloaded Robot)

Directory structure for the 4-phase sim-to-real RL balancing pipeline on an unloaded two-wheeled self-balancing robot (ESP32 + MPU6050 + LM393 optical encoder + L298N).

## Directory Map

### Phase 1: Robot Model & Environment Setup
- `assets/urdf/` — Verified unloaded robot URDF (`self_balancing_bot.urdf`), `robot_meta.xml`, and `.dae` meshes in `assets/urdf/meshes/`.
- `assets/usd/` — Isaac Lab USD assets converted from URDF (`self_balancing_bot/self_balancing_bot.usda`).
- `colab/` — Google Colab setup scripts, training launchers, Google Drive checkpoint sync (`MyDrive/Projects/self_balancing_bot_rl/`), and MCP workflow helpers. **Note:** Manually start/select the Colab **L4 GPU** runtime (`Runtime -> Change runtime type -> L4 GPU`) before running `colab-mcp` cells.
- `scripts/tools/` — URDF-to-USD conversion and mass/wheel-radius/CoM verification scripts.

### Phase 2: RL Task Design & Domain Randomization (No Payload)
- `isaac_lab/self_balancing_bot/` — Python package for the Isaac Lab RL environment:
  - `envs/` — 100 Hz (10 ms) balance environment and actuator limits (140/255 PWM cap, 30 units/10 ms slew rate).
  - `mdp/` — Actor/privileged critic observations, actions, rewards, terminations, domain randomization, and curriculum.
  - `agents/` — RSL-RL Asymmetric Actor-Critic PPO (and optional SAC/FastTD3) configurations.

### Phase 3: Training & Simulation Verification
- `scripts/train/` — Training entry points (PPO, optional SAC/FastTD3).
- `scripts/eval/` — Harsher-randomization evaluation scripts.
- `logs/` — TensorBoard runs and pulled training logs.
- `checkpoints/` — Model checkpoints synced from Colab / Google Drive.

### Phase 4: ESP32 Deployment & Physical Testing
- `deployment/export/` — PyTorch-to-C++ header exporter (weights, biases, input normalization mean/std).
- `deployment/tests/` — Host-side C++ vs. PyTorch forward-pass numerical parity tests (>= 4 decimal places).
- `firmware/esp32_balance/include/` — Generated C++ policy header (`policy_weights.h`), forward-pass header, and hardware/fail-safe configs.
- `firmware/esp32_balance/src/` — ESP32 100 Hz loop, MPU6050 98/2 complementary filter, LM393 encoder, L298N driver, hardware fail-safes, and Bluetooth DISARM.
- `docs/` — Sim-to-real checklist, dry-run/tethered test logs, and sim-to-real tuning notes.
