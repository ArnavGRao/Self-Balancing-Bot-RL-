#!/usr/bin/env python3
"""Export a trained Actor policy (.npz or .pt) into hardware_connection/policy_weights.h."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Mapping

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "checkpoints" / "v1_ppo_pos_strong" / "actor_weights.npz"
DEFAULT_OUTPUT = PROJECT_ROOT / "hardware_connection" / "policy_weights.h"
STEP_OBS_DIM = 5


def _format_1d(arr: np.ndarray, cols: int = 6) -> str:
    vals = [f"{float(v):.8e}f" for v in arr.reshape(-1)]
    lines = []
    for i in range(0, len(vals), cols):
        lines.append("    " + ", ".join(vals[i : i + cols]))
    return ",\n".join(lines)


def _format_2d(arr: np.ndarray, cols: int = 6) -> str:
    rows = []
    for r in range(arr.shape[0]):
        vals = [f"{float(v):.8e}f" for v in arr[r]]
        if len(vals) <= cols:
            rows.append("    {" + ", ".join(vals) + "}")
        else:
            chunks = ["        " + ", ".join(vals[i : i + cols]) for i in range(0, len(vals), cols)]
            rows.append("    {\n" + ",\n".join(chunks) + "\n    }")
    return ",\n".join(rows)


def load_policy_arrays(input_path: Path, activation: str = "elu") -> dict[str, np.ndarray]:
    """Load Actor weights and normalization stats from ``.npz`` or ``.pt``."""
    suffix = input_path.suffix.lower()
    if suffix == ".pt":
        from scripts.tools.export_actor_npz import export_checkpoint_to_npz

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_npz = Path(tmpdir) / "actor_weights.npz"
            export_checkpoint_to_npz(input_path, tmp_npz, activation=activation)
            with np.load(str(tmp_npz), allow_pickle=False) as data:
                return {k: np.array(data[k]) for k in data.files}

    if suffix != ".npz":
        raise ValueError(f"Unsupported input format '{input_path.suffix}'; expected .npz or .pt")

    with np.load(str(input_path), allow_pickle=False) as data:
        return {k: np.array(data[k]) for k in data.files}


def render_policy_weights_header(
    arrays: Mapping[str, np.ndarray],
    source_label: str = "v1_ppo_pos_strong",
    step_obs_dim: int = STEP_OBS_DIM,
) -> str:
    """Render C++ header contents containing plain static const float arrays."""
    w0 = np.asarray(arrays["weights_0"], dtype=np.float32)
    b0 = np.asarray(arrays["bias_0"], dtype=np.float32).reshape(-1)
    w1 = np.asarray(arrays["weights_1"], dtype=np.float32)
    b1 = np.asarray(arrays["bias_1"], dtype=np.float32).reshape(-1)
    w2 = np.asarray(arrays["weights_2"], dtype=np.float32)
    b2 = np.asarray(arrays["bias_2"], dtype=np.float32).reshape(-1)
    obs_mean = np.asarray(arrays["obs_mean"], dtype=np.float32).reshape(-1)
    obs_std = np.asarray(arrays["obs_std"], dtype=np.float32).reshape(-1)

    obs_dim = int(w0.shape[1])
    h0_dim = int(w0.shape[0])
    h1_dim = int(w1.shape[0])
    act_dim = int(w2.shape[0])
    if obs_dim % step_obs_dim != 0:
        step_obs_dim = obs_dim
    history_len = max(1, obs_dim // step_obs_dim)

    act_name = (
        str(arrays["activation"].item()).strip().lower()
        if "activation" in arrays
        else "elu"
    )
    act_elu = 1 if act_name == "elu" else 0

    return f"""#ifndef POLICY_WEIGHTS_H
#define POLICY_WEIGHTS_H

// Auto-generated from: {source_label}
// Do not edit weights manually; regenerate via scripts/tools/export_policy_header.py.

static const int POLICY_STEP_OBS_DIM = {step_obs_dim};
static const int POLICY_HISTORY_LEN = {history_len};
static const int POLICY_OBS_DIM = {obs_dim};
static const int POLICY_H0_DIM = {h0_dim};
static const int POLICY_H1_DIM = {h1_dim};
static const int POLICY_ACT_DIM = {act_dim};
static const int POLICY_ACTIVATION_ELU = {act_elu};

static const float POLICY_OBS_MEAN[POLICY_OBS_DIM] = {{
{_format_1d(obs_mean)}
}};

static const float POLICY_OBS_STD[POLICY_OBS_DIM] = {{
{_format_1d(obs_std)}
}};

static const float POLICY_W0[POLICY_H0_DIM][POLICY_OBS_DIM] = {{
{_format_2d(w0)}
}};

static const float POLICY_B0[POLICY_H0_DIM] = {{
{_format_1d(b0)}
}};

static const float POLICY_W1[POLICY_H1_DIM][POLICY_H0_DIM] = {{
{_format_2d(w1)}
}};

static const float POLICY_B1[POLICY_H1_DIM] = {{
{_format_1d(b1)}
}};

static const float POLICY_W2[POLICY_ACT_DIM][POLICY_H1_DIM] = {{
{_format_2d(w2)}
}};

static const float POLICY_B2[POLICY_ACT_DIM] = {{
{_format_1d(b2)}
}};

#endif  // POLICY_WEIGHTS_H
"""


def export_policy_header(
    input_path: Path,
    output_path: Path,
    activation: str = "elu",
    step_obs_dim: int = STEP_OBS_DIM,
) -> Path:
    """Export weights from ``input_path`` (.npz or .pt) to ``output_path`` (.h)."""
    arrays = load_policy_arrays(input_path, activation=activation)
    header_text = render_policy_weights_header(
        arrays,
        source_label=f"{input_path.parent.name}/{input_path.name}",
        step_obs_dim=step_obs_dim,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(header_text, encoding="utf-8")
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input .npz or .pt file")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output .h header path")
    parser.add_argument("--activation", choices=("elu", "tanh"), default="elu")
    parser.add_argument("--step-obs-dim", type=int, default=STEP_OBS_DIM)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    out = export_policy_header(
        args.input,
        args.output,
        activation=args.activation,
        step_obs_dim=args.step_obs_dim,
    )
    print(f"Exported C++ policy header to: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
