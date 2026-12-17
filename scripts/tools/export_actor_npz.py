#!/usr/bin/env python3
"""Export an RSL-RL 5.0 Actor checkpoint (.pt) to a standalone NumPy (.npz) bundle."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np


def _extract_layer_index(key: str) -> int:
    nums = re.findall(r"\d+", key)
    return int(nums[-1]) if nums else 0


def export_checkpoint_to_npz(
    checkpoint_path: Path,
    output_path: Path,
    activation: str = "elu",
) -> Path:
    """Extract Actor MLP weights, biases, and observation normalizer stats to ``.npz``."""
    import torch

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    state_dict = (
        ckpt.get("actor_state_dict")
        or ckpt.get("model_state_dict")
        or ckpt.get("policy_state_dict")
        or ckpt
    )
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported checkpoint structure in {checkpoint_path}")

    weight_keys = sorted(
        [k for k in state_dict if "mlp" in k and k.endswith(".weight")],
        key=_extract_layer_index,
    )
    bias_keys = sorted(
        [k for k in state_dict if "mlp" in k and k.endswith(".bias")],
        key=_extract_layer_index,
    )
    if not weight_keys:
        weight_keys = sorted(
            [k for k in state_dict if k.startswith("actor.") and k.endswith(".weight")],
            key=_extract_layer_index,
        )
        bias_keys = sorted(
            [k for k in state_dict if k.startswith("actor.") and k.endswith(".bias")],
            key=_extract_layer_index,
        )

    if len(weight_keys) != 3 or len(bias_keys) != 3:
        raise ValueError(
            f"Expected 3 Actor MLP layers ([64, 32] -> 1), found weights={weight_keys}, biases={bias_keys}"
        )

    arrays: dict[str, np.ndarray] = {}
    for idx, (wk, bk) in enumerate(zip(weight_keys, bias_keys)):
        arrays[f"weights_{idx}"] = state_dict[wk].detach().cpu().numpy().astype(np.float32)
        arrays[f"bias_{idx}"] = state_dict[bk].detach().cpu().numpy().astype(np.float32)

    obs_dim = int(arrays["weights_0"].shape[1])

    # Extract observation normalizer mean/std if present
    mean_tensor = None
    std_tensor = None
    var_tensor = None
    for k, v in state_dict.items():
        if "obs_normalizer" not in k:
            continue
        if k.endswith("._mean") or k.endswith(".mean") or k.endswith("running_mean"):
            mean_tensor = v
        elif k.endswith("._std") or k.endswith(".std"):
            std_tensor = v
        elif k.endswith("._var") or k.endswith(".var") or k.endswith("running_var"):
            var_tensor = v

    if mean_tensor is not None:
        obs_mean = mean_tensor.detach().cpu().numpy().reshape(-1).astype(np.float32)
    else:
        obs_mean = np.zeros(obs_dim, dtype=np.float32)

    if std_tensor is not None:
        obs_std = std_tensor.detach().cpu().numpy().reshape(-1).astype(np.float32)
    elif var_tensor is not None:
        obs_std = np.sqrt(
            var_tensor.detach().cpu().numpy().reshape(-1).astype(np.float32) + 1e-8
        )
    else:
        obs_std = np.ones(obs_dim, dtype=np.float32)

    arrays["obs_mean"] = obs_mean
    arrays["obs_std"] = obs_std
    arrays["activation"] = np.array(activation)
    arrays["obs_dim"] = np.array(obs_dim, dtype=np.int64)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(output_path), **arrays)
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to RSL-RL .pt file")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/v1_ppo_asymmetric/actor_weights.npz"),
        help="Output .npz path",
    )
    parser.add_argument("--activation", choices=("elu", "tanh"), default="elu")
    args = parser.parse_args()

    out = export_checkpoint_to_npz(args.checkpoint, args.output, activation=args.activation)
    print(f"Exported standalone NumPy actor weights to: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
