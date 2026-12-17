#!/usr/bin/env python3
"""Detect attached Colab GPU and recommend Isaac Lab parallel env count along L4 -> T4 (or A100 if available)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_PATH = PROJECT_ROOT / "colab" / ".runtime_profile.env"

MIN_VRAM_MIB = 14000
FALLBACK_CHAIN = "L4 -> T4 (or A100 if available)"


@dataclass(frozen=True)
class GpuProfile:
    gpu_name: str
    vram_mib: int
    tier: str
    recommended_num_envs: int
    note: str


def classify_gpu(gpu_name: str, vram_mib: int) -> GpuProfile:
    """Map GPU name and total VRAM (MiB) to a Colab Pro tier and env count."""
    if vram_mib < MIN_VRAM_MIB:
        raise RuntimeError(
            f"Unsupported GPU '{gpu_name}' with {vram_mib} MiB VRAM (< {MIN_VRAM_MIB} MiB). "
            f"Retry or switch to the next available Colab Pro GPU ({FALLBACK_CHAIN}) instead of CPU."
        )

    if vram_mib >= 35000:
        return GpuProfile(
            gpu_name=gpu_name,
            vram_mib=vram_mib,
            tier="a100",
            recommended_num_envs=2048,
            note="A100 (40/80 GB class): full 2048 parallel envs.",
        )

    if vram_mib >= 20000:
        return GpuProfile(
            gpu_name=gpu_name,
            vram_mib=vram_mib,
            tier="l4",
            recommended_num_envs=1536,
            note="L4 (24 GB class): 1536 parallel envs.",
        )

    return GpuProfile(
        gpu_name=gpu_name,
        vram_mib=vram_mib,
        tier="t4_or_16gb",
        recommended_num_envs=512,
        note="T4/V100 (16 GB class): safe default 512 parallel envs (1024 may fit headless without cameras).",
    )


def query_nvidia_smi() -> tuple[str, int]:
    """Query the first attached CUDA GPU via nvidia-smi."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"nvidia-smi not found (no GPU runtime attached). "
            f"Retry or select an available Colab Pro GPU ({FALLBACK_CHAIN}) instead of CPU."
        ) from exc

    if proc.returncode != 0 or not proc.stdout.strip():
        err = proc.stderr.strip() or "no GPU reported"
        raise RuntimeError(
            f"nvidia-smi failed ({err}). "
            f"Retry or select an available Colab Pro GPU ({FALLBACK_CHAIN}) instead of CPU."
        )

    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 2:
        raise RuntimeError(f"Unexpected nvidia-smi output: {first_line!r}")

    return parts[0], int(float(parts[1]))


def parse_mock_gpu(spec: str) -> tuple[str, int]:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 2:
        raise ValueError(f"--mock-gpu must be '<name>,<vram_mib>', got {spec!r}")
    return parts[0], int(float(parts[1]))


def write_env_file(profile: GpuProfile, env_path: Path) -> None:
    env_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        f'GPU_NAME="{profile.gpu_name}"\n'
        f"GPU_VRAM_MIB={profile.vram_mib}\n"
        f"GPU_TIER={profile.tier}\n"
        f"RECOMMENDED_NUM_ENVS={profile.recommended_num_envs}\n"
    )
    env_path.write_text(content, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mock-gpu",
        type=str,
        default=None,
        help="Optional '<name>,<vram_mib>' override for local testing without nvidia-smi",
    )
    parser.add_argument(
        "--write-env",
        type=Path,
        default=None,
        help=f"Write GPU profile env vars to path (e.g. {DEFAULT_ENV_PATH})",
    )
    args = parser.parse_args()

    try:
        if args.mock_gpu is not None:
            gpu_name, vram_mib = parse_mock_gpu(args.mock_gpu)
        else:
            gpu_name, vram_mib = query_nvidia_smi()

        profile = classify_gpu(gpu_name, vram_mib)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"GPU: {profile.gpu_name} ({profile.vram_mib} MiB)")
    print(f"GPU_TIER={profile.tier}")
    print(f"RECOMMENDED_NUM_ENVS={profile.recommended_num_envs}")
    print(f"Note: {profile.note}")

    if args.write_env is not None:
        write_env_file(profile, args.write_env)
        os.chmod(args.write_env, 0o644)
        print(f"Wrote runtime profile: {args.write_env}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
