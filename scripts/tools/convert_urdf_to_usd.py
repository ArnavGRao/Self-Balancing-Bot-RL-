#!/usr/bin/env python3
"""Convert the verified unloaded robot URDF into an Isaac Lab USD asset."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URDF = PROJECT_ROOT / "assets" / "urdf" / "self_balancing_bot.urdf"
DEFAULT_USD = PROJECT_ROOT / "assets" / "usd" / "self_balancing_bot" / "self_balancing_bot.usda"


def parse_args() -> argparse.Namespace:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_URDF, help="Input URDF path")
    parser.add_argument("--output", type=Path, default=DEFAULT_USD, help="Output USD path")
    parser.add_argument(
        "--keep-fixed-joints",
        action="store_true",
        help="Disable merging fixed joints during URDF import",
    )
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
        from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

        input_path = args.input.resolve()
        output_path = args.output.resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cfg = UrdfConverterCfg(
            asset_path=str(input_path),
            usd_dir=str(output_path.parent),
            usd_file_name=output_path.name,
            force_usd_conversion=True,
            fix_base=False,
            merge_fixed_joints=not args.keep_fixed_joints,
            make_instanceable=True,
            collision_type="Convex Hull",
            robot_type="Wheeled",
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                drive_type="force",
                target_type="none",
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=0.0,
                    damping=0.0,
                ),
            ),
        )
        converter = UrdfConverter(cfg)
        generated_path = Path(converter.usd_path)
        if not generated_path.is_file():
            raise FileNotFoundError(f"Expected generated USD asset not found: {generated_path}")
        print(f"Generated USD asset: {generated_path}")
        sys.stdout.flush()
        sys.stderr.flush()
        # Avoid Isaac Sim 6.0 / Kit headless teardown segfault in Colab subshells.
        os._exit(0)
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
