#!/usr/bin/env python3
"""Verify unloaded URDF meshes, kinematics, mass, wheel geometry, CoM, and inertias."""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_URDF_PATH = PROJECT_ROOT / "assets" / "urdf" / "self_balancing_bot.urdf"


@dataclass
class VerificationSummary:
    root_link: str
    total_mass_kg: float
    composite_com_root_m: np.ndarray
    axle_midpoint_root_m: np.ndarray
    com_rel_axle_m: np.ndarray
    wheel_radius_m: float | None
    wheel_width_m: float | None
    track_width_m: float | None
    wheel_axes_in_root: dict[str, np.ndarray]
    missing_meshes: list[str]
    inertia_errors: list[str]
    warnings: list[str]


def _parse_vec(text: str | None, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    if not text:
        return np.array(default, dtype=np.float64)
    return np.array([float(x) for x in text.strip().split()], dtype=np.float64)


def _rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _origin_to_transform(origin_elem: ET.Element | None) -> np.ndarray:
    tf = np.eye(4, dtype=np.float64)
    if origin_elem is None:
        return tf
    xyz = _parse_vec(origin_elem.attrib.get("xyz"))
    rpy = _parse_vec(origin_elem.attrib.get("rpy"))
    tf[:3, :3] = _rpy_to_matrix(rpy)
    tf[:3, 3] = xyz
    return tf


def _validate_inertia(link_name: str, inertial_elem: ET.Element | None) -> tuple[float, np.ndarray, list[str]]:
    errors: list[str] = []
    if inertial_elem is None:
        return 0.0, np.zeros(3, dtype=np.float64), errors

    mass_elem = inertial_elem.find("mass")
    mass = float(mass_elem.attrib["value"]) if mass_elem is not None else 0.0
    if mass <= 0.0:
        errors.append(f"Link '{link_name}' has non-positive mass: {mass}")

    com_local = np.zeros(3, dtype=np.float64)
    origin_elem = inertial_elem.find("origin")
    if origin_elem is not None:
        com_local = _parse_vec(origin_elem.attrib.get("xyz"))

    inertia_elem = inertial_elem.find("inertia")
    if inertia_elem is None:
        errors.append(f"Link '{link_name}' has <inertial> without <inertia>")
        return mass, com_local, errors

    ixx = float(inertia_elem.attrib["ixx"])
    iyy = float(inertia_elem.attrib["iyy"])
    izz = float(inertia_elem.attrib["izz"])
    ixy = float(inertia_elem.attrib.get("ixy", 0.0))
    ixz = float(inertia_elem.attrib.get("ixz", 0.0))
    iyz = float(inertia_elem.attrib.get("iyz", 0.0))

    tensor = np.array(
        [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
        dtype=np.float64,
    )
    if ixx <= 0.0 or iyy <= 0.0 or izz <= 0.0:
        errors.append(f"Link '{link_name}' has non-positive diagonal inertia: {(ixx, iyy, izz)}")

    eigvals = np.linalg.eigvalsh(tensor)
    if np.any(eigvals <= 0.0):
        errors.append(f"Link '{link_name}' inertia tensor is not positive definite (eigvals={eigvals})")

    e0, e1, e2 = np.sort(eigvals)
    if e0 + e1 < e2 - 1e-12:
        errors.append(
            f"Link '{link_name}' principal inertias violate triangle inequality: {eigvals}"
        )

    return mass, com_local, errors


def verify_urdf(urdf_path: Path, verbose: bool = True) -> VerificationSummary:
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    urdf_dir = urdf_path.parent

    links = {link.attrib["name"]: link for link in root.findall("link")}
    joints = root.findall("joint")

    child_links = {j.find("child").attrib["link"] for j in joints}
    root_candidates = [name for name in links if name not in child_links]
    if len(root_candidates) != 1:
        raise RuntimeError(f"Expected 1 root link, found {root_candidates}")
    root_link = root_candidates[0]

    # Forward kinematics from root_link
    link_transforms: dict[str, np.ndarray] = {root_link: np.eye(4, dtype=np.float64)}
    children_by_parent: dict[str, list[ET.Element]] = {}
    for j in joints:
        parent = j.find("parent").attrib["link"]
        children_by_parent.setdefault(parent, []).append(j)

    queue = [root_link]
    while queue:
        parent = queue.pop(0)
        parent_tf = link_transforms[parent]
        for j in children_by_parent.get(parent, []):
            child = j.find("child").attrib["link"]
            rel_tf = _origin_to_transform(j.find("origin"))
            link_transforms[child] = parent_tf @ rel_tf
            queue.append(child)

    missing_meshes: list[str] = []
    inertia_errors: list[str] = []
    warnings: list[str] = []

    total_mass = 0.0
    weighted_com = np.zeros(3, dtype=np.float64)
    link_masses: dict[str, float] = {}

    for name, link_elem in links.items():
        for mesh_elem in link_elem.findall(".//mesh"):
            filename = mesh_elem.attrib.get("filename", "")
            if filename.startswith("package://"):
                missing_meshes.append(f"{name}: unresolved ROS URI '{filename}'")
            else:
                mesh_path = (urdf_dir / filename).resolve()
                if not mesh_path.is_file():
                    missing_meshes.append(f"{name}: missing mesh '{filename}' ({mesh_path})")

        mass, com_local, errs = _validate_inertia(name, link_elem.find("inertial"))
        inertia_errors.extend(errs)
        link_masses[name] = mass
        if mass > 0.0:
            tf = link_transforms[name]
            com_root = tf[:3, :3] @ com_local + tf[:3, 3]
            total_mass += mass
            weighted_com += mass * com_root

    composite_com = weighted_com / total_mass if total_mass > 0.0 else np.zeros(3, dtype=np.float64)

    # Wheel geometry and joint axis inspection
    wheel_radius: float | None = None
    wheel_width: float | None = None
    wheel_centers: dict[str, np.ndarray] = {}
    wheel_axes_in_root: dict[str, np.ndarray] = {}

    for j in joints:
        j_name = j.attrib["name"]
        j_type = j.attrib.get("type", "")
        child = j.find("child").attrib["link"]
        if j_type == "continuous":
            limit_elem = j.find("limit")
            if limit_elem is not None:
                effort = float(limit_elem.attrib.get("effort", 0.0))
                vel = float(limit_elem.attrib.get("velocity", 0.0))
                if effort == 0.0 or vel == 0.0:
                    warnings.append(
                        f"Joint '{j_name}' has <limit effort='{effort}' velocity='{vel}'/>; "
                        "Isaac Lab actuator config must supply explicit effort/velocity limits."
                    )
            axis_elem = j.find("axis")
            axis_local = _parse_vec(axis_elem.attrib.get("xyz") if axis_elem is not None else "1 0 0")
            axis_local = axis_local / np.linalg.norm(axis_local)
            child_tf = link_transforms[child]
            wheel_axes_in_root[j_name] = child_tf[:3, :3] @ axis_local

            # Wheel collision cylinder center in root frame
            cyl = links[child].find("./collision/geometry/cylinder")
            if cyl is not None:
                wheel_radius = float(cyl.attrib["radius"])
                wheel_width = float(cyl.attrib["length"])
                col_tf = _origin_to_transform(links[child].find("./collision/origin"))
                wheel_centers[child] = (child_tf @ col_tf)[:3, 3]
            else:
                wheel_centers[child] = child_tf[:3, 3]

    if len(wheel_centers) == 2:
        pts = list(wheel_centers.values())
        axle_midpoint = 0.5 * (pts[0] + pts[1])
        track_width = float(np.linalg.norm(pts[0] - pts[1]))
    else:
        axle_midpoint = np.zeros(3, dtype=np.float64)
        track_width = None

    com_rel_axle = composite_com - axle_midpoint

    summary = VerificationSummary(
        root_link=root_link,
        total_mass_kg=total_mass,
        composite_com_root_m=composite_com,
        axle_midpoint_root_m=axle_midpoint,
        com_rel_axle_m=com_rel_axle,
        wheel_radius_m=wheel_radius,
        wheel_width_m=wheel_width,
        track_width_m=track_width,
        wheel_axes_in_root=wheel_axes_in_root,
        missing_meshes=missing_meshes,
        inertia_errors=inertia_errors,
        warnings=warnings,
    )

    if verbose:
        print(f"URDF: {urdf_path}")
        print(f"Root link: {root_link}")
        print("Link masses (kg):")
        for name, m in link_masses.items():
            print(f"  - {name}: {m:.4f}")
        print(f"Total unloaded mass: {total_mass:.4f} kg")
        print(
            "Composite CoM in root frame (m): "
            f"[{composite_com[0]:+.6f}, {composite_com[1]:+.6f}, {composite_com[2]:+.6f}]"
        )
        print(
            "Wheel axle midpoint in root frame (m): "
            f"[{axle_midpoint[0]:+.6f}, {axle_midpoint[1]:+.6f}, {axle_midpoint[2]:+.6f}]"
        )
        print(
            "Composite CoM relative to wheel axle (mm): "
            f"dx={com_rel_axle[0]*1000:+.2f}, dy={com_rel_axle[1]*1000:+.2f}, dz={com_rel_axle[2]*1000:+.2f}"
        )
        if wheel_radius is not None and wheel_width is not None:
            print(f"Wheel collision cylinder: radius={wheel_radius:.4f} m, width={wheel_width:.4f} m")
        if track_width is not None:
            print(f"Wheel track width (center-to-center): {track_width:.4f} m")
        print("Continuous wheel joint axes in root frame:")
        for j_name, axis in wheel_axes_in_root.items():
            print(f"  - {j_name}: [{axis[0]:+.4f}, {axis[1]:+.4f}, {axis[2]:+.4f}]")
        for w in warnings:
            print(f"WARNING: {w}")
        for err in missing_meshes + inertia_errors:
            print(f"ERROR: {err}", file=sys.stderr)

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF_PATH, help="Path to URDF file")
    args = parser.parse_args()

    summary = verify_urdf(args.urdf, verbose=True)
    if summary.missing_meshes or summary.inertia_errors:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
