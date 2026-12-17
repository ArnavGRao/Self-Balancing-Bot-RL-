#!/usr/bin/env python3
"""Generate Gazebo Harmonic SDF model from verified URDF with meshes, IMU, and wheel force plugins."""

from __future__ import annotations

import argparse
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URDF = PROJECT_ROOT / "assets" / "urdf" / "self_balancing_bot.urdf"
DEFAULT_OUTPUT = PROJECT_ROOT / "gazebo_sim" / "self_balancing_bot.sdf"

LEFT_WHEEL_LINK = "l_Left_Wheel001"
RIGHT_WHEEL_LINK = "l_Right_Wheel001"
CHASSIS_LINK = "l_Chassis001"
LEFT_WHEEL_JOINT = "l_Left_Motor001__to__l_Left_Wheel001"
RIGHT_WHEEL_JOINT = "l_Right_Motor001__to__l_Right_Wheel001"
GZ_LEFT_WHEEL_JOINT = "left_wheel_joint"
GZ_RIGHT_WHEEL_JOINT = "right_wheel_joint"


def build_gazebo_sdf(
    urdf_path: Path = DEFAULT_URDF,
    output_path: Path = DEFAULT_OUTPUT,
) -> Path:
    urdf_path = urdf_path.resolve()
    output_path = output_path.resolve()
    meshes_dir = (urdf_path.parent / "meshes").resolve()

    proc = subprocess.run(
        ["gz", "sdf", "-p", str(urdf_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    sdf_root = ET.fromstring(proc.stdout)
    model = sdf_root.find("model")
    if model is None:
        raise RuntimeError("No <model> element produced by `gz sdf -p`")

    # Resolve relative meshes/*.dae to file:// URIs so Gazebo loads all 14 CAD meshes
    for uri_elem in model.findall(".//mesh/uri"):
        if uri_elem.text and uri_elem.text.startswith("meshes/"):
            rel_name = uri_elem.text[len("meshes/") :]
            mesh_file = (meshes_dir / rel_name).resolve()
            if not mesh_file.is_file():
                raise FileNotFoundError(f"Missing mesh referenced in URDF: {mesh_file}")
            uri_elem.text = f"file://{mesh_file}"

    # Add wheel surface friction on both wheel links
    for link in model.findall("link"):
        link_name = link.attrib.get("name", "")
        if link_name in (LEFT_WHEEL_LINK, RIGHT_WHEEL_LINK):
            for col in link.findall("collision"):
                surface = col.find("surface")
                if surface is None:
                    surface = ET.SubElement(col, "surface")
                friction = surface.find("friction")
                if friction is None:
                    friction = ET.SubElement(surface, "friction")
                ode = friction.find("ode")
                if ode is None:
                    ode = ET.SubElement(friction, "ode")
                for tag, val in (("mu", "1.0"), ("mu2", "0.8")):
                    el = ode.find(tag)
                    if el is None:
                        el = ET.SubElement(ode, tag)
                    el.text = val

        # Attach 100 Hz Gazebo IMU sensor to chassis at URDF imu_joint pose
        if link_name == CHASSIS_LINK:
            sensor = ET.SubElement(link, "sensor", {"name": "imu_sensor", "type": "imu"})
            ET.SubElement(sensor, "pose").text = "0.014 0.093 0.012 0 0 0"
            ET.SubElement(sensor, "always_on").text = "1"
            ET.SubElement(sensor, "update_rate").text = "100"
            ET.SubElement(sensor, "visualize").text = "true"
            ET.SubElement(sensor, "topic").text = "/imu"

    # Rename wheel joints (and any relative_to references) in SDF to avoid double underscores ('__')
    # which ROS 2 rcl rejects in topic names
    joint_rename = {
        LEFT_WHEEL_JOINT: GZ_LEFT_WHEEL_JOINT,
        RIGHT_WHEEL_JOINT: GZ_RIGHT_WHEEL_JOINT,
    }
    for elem in model.iter():
        if elem.tag == "joint" and elem.attrib.get("name", "") in joint_rename:
            elem.attrib["name"] = joint_rename[elem.attrib["name"]]
            for tag, val in (("effort", "1.0"), ("velocity", "50.0")):
                lim = elem.find(f"./axis/limit/{tag}")
                if lim is not None:
                    lim.text = val
        rel = elem.attrib.get("relative_to")
        if rel in joint_rename:
            elem.attrib["relative_to"] = joint_rename[rel]

    # Publish joint states for both wheel joints
    jsp = ET.SubElement(
        model,
        "plugin",
        {
            "filename": "gz-sim-joint-state-publisher-system",
            "name": "gz::sim::systems::JointStatePublisher",
        },
    )
    ET.SubElement(jsp, "topic").text = "/joint_states"
    ET.SubElement(jsp, "joint_name").text = GZ_LEFT_WHEEL_JOINT
    ET.SubElement(jsp, "joint_name").text = GZ_RIGHT_WHEEL_JOINT

    # ApplyJointForce plugins for left and right wheels
    for joint_name in (GZ_LEFT_WHEEL_JOINT, GZ_RIGHT_WHEEL_JOINT):
        ajf = ET.SubElement(
            model,
            "plugin",
            {
                "filename": "gz-sim-apply-joint-force-system",
                "name": "gz::sim::systems::ApplyJointForce",
            },
        )
        ET.SubElement(ajf, "joint_name").text = joint_name

    ET.indent(sdf_root, space="  ")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(ET.tostring(sdf_root, encoding="unicode") + "\n", encoding="utf-8")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    out = build_gazebo_sdf(args.urdf, args.output)
    print(f"Generated Gazebo SDF: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
