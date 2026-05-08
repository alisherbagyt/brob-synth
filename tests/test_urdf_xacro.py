"""Phase-6 (MASTER_PLAN section 12.1) URDF / xacro parse + FOV-substitution
sanity tests.

These tests render the two TWIP xacros the way `sim.launch.py` would, then:
    - parse the resulting XML and confirm well-formedness;
    - confirm the LiDAR <vertical><min_angle>/<max_angle> reflect the FOV
      pulled from configs/data.yaml (R-D4 mitigation in MASTER_PLAN section 15);
    - confirm the LiDAR <horizontal><samples> and <vertical><samples> are
      64 x 1024 (the locked image grid from configs/data.yaml H/W);
    - confirm both core links exist (body, left_wheel, right_wheel,
      lidar_link, imu_link).

If `xacro` (or its Python module fallback) is not on PATH, the tests SKIP --
this is the case on Windows-only environments where ROS isn't installed. The
diploma's pytest runs from WSL where xacro IS available.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest
import yaml


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
URDF_DIR = os.path.join(REPO_ROOT, "ros_ws", "src", "brob_robot", "urdf")
DATA_YAML = os.path.join(REPO_ROOT, "configs", "data.yaml")


def _xacro_available() -> bool:
    if shutil.which("xacro"):
        return True
    try:
        out = subprocess.run([sys.executable, "-c", "import xacro"],
                             capture_output=True, timeout=5)
        return out.returncode == 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _xacro_available(),
    reason="`xacro` (Python module or CLI) not installed; ROS-only test"
)


def _read_data_cfg() -> dict:
    if not os.path.isfile(DATA_YAML):
        pytest.skip(f"missing {DATA_YAML}")
    with open(DATA_YAML, "r") as f:
        return yaml.safe_load(f) or {}


def _render_xacro(path: str, args: list[str]) -> str:
    if shutil.which("xacro"):
        cmd = ["xacro", path, *args]
    else:
        cmd = [sys.executable, "-m", "xacro", path, *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"xacro failed: {proc.stderr}")
    return proc.stdout


def _xacro_args_from_data(cfg: dict) -> list[str]:
    return [
        f"fov_up_deg:={float(cfg['fov_up_deg'])}",
        f"fov_down_deg:={float(cfg['fov_down_deg'])}",
        f"lidar_h:={int(cfg.get('H', 64))}",
        f"lidar_w:={int(cfg.get('W', 1024))}",
        f"lidar_min_range:={float(cfg.get('min_range', 0.1))}",
        f"lidar_max_range:={float(cfg.get('max_range', 50.0))}",
    ]


@pytest.mark.parametrize("variant", ["twip", "twip_stabilized"])
def test_xacro_renders_valid_xml(variant: str):
    cfg = _read_data_cfg()
    xacro_path = os.path.join(URDF_DIR, f"{variant}.xacro")
    assert os.path.isfile(xacro_path), f"missing {xacro_path}"

    text = _render_xacro(xacro_path, _xacro_args_from_data(cfg))
    root = ET.fromstring(text)
    assert root.tag == "robot"
    # required links
    link_names = {link.attrib.get("name") for link in root.findall("link")}
    for required in ("base_link", "body", "left_wheel", "right_wheel",
                     "lidar_link", "imu_link", "lidar_mast"):
        assert required in link_names, f"{variant}: missing link {required}; saw {link_names}"


@pytest.mark.parametrize("variant", ["twip", "twip_stabilized"])
def test_lidar_fov_matches_configs_data_yaml(variant: str):
    cfg = _read_data_cfg()
    expected_up = math.radians(float(cfg["fov_up_deg"]))
    expected_dn = math.radians(float(cfg["fov_down_deg"]))
    expected_h  = int(cfg.get("H", 64))
    expected_w  = int(cfg.get("W", 1024))

    text = _render_xacro(os.path.join(URDF_DIR, f"{variant}.xacro"),
                         _xacro_args_from_data(cfg))
    root = ET.fromstring(text)

    vert = None
    horiz = None
    for sensor in root.iter("sensor"):
        if sensor.attrib.get("type") == "ray":
            scan = sensor.find(".//scan")
            if scan is not None:
                vert = scan.find("vertical")
                horiz = scan.find("horizontal")
                break
    assert vert is not None and horiz is not None, "no <ray> sensor found in URDF"

    v_min = float(vert.find("min_angle").text)
    v_max = float(vert.find("max_angle").text)
    h_n   = int(horiz.find("samples").text)
    v_n   = int(vert.find("samples").text)

    assert math.isclose(v_min, expected_dn, abs_tol=1e-4), \
        f"{variant}: vertical min_angle {v_min} rad != expected {expected_dn} rad"
    assert math.isclose(v_max, expected_up, abs_tol=1e-4), \
        f"{variant}: vertical max_angle {v_max} rad != expected {expected_up} rad"
    assert h_n == expected_w, f"{variant}: horizontal samples {h_n} != W {expected_w}"
    assert v_n == expected_h, f"{variant}: vertical samples {v_n} != H {expected_h}"


@pytest.mark.parametrize("variant,plugin_filename", [
    ("twip",            "libgazebo_ros_diff_drive.so"),
    ("twip_stabilized", "libgazebo_ros_planar_move.so"),
])
def test_drive_plugin_per_variant(variant: str, plugin_filename: str):
    """Full-physics uses diff-drive; stabilized uses planar_move."""
    cfg = _read_data_cfg()
    text = _render_xacro(os.path.join(URDF_DIR, f"{variant}.xacro"),
                         _xacro_args_from_data(cfg))
    root = ET.fromstring(text)
    found = False
    for plugin in root.iter("plugin"):
        if plugin.attrib.get("filename") == plugin_filename:
            found = True
            break
    assert found, f"{variant}: expected plugin {plugin_filename} not found"


@pytest.mark.parametrize("variant", ["twip", "twip_stabilized"])
def test_lidar_plugin_publishes_pointcloud2(variant: str):
    cfg = _read_data_cfg()
    text = _render_xacro(os.path.join(URDF_DIR, f"{variant}.xacro"),
                         _xacro_args_from_data(cfg))
    root = ET.fromstring(text)
    output_types = []
    for plugin in root.iter("plugin"):
        if plugin.attrib.get("filename") == "libgazebo_ros_ray_sensor.so":
            ot = plugin.find("output_type")
            if ot is not None:
                output_types.append(ot.text.strip())
    assert "sensor_msgs/PointCloud2" in output_types, \
        f"{variant}: LiDAR ray plugin must emit PointCloud2; saw {output_types}"
