#!/usr/bin/env python3
"""Phase-6 helper: render the TWIP xacro to a flat URDF on disk.

Reads `configs/data.yaml` for the LiDAR FOV + grid, invokes `xacro` (or its
Python module fallback), and writes:

    <out_dir>/twip.urdf
    <out_dir>/twip_stabilized.urdf

This is exactly the substitution that `sim.launch.py` does at launch time;
the script exists so the user can:
    - inspect the rendered URDF before launching ROS,
    - hand the URDF to non-ROS tools (rviz_lite, urdf_check),
    - sanity-check that an audit-locked FOV change made it into the LiDAR.

Usage:
    python scripts/11_render_urdf.py
    python scripts/11_render_urdf.py --out /tmp/brob_urdf
    python scripts/11_render_urdf.py --variant twip
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
URDF_DIR = os.path.join(REPO_ROOT, "ros_ws", "src", "brob_robot", "urdf")
DATA_YAML = os.path.join(REPO_ROOT, "configs", "data.yaml")


def _read_fov() -> dict[str, object]:
    with open(DATA_YAML, "r") as f:
        cfg = yaml.safe_load(f) or {}
    return {
        "fov_up_deg": float(cfg["fov_up_deg"]),
        "fov_down_deg": float(cfg["fov_down_deg"]),
        "lidar_h": int(cfg.get("H", 64)),
        "lidar_w": int(cfg.get("W", 1024)),
        "lidar_min_range": float(cfg.get("min_range", 0.1)),
        "lidar_max_range": float(cfg.get("max_range", 50.0)),
    }


def _xacro_args(fov: dict[str, object]) -> list[str]:
    return [
        f"fov_up_deg:={fov['fov_up_deg']}",
        f"fov_down_deg:={fov['fov_down_deg']}",
        f"lidar_h:={fov['lidar_h']}",
        f"lidar_w:={fov['lidar_w']}",
        f"lidar_min_range:={fov['lidar_min_range']}",
        f"lidar_max_range:={fov['lidar_max_range']}",
    ]


def _render(variant: str, out_dir: str, fov: dict[str, object]) -> str:
    src = os.path.join(URDF_DIR, f"{variant}.xacro")
    if not os.path.isfile(src):
        raise FileNotFoundError(src)
    dst = os.path.join(out_dir, f"{variant}.urdf")

    args = _xacro_args(fov)
    if shutil.which("xacro") is not None:
        cmd = ["xacro", src, *args]
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        text = proc.stdout
    else:
        # Fallback: python -m xacro
        try:
            cmd = [sys.executable, "-m", "xacro", src, *args]
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            text = proc.stdout
        except Exception as e:  # pragma: no cover -- environmental
            raise RuntimeError(
                "neither `xacro` nor `python -m xacro` worked; install ROS 2 + xacro "
                f"(in WSL: `sudo apt install ros-humble-xacro`). Original error: {e}"
            ) from e

    os.makedirs(out_dir, exist_ok=True)
    with open(dst, "w") as f:
        f.write(text)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "results", "urdf"),
                    help="output directory (default: results/urdf/)")
    ap.add_argument("--variant", choices=["twip", "twip_stabilized", "both"], default="both")
    args = ap.parse_args()

    fov = _read_fov()
    print(
        f"FOV from {DATA_YAML}: up={fov['fov_up_deg']} deg, down={fov['fov_down_deg']} deg, "
        f"H={fov['lidar_h']}, W={fov['lidar_w']}"
    )

    variants = ["twip", "twip_stabilized"] if args.variant == "both" else [args.variant]
    for v in variants:
        path = _render(v, args.out, fov)
        n_lines = sum(1 for _ in open(path))
        print(f"wrote {path}  ({n_lines} lines)")


if __name__ == "__main__":
    main()
