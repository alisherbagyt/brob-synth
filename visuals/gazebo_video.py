"""Gazebo/ROS visualization pipeline for rollout videos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from visuals.paths import figures_dir  # type: ignore
else:
    from .paths import figures_dir


@dataclass(frozen=True)
class VideoConfig:
    width: int = 1280
    height: int = 720
    hud_height: int = 180
    fps: int = 30


def render_telemetry_hud(csv_path: Path, cfg: VideoConfig, out_path: Path) -> Path:
    df = pd.read_csv(csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, cfg.fps, (cfg.width, cfg.hud_height))

    for _, row in df.iterrows():
        frame = np.zeros((cfg.hud_height, cfg.width, 3), dtype=np.uint8)
        txt = (
            f"t={row.get('t', 0):.2f}s  vx={row.get('vx', 0):+.2f}  "
            f"omega={row.get('omega', 0):+.2f}  "
            f"vx_pred={row.get('vx_pred', 0):+.2f}  omega_pred={row.get('omega_pred', 0):+.2f}"
        )
        cv2.putText(frame, txt, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 230), 2)
        writer.write(frame)
    writer.release()
    return out_path


def compose_video(left_video: Path, right_video: Path, hud_video: Path, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(left_video),
        "-i", str(right_video),
        "-i", str(hud_video),
        "-filter_complex",
        "[0:v][1:v]hstack=inputs=2[top];[top][2:v]vstack=inputs=2[v]",
        "-map", "[v]",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return out_path


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Compose Gazebo + LiDAR + telemetry video")
    p.add_argument("--left", required=True, help="Gazebo camera MP4")
    p.add_argument("--right", required=True, help="LiDAR range image MP4")
    p.add_argument("--telemetry", required=True, help="Telemetry CSV")
    p.add_argument("--out", default=str(figures_dir() / "videos" / "rollout.mp4"))
    args = p.parse_args()

    cfg = VideoConfig()
    hud_path = figures_dir() / "videos" / "telemetry_hud.mp4"
    render_telemetry_hud(Path(args.telemetry), cfg, hud_path)
    compose_video(Path(args.left), Path(args.right), hud_path, Path(args.out))
    print(f"wrote: {args.out}")


if __name__ == "__main__":
    main()

