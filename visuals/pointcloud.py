"""Point cloud rendering helpers using Open3D."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import open3d as o3d
from tqdm import tqdm

from brob.data.projection import back_project_from_config

from .data import load_range_image, sample_rows
from .paths import figures_dir


@dataclass(frozen=True)
class RenderConfig:
    theme: str = "dark"
    width: int = 1280
    height: int = 720
    point_size: float = 2.0
    turntable_frames: int = 120


def _color_by_depth(points: np.ndarray) -> np.ndarray:
    z = points[:, 2]
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-6)
    colors = np.stack([
        0.15 + 0.65 * z_norm,
        0.4 + 0.5 * (1.0 - z_norm),
        0.85 * (1.0 - z_norm),
    ], axis=1)
    return np.clip(colors, 0.0, 1.0)


def _make_renderer(cfg: RenderConfig) -> o3d.visualization.rendering.OffscreenRenderer:
    renderer = o3d.visualization.rendering.OffscreenRenderer(cfg.width, cfg.height)
    if cfg.theme == "dark":
        renderer.scene.set_background([0.04, 0.05, 0.07, 1.0])
    else:
        renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])
    renderer.scene.scene.set_sun_light([1.0, 1.0, -1.0], [1.0, 1.0, 1.0], 75000)
    renderer.scene.scene.enable_sun_light(True)
    return renderer


def _render_single(points: np.ndarray, cfg: RenderConfig, eye: np.ndarray, look: np.ndarray) -> np.ndarray:
    renderer = _make_renderer(cfg)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    mat.point_size = float(cfg.point_size)

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.colors = o3d.utility.Vector3dVector(_color_by_depth(points))

    renderer.scene.add_geometry("pcd", pcd, mat)
    renderer.setup_camera(60.0, look, eye, [0.0, 0.0, 1.0])
    img = np.asarray(renderer.render_to_image())
    renderer.scene.remove_geometry("pcd")
    return img


def render_from_range(range_path: Path, cfg: RenderConfig, out_base: Path) -> list[str]:
    img = load_range_image(range_path, normalize=False)
    points = back_project_from_config(img)
    if points.size == 0:
        return []

    eye = np.array([8.0, -8.0, 4.0])
    look = np.array([0.0, 0.0, 0.0])
    frame = _render_single(points, cfg, eye=eye, look=look)

    out_png = out_base.with_suffix(".png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(out_png, frame)
    return [str(out_png)]


def render_turntable(range_path: Path, cfg: RenderConfig, out_video: Path) -> str | None:
    img = load_range_image(range_path, normalize=False)
    points = back_project_from_config(img)
    if points.size == 0:
        return None

    frames = []
    radius = 10.0
    look = np.array([0.0, 0.0, 0.0])
    for t in range(cfg.turntable_frames):
        angle = 2 * np.pi * (t / cfg.turntable_frames)
        eye = np.array([radius * np.cos(angle), radius * np.sin(angle), 4.0])
        frames.append(_render_single(points, cfg, eye=eye, look=look))

    out_video.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(out_video, frames, fps=30, codec="libx264", quality=8)
    return str(out_video)


def render_batch(manifest_path: Path, n: int = 6) -> list[str]:
    import pandas as pd

    df = pd.read_csv(manifest_path)
    df = sample_rows(df, n=n, seed=2)
    cfg = RenderConfig()
    outputs: list[str] = []
    for i, row in enumerate(tqdm(df.itertuples(index=False), total=len(df), desc="pointclouds")):
        out_base = figures_dir() / "pointclouds" / f"cloud_{i:02d}"
        outputs.extend(render_from_range(Path(row.range_path), cfg, out_base))
    return outputs
