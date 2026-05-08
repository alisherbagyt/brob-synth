"""Trajectory visualization (integrated from velocity logs)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from brob.data.splits import load_b_rare, load_bin_spec

from .paths import figures_dir, repo_root
from .style import apply_axis_style, figure_size, mpl_style, save_figure


@dataclass(frozen=True)
class TrajectoryConfig:
    manifest_path: Path
    theme: str = "light"
    background: Path | None = None
    n_traj: int = 4


def _load_dt() -> float:
    cfg_path = repo_root() / "configs" / "data.yaml"
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    return float(cfg.get("pose_dt", 0.1))


def _integrate(df: pd.DataFrame, dt: float) -> np.ndarray:
    x, y, heading = 0.0, 0.0, 0.0
    out = []
    for _, row in df.iterrows():
        vx = float(row["vx"])
        om = float(row["omega"])
        heading += om * dt
        x += vx * np.cos(heading) * dt
        y += vx * np.sin(heading) * dt
        out.append((x, y, vx, om, int(row["bin_id"])) )
    return np.array(out, dtype=np.float32)


def generate(cfg: TrajectoryConfig) -> list[str]:
    df = pd.read_csv(cfg.manifest_path)
    dt = _load_dt()
    b_rare = load_b_rare()

    groups = list(df.groupby(["env", "traj"]))[: cfg.n_traj]
    outputs: list[str] = []

    for i, ((env, traj), sub) in enumerate(groups):
        sub = sub.sort_values("frame_id")
        path = _integrate(sub, dt)
        if path.size == 0:
            continue

        x, y = path[:, 0], path[:, 1]
        speed = np.abs(path[:, 2])
        omega = np.abs(path[:, 3])
        rare = np.array([bid in b_rare for bid in path[:, 4]], dtype=np.float32)

        with mpl_style(theme=cfg.theme):
            fig, ax = plt.subplots(figsize=figure_size("double", height_ratio=0.55))
            if cfg.background and cfg.background.exists():
                img = plt.imread(cfg.background)
                ax.imshow(img, extent=[x.min(), x.max(), y.min(), y.max()], alpha=0.25)

            sc = ax.scatter(x, y, c=speed, s=8, cmap="viridis", alpha=0.85)
            fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02, label="Speed")
            ax.scatter(x[0], y[0], s=40, color="white", edgecolor="black", label="start")
            ax.scatter(x[-1], y[-1], s=40, color="black", label="end")

            ax.set_title(f"Trajectory {env}/{traj}")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.legend(loc="upper right")
            apply_axis_style(ax, theme=cfg.theme)

            out_base = figures_dir() / "trajectories" / f"traj_{i:02d}"
            outputs.extend(save_figure(fig, str(out_base)))

            plt.close(fig)

        with mpl_style(theme=cfg.theme):
            fig, ax = plt.subplots(figsize=figure_size("double", height_ratio=0.55))
            sc = ax.scatter(x, y, c=omega, s=8, cmap="magma", alpha=0.85)
            fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02, label="|ω|")
            ax.set_title(f"Trajectory {env}/{traj} colored by |ω|")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            apply_axis_style(ax, theme=cfg.theme)

            out_base = figures_dir() / "trajectories" / f"traj_{i:02d}_omega"
            outputs.extend(save_figure(fig, str(out_base)))
            plt.close(fig)

        with mpl_style(theme=cfg.theme):
            fig, ax = plt.subplots(figsize=figure_size("double", height_ratio=0.55))
            ax.plot(x, y, color="#9CA3AF", lw=1.0)
            ax.scatter(x, y, c=rare, s=8, cmap="coolwarm", vmin=0, vmax=1)
            ax.set_title(f"Trajectory {env}/{traj} rare-bin occupancy")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            apply_axis_style(ax, theme=cfg.theme)

            out_base = figures_dir() / "trajectories" / f"traj_{i:02d}_rare"
            outputs.extend(save_figure(fig, str(out_base)))
            plt.close(fig)

    return outputs


def main() -> None:
    cfg = TrajectoryConfig(manifest_path=repo_root() / "data" / "processed" / "manifest.csv")
    outputs = generate(cfg)
    print("wrote:", ", ".join(outputs))


if __name__ == "__main__":
    main()

