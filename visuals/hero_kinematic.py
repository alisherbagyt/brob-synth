"""Hero kinematic distribution figure."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter

from brob.data.splits import load_b_rare, load_bin_spec

from .data import load_manifest
from .paths import figures_dir, repo_root
from .style import apply_axis_style, figure_size, get_palette, mpl_style, save_figure


@dataclass(frozen=True)
class HeroConfig:
    manifest_path: Path
    theme: str = "light"
    layout: str = "double"
    bins_smooth_sigma: float = 1.0
    density_levels: int = 6


def _edge_case_region() -> dict[str, float]:
    import yaml

    cfg_path = repo_root() / "configs" / "eval.yaml"
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg.get("edge_case_region", {})


def _bin_rect(bin_id: int, vx_edges: np.ndarray, om_edges: np.ndarray, n_om: int) -> Rectangle:
    ix = bin_id // n_om
    iy = bin_id % n_om
    x0 = vx_edges[ix]
    x1 = vx_edges[ix + 1]
    y0 = om_edges[iy]
    y1 = om_edges[iy + 1]
    return Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False)


def generate(cfg: HeroConfig) -> list[str]:
    df = load_manifest(cfg.manifest_path)
    vx = df["vx"].to_numpy(dtype=np.float32)
    om = df["omega"].to_numpy(dtype=np.float32)

    spec = load_bin_spec()
    vx_edges = spec.vx_edges
    om_edges = spec.omega_edges

    hist, _, _ = np.histogram2d(vx, om, bins=(vx_edges, om_edges))
    hist = gaussian_filter(hist, sigma=cfg.bins_smooth_sigma)

    with mpl_style(theme=cfg.theme):
        fig, ax = plt.subplots(figsize=figure_size(cfg.layout, height_ratio=0.58))
        palette = get_palette(cfg.theme)

        mesh = ax.pcolormesh(vx_edges, om_edges, hist.T, shading="auto", cmap="viridis")
        cbar = fig.colorbar(mesh, ax=ax, fraction=0.045, pad=0.02)
        cbar.set_label("Density (smoothed counts)")

        levels = np.linspace(hist.min(), hist.max(), cfg.density_levels + 2)[1:-1]
        ax.contour(
            (vx_edges[:-1] + vx_edges[1:]) * 0.5,
            (om_edges[:-1] + om_edges[1:]) * 0.5,
            hist.T,
            levels=levels,
            colors=palette.fg,
            linewidths=0.7,
            alpha=0.65,
        )

        for x in vx_edges:
            ax.axvline(x, color=palette.grid, linewidth=0.6)
        for y in om_edges:
            ax.axhline(y, color=palette.grid, linewidth=0.6)

        b_rare = load_b_rare()
        for bid in b_rare:
            rect = _bin_rect(bid, vx_edges, om_edges, spec.n_bins_omega)
            rect.set_edgecolor(palette.accent3)
            rect.set_linewidth(1.2)
            ax.add_patch(rect)

        edge = _edge_case_region()
        if edge:
            ax.add_patch(
                Rectangle(
                    (edge.get("vx_min", 0.0), -edge.get("abs_omega_min", 0.0)),
                    spec.vx_max - edge.get("vx_min", 0.0),
                    2.0 * edge.get("abs_omega_min", 0.0),
                    fill=False,
                    edgecolor=palette.danger,
                    linewidth=1.4,
                    linestyle="--",
                )
            )

        ax.annotate(
            "High-speed",
            xy=(3.4, 0.05),
            xytext=(2.6, 0.7),
            arrowprops=dict(arrowstyle="-", color=palette.fg),
            color=palette.fg,
        )
        ax.annotate(
            "Turning",
            xy=(0.2, 1.1),
            xytext=(-0.8, 1.25),
            arrowprops=dict(arrowstyle="-", color=palette.fg),
            color=palette.fg,
        )
        ax.annotate(
            "Edge-case diagonal",
            xy=(2.5, 0.5),
            xytext=(1.2, 1.1),
            arrowprops=dict(arrowstyle="-", color=palette.fg),
            color=palette.fg,
        )

        ax.set_xlabel("Linear velocity vx (m/s)")
        ax.set_ylabel("Angular velocity ω (rad/s)")
        ax.set_xlim(spec.vx_min, spec.vx_max)
        ax.set_ylim(spec.omega_min, spec.omega_max)
        ax.set_title("Kinematic distribution with B_rare bins")
        apply_axis_style(ax, theme=cfg.theme)

        out_base = figures_dir() / "hero_kinematic_distribution"
        return save_figure(fig, str(out_base))


def main() -> None:
    cfg = HeroConfig(manifest_path=repo_root() / "data" / "processed" / "manifest.csv")
    outputs = generate(cfg)
    print("wrote:", ", ".join(outputs))


if __name__ == "__main__":
    main()

