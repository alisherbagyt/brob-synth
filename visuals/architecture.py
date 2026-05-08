"""Programmatic architecture diagrams for the thesis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from .paths import figures_dir
from .style import figure_size, get_palette, mpl_style, save_figure


@dataclass(frozen=True)
class DiagramConfig:
    theme: str = "light"


def _box(ax, xy, text, width=1.8, height=0.6, color="#E5E7EB") -> None:
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=1.0,
        facecolor=color,
        edgecolor="#374151",
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=9)


def _arrow(ax, start, end) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(arrowstyle="->", lw=1.2, color="#374151"),
    )


def gan_architecture(cfg: DiagramConfig) -> list[str]:
    with mpl_style(theme=cfg.theme):
        fig, ax = plt.subplots(figsize=figure_size("double", height_ratio=0.35))
        palette = get_palette(cfg.theme)

        _box(ax, (0.0, 0.2), "Range Image", color=palette.panel)
        _box(ax, (2.2, 0.2), "Encoder", color=palette.accent2)
        _box(ax, (4.4, 0.2), "Latent z", color=palette.panel)
        _box(ax, (6.6, 0.2), "Decoder", color=palette.accent)
        _box(ax, (8.8, 0.2), "Synth Range", color=palette.panel)

        _box(ax, (6.6, -0.6), "Critic", color=palette.accent3)
        _arrow(ax, (1.8, 0.5), (2.2, 0.5))
        _arrow(ax, (4.0, 0.5), (4.4, 0.5))
        _arrow(ax, (6.2, 0.5), (6.6, 0.5))
        _arrow(ax, (8.4, 0.5), (8.8, 0.5))
        _arrow(ax, (7.5, 0.2), (7.5, -0.1))
        _arrow(ax, (7.5, -0.1), (7.5, -0.6))

        ax.set_xlim(-0.2, 10.8)
        ax.set_ylim(-1.0, 1.2)
        ax.axis("off")

        out_base = figures_dir() / "architecture_gan"
        return save_figure(fig, str(out_base))


def policy_architecture(cfg: DiagramConfig) -> list[str]:
    with mpl_style(theme=cfg.theme):
        fig, ax = plt.subplots(figsize=figure_size("double", height_ratio=0.35))
        palette = get_palette(cfg.theme)

        _box(ax, (0.0, 0.2), "Range Image", color=palette.panel)
        _box(ax, (2.4, 0.2), "Small CNN", color=palette.accent)
        _box(ax, (4.8, 0.2), "Policy Head", color=palette.accent2)
        _box(ax, (7.2, 0.2), "(vx, ω)", color=palette.panel)

        _arrow(ax, (1.8, 0.5), (2.4, 0.5))
        _arrow(ax, (4.2, 0.5), (4.8, 0.5))
        _arrow(ax, (6.6, 0.5), (7.2, 0.5))

        ax.set_xlim(-0.2, 8.8)
        ax.set_ylim(-0.2, 1.2)
        ax.axis("off")

        out_base = figures_dir() / "architecture_policy"
        return save_figure(fig, str(out_base))


def system_pipeline(cfg: DiagramConfig) -> list[str]:
    with mpl_style(theme=cfg.theme):
        fig, ax = plt.subplots(figsize=figure_size("double", height_ratio=0.4))
        palette = get_palette(cfg.theme)

        _box(ax, (0.0, 0.2), "LiDAR Cloud", color=palette.panel)
        _box(ax, (2.2, 0.2), "Projection", color=palette.accent2)
        _box(ax, (4.4, 0.2), "Range Images", color=palette.panel)
        _box(ax, (6.6, 0.2), "CVAE-WGAN", color=palette.accent)
        _box(ax, (8.8, 0.2), "Synthetic", color=palette.panel)
        _box(ax, (11.0, 0.2), "Policy", color=palette.accent3)

        for x in [1.8, 4.0, 6.2, 8.4, 10.6]:
            _arrow(ax, (x, 0.5), (x + 0.4, 0.5))

        ax.set_xlim(-0.2, 13.0)
        ax.set_ylim(-0.2, 1.2)
        ax.axis("off")

        out_base = figures_dir() / "architecture_pipeline"
        return save_figure(fig, str(out_base))


def ros_pipeline(cfg: DiagramConfig) -> list[str]:
    with mpl_style(theme=cfg.theme):
        fig, ax = plt.subplots(figsize=figure_size("double", height_ratio=0.4))
        palette = get_palette(cfg.theme)

        _box(ax, (0.0, 0.2), "Gazebo", color=palette.panel)
        _box(ax, (2.2, 0.2), "ROS2", color=palette.accent2)
        _box(ax, (4.4, 0.2), "Policy Node", color=palette.accent)
        _box(ax, (6.6, 0.2), "Actuation", color=palette.accent3)
        _box(ax, (8.8, 0.2), "Robot", color=palette.panel)

        for x in [1.8, 4.0, 6.2, 8.4]:
            _arrow(ax, (x, 0.5), (x + 0.4, 0.5))

        ax.set_xlim(-0.2, 10.8)
        ax.set_ylim(-0.2, 1.2)
        ax.axis("off")

        out_base = figures_dir() / "architecture_ros"
        return save_figure(fig, str(out_base))


def generate_all(cfg: DiagramConfig) -> list[str]:
    outputs: list[str] = []
    outputs.extend(gan_architecture(cfg))
    outputs.extend(policy_architecture(cfg))
    outputs.extend(system_pipeline(cfg))
    outputs.extend(ros_pipeline(cfg))
    return outputs


def main() -> None:
    outputs = generate_all(DiagramConfig())
    print("wrote:", ", ".join(outputs))


if __name__ == "__main__":
    main()

