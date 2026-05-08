"""Global visual style system for publication-grade figures."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


@dataclass(frozen=True)
class Palette:
    bg: str
    fg: str
    muted: str
    grid: str
    accent: str
    accent2: str
    accent3: str
    warning: str
    success: str
    danger: str
    panel: str


_PALETTES: dict[str, Palette] = {
    "light": Palette(
        bg="#FFFFFF",
        fg="#111827",
        muted="#6B7280",
        grid="#E5E7EB",
        accent="#2563EB",
        accent2="#10B981",
        accent3="#F59E0B",
        warning="#D97706",
        success="#059669",
        danger="#DC2626",
        panel="#F9FAFB",
    ),
    "dark": Palette(
        bg="#0B0F19",
        fg="#E5E7EB",
        muted="#9CA3AF",
        grid="#1F2937",
        accent="#60A5FA",
        accent2="#34D399",
        accent3="#FBBF24",
        warning="#F59E0B",
        success="#10B981",
        danger="#F87171",
        panel="#111827",
    ),
}


def get_palette(theme: str = "light") -> Palette:
    if theme not in _PALETTES:
        raise ValueError(f"unknown theme '{theme}', expected one of {sorted(_PALETTES)}")
    return _PALETTES[theme]


def set_style(theme: str = "light", font: str = "DejaVu Sans", context: str = "paper") -> dict:
    """Apply global Matplotlib style. Returns the rcParams dict used."""
    palette = get_palette(theme)
    base_font = 9.5 if context == "paper" else 10.5
    rc = {
        "font.family": font,
        "font.size": base_font,
        "axes.titlesize": base_font + 1.5,
        "axes.labelsize": base_font + 1.0,
        "xtick.labelsize": base_font - 0.5,
        "ytick.labelsize": base_font - 0.5,
        "axes.facecolor": palette.bg,
        "figure.facecolor": palette.bg,
        "savefig.facecolor": palette.bg,
        "text.color": palette.fg,
        "axes.labelcolor": palette.fg,
        "axes.edgecolor": palette.fg,
        "xtick.color": palette.muted,
        "ytick.color": palette.muted,
        "axes.grid": True,
        "grid.color": palette.grid,
        "grid.linewidth": 0.6,
        "grid.alpha": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.6,
        "legend.frameon": False,
        "legend.fontsize": base_font - 0.3,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
    mpl.rcParams.update(rc)
    return rc


@contextmanager
def mpl_style(theme: str = "light", font: str = "DejaVu Sans", context: str = "paper"):
    """Context manager to apply and restore style safely."""
    old_rc = mpl.rcParams.copy()
    set_style(theme=theme, font=font, context=context)
    try:
        yield
    finally:
        mpl.rcParams.update(old_rc)


def figure_size(layout: str = "single", height_ratio: float = 0.62) -> tuple[float, float]:
    """Return (width, height) in inches for common publication layouts."""
    widths = {
        "single": 3.4,
        "double": 7.0,
        "wide": 6.4,
        "full": 7.5,
    }
    width = widths.get(layout, widths["single"])
    return width, width * height_ratio


def range_colormap() -> LinearSegmentedColormap:
    """Custom colormap for range images with strong perceptual ordering."""
    return LinearSegmentedColormap.from_list(
        "brob_range",
        ["#0B0F19", "#1F4B99", "#2D8BD3", "#39C0BA", "#D6F7B4", "#FFF6B7"],
        N=256,
    )


def apply_axis_style(ax, theme: str = "light") -> None:
    palette = get_palette(theme)
    ax.set_facecolor(palette.bg)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(palette.fg)
    ax.tick_params(axis="both", colors=palette.muted)


def save_figure(
    fig: plt.Figure,
    path: str,
    dpi: int = 300,
    formats: Iterable[str] = ("png", "pdf", "svg"),
    tight: bool = True,
) -> list[str]:
    """Save a figure in multiple formats. Returns list of written paths."""
    import os

    base, _ = os.path.splitext(path)
    written: list[str] = []
    for fmt in formats:
        out = f"{base}.{fmt}"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight" if tight else None, pad_inches=0.02)
        written.append(out)
    return written

