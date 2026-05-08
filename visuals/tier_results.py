"""Tier-1 and Tier-2 result visualizations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from brob.data.splits import load_bin_spec

from .paths import figures_dir, repo_root
from .style import apply_axis_style, figure_size, get_palette, mpl_style, save_figure


@dataclass(frozen=True)
class TierConfig:
    theme: str = "light"
    tier1_brare: Path = repo_root() / "results" / "tier1_b_rare_aggregate.csv"
    tier1_per_bin: Path = repo_root() / "results" / "tier1_per_bin_summary.csv"
    tier1_per_frame: Path = repo_root() / "results" / "tier1_perframe.csv"
    tier2_summary: Path = repo_root() / "results" / "tier2_summary.csv"
    tier2_per_frame: Path = repo_root() / "results" / "tier2_per_frame_loss.csv"


def _significance(ax, x0: float, x1: float, y: float, text: str) -> None:
    ax.plot([x0, x0, x1, x1], [y, y + 0.01, y + 0.01, y], color="black", lw=1.0)
    ax.text((x0 + x1) / 2, y + 0.015, text, ha="center", va="bottom")


def plot_tier1_brare(cfg: TierConfig) -> list[str]:
    df = pd.read_csv(cfg.tier1_brare)
    with mpl_style(theme=cfg.theme):
        fig, ax = plt.subplots(figsize=figure_size("single", height_ratio=0.78))
        palette = get_palette(cfg.theme)

        x = np.arange(len(df))
        ax.bar(x, df["mean"], yerr=[df["mean"] - df["lo"], df["hi"] - df["mean"]],
               color=[palette.accent, palette.accent2, palette.accent3])
        ax.set_xticks(x, df["config"].str.replace("_", "+"))
        ax.set_ylabel("Loss (Smooth-L1)")
        ax.set_title("Tier-1: B_rare aggregate")
        apply_axis_style(ax, theme=cfg.theme)

        out_base = figures_dir() / "tier1_brare_aggregate"
        return save_figure(fig, str(out_base))


def plot_tier2_summary(cfg: TierConfig) -> list[str]:
    df = pd.read_csv(cfg.tier2_summary)
    with mpl_style(theme=cfg.theme):
        fig, ax = plt.subplots(figsize=figure_size("single", height_ratio=0.78))
        palette = get_palette(cfg.theme)

        x = np.arange(len(df))
        ax.errorbar(x, df["loss_mean"], yerr=[df["loss_mean"] - df["loss_lo"], df["loss_hi"] - df["loss_mean"]],
                    fmt="o", color=palette.accent, capsize=3)
        ax.set_xticks(x, df["config"].str.replace("_", "+"))
        ax.set_ylabel("Loss (Smooth-L1)")
        ax.set_title("Tier-2: cross-environment generalization")
        apply_axis_style(ax, theme=cfg.theme)

        out_base = figures_dir() / "tier2_summary"
        return save_figure(fig, str(out_base))


def plot_per_bin_heatmap(cfg: TierConfig) -> list[str]:
    df = pd.read_csv(cfg.tier1_per_bin)
    spec = load_bin_spec()
    grid = np.full((spec.n_bins_vx, spec.n_bins_omega), np.nan, dtype=np.float32)

    for _, row in df.iterrows():
        bid = int(row["bin_id"])
        ix = bid // spec.n_bins_omega
        iy = bid % spec.n_bins_omega
        grid[ix, iy] = float(row["loss_mean"])

    with mpl_style(theme=cfg.theme):
        fig, ax = plt.subplots(figsize=figure_size("double", height_ratio=0.52))
        im = ax.imshow(grid.T, origin="lower", aspect="auto", cmap="viridis")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Loss")
        ax.set_xlabel("vx bin")
        ax.set_ylabel("ω bin")
        ax.set_title("Tier-1 per-bin loss")
        apply_axis_style(ax, theme=cfg.theme)

        out_base = figures_dir() / "tier1_per_bin_heatmap"
        return save_figure(fig, str(out_base))


def plot_seed_consistency(cfg: TierConfig) -> list[str]:
    df = pd.read_csv(cfg.tier2_per_frame)
    with mpl_style(theme=cfg.theme):
        fig, ax = plt.subplots(figsize=figure_size("double", height_ratio=0.55))
        palette = get_palette(cfg.theme)

        for i, (seed, sub) in enumerate(df.groupby("seed")):
            ax.plot(sub["loss"].rolling(50).mean().to_numpy(),
                    label=f"seed {seed}",
                    alpha=0.7,
                    color=palette.accent if i == 0 else palette.muted)
        ax.set_xlabel("Frame index")
        ax.set_ylabel("Loss")
        ax.set_title("Tier-2 per-frame loss (rolling mean)")
        ax.legend(ncol=3)
        apply_axis_style(ax, theme=cfg.theme)

        out_base = figures_dir() / "tier2_seed_consistency"
        return save_figure(fig, str(out_base))


def plot_violin(cfg: TierConfig) -> list[str]:
    df1 = pd.read_csv(cfg.tier1_per_frame)
    df2 = pd.read_csv(cfg.tier2_per_frame)
    df1["tier"] = "Tier-1"
    df2["tier"] = "Tier-2"
    df = pd.concat([df1, df2], ignore_index=True)

    with mpl_style(theme=cfg.theme):
        fig, ax = plt.subplots(figsize=figure_size("double", height_ratio=0.55))
        palette = get_palette(cfg.theme)

        configs = list(df["config"].unique())
        positions = np.arange(len(configs))
        data = [df[df["config"] == c]["loss"].to_numpy() for c in configs]

        parts = ax.violinplot(data, positions=positions, showmeans=True, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor(palette.accent)
            pc.set_edgecolor(palette.fg)
            pc.set_alpha(0.6)

        ax.set_xticks(positions, [c.replace("_", "+") for c in configs])
        ax.set_ylabel("Loss")
        ax.set_title("Per-frame loss distribution (Tier-1 + Tier-2)")
        apply_axis_style(ax, theme=cfg.theme)

        out_base = figures_dir() / "tier_violin"
        return save_figure(fig, str(out_base))


def generate_all(cfg: TierConfig) -> list[str]:
    outputs: list[str] = []
    outputs.extend(plot_tier1_brare(cfg))
    outputs.extend(plot_tier2_summary(cfg))
    outputs.extend(plot_per_bin_heatmap(cfg))
    outputs.extend(plot_seed_consistency(cfg))
    outputs.extend(plot_violin(cfg))
    return outputs


def main() -> None:
    cfg = TierConfig()
    outputs = generate_all(cfg)
    print("wrote:", ", ".join(outputs))


if __name__ == "__main__":
    main()

