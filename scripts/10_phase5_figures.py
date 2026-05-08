"""Phase-5 figures (MASTER_PLAN section 11.4 + 14.2 figures 8-10).

Reads the CSV outputs of `scripts/09_eval_offline.py` and renders:

    results/figures/phase5_tier1_perbin_heatmap.png   <- 3-panel 12x12 heatmap
                                                         (one panel per config)
    results/figures/phase5_tier1_b_rare_bar.png       <- aggregate B_rare bar
                                                         with 95 % CI error bars
    results/figures/phase5_tier2_box.png              <- per-config Tier-2
                                                         per-frame loss boxplot
    results/figures/phase5_per_seed_curves.png        <- val/train curves
                                                         from each run's
                                                         history.json
    results/figures/phase5_b_rare_diff.png            <- diff(real+synth - real)
                                                         CI bar around zero

Run:
    python scripts/10_phase5_figures.py

The script is read-only on the model artefacts; it only writes PNGs. Safe
to re-run after changing the CSVs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from brob.data.splits import load_b_rare  # noqa: E402

mpl.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 130,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "legend.fontsize": 8,
})


CONFIG_ORDER = ["real", "synth", "real_plus_synth"]
CONFIG_LABEL = {
    "real": "policy_real",
    "synth": "policy_synth",
    "real_plus_synth": "policy_real+synth",
}
CONFIG_COLOR = {
    "real": "#4F81BD",          # blue
    "synth": "#C0504D",          # red
    "real_plus_synth": "#9BBB59" # green
}


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _build_perbin_heatmap_data(
    df_t1_summary: pd.DataFrame,
    n_vx: int, n_om: int,
) -> dict[str, np.ndarray]:
    """For each config: average over seeds at the per-bin level, returning a
    (n_vx, n_om) image. NaNs for bins absent from Tier-1.
    """
    out: dict[str, np.ndarray] = {}
    for cfg in CONFIG_ORDER:
        sub = df_t1_summary[df_t1_summary["config"] == cfg]
        grid = np.full((n_vx, n_om), np.nan, dtype=np.float64)
        for _, row in sub.iterrows():
            bid = int(row["bin_id"])
            iv, io_ = bid // n_om, bid % n_om
            if 0 <= iv < n_vx and 0 <= io_ < n_om:
                # Aggregate seeds by simple mean of the per-seed loss_mean.
                if math.isnan(grid[iv, io_]):
                    grid[iv, io_] = float(row["loss_mean"])
                else:
                    # online mean
                    cnt_key = f"_cnt_{iv}_{io_}"
                    pass
        # Re-compute with proper averaging in a second pass
        cnts = np.zeros((n_vx, n_om), dtype=np.int64)
        sums = np.zeros((n_vx, n_om), dtype=np.float64)
        for _, row in sub.iterrows():
            bid = int(row["bin_id"])
            iv, io_ = bid // n_om, bid % n_om
            sums[iv, io_] += float(row["loss_mean"])
            cnts[iv, io_] += 1
        with np.errstate(invalid="ignore"):
            grid = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)
        out[cfg] = grid
    return out


def fig_tier1_perbin_heatmap(
    df_t1_summary: pd.DataFrame,
    eval_cfg: dict[str, Any],
    output_path: str,
) -> None:
    n_vx = int(eval_cfg.get("n_bins_vx", 12))
    n_om = int(eval_cfg.get("n_bins_omega", 12))
    grids = _build_perbin_heatmap_data(df_t1_summary, n_vx, n_om)
    b_rare = set(int(b) for b in eval_cfg.get("b_rare_bin_ids", []))

    # Shared color scale across the three panels for fair visual comparison.
    valid = []
    for g in grids.values():
        valid.extend(g[~np.isnan(g)].tolist())
    vmin = float(np.nanmin(valid)) if valid else 0.0
    vmax = float(np.nanmax(valid)) if valid else 1.0
    if not (math.isfinite(vmin) and math.isfinite(vmax)) or vmax <= vmin:
        vmax = vmin + 1e-6

    fig, axes = plt.subplots(1, len(CONFIG_ORDER),
                              figsize=(5.0 * len(CONFIG_ORDER), 4.6),
                              constrained_layout=True)
    if len(CONFIG_ORDER) == 1:
        axes = [axes]
    last_im = None
    for ax, cfg in zip(axes, CONFIG_ORDER):
        grid = grids.get(cfg)
        if grid is None:
            ax.set_visible(False)
            continue
        last_im = ax.imshow(grid, origin="lower", aspect="auto",
                             cmap="viridis", vmin=vmin, vmax=vmax)
        # White hatching on B_rare bins so we can see how each policy does
        # in the held-out edge-case region.
        for bid in b_rare:
            iv, io_ = bid // n_om, bid % n_om
            ax.add_patch(plt.Rectangle((io_ - 0.5, iv - 0.5), 1, 1,
                                        fill=False, hatch="///",
                                        edgecolor="white",
                                        linewidth=0.0))
        ax.set_title(CONFIG_LABEL[cfg])
        ax.set_xlabel("omega bin")
        ax.set_ylabel("vx bin")
    if last_im is not None:
        cbar = fig.colorbar(last_im, ax=axes, shrink=0.8,
                             label="mean smooth-L1 (Tier-1)")
        cbar.ax.tick_params(labelsize=8)
    fig.suptitle("Tier-1 per-bin loss (12 x 12), B_rare hatched")
    fig.savefig(output_path)
    plt.close(fig)


def fig_b_rare_bar(
    aggregate_csv: str,
    output_path: str,
) -> None:
    df = pd.read_csv(aggregate_csv) if os.path.exists(aggregate_csv) else pd.DataFrame()
    fig, ax = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    if df.empty:
        ax.text(0.5, 0.5, "no Tier-1 B_rare data", ha="center", va="center",
                transform=ax.transAxes)
    else:
        x = np.arange(len(df))
        means = df["mean"].to_numpy()
        lo = means - df["lo"].to_numpy()
        hi = df["hi"].to_numpy() - means
        colors = [CONFIG_COLOR.get(c, "#7f7f7f") for c in df["config"]]
        ax.bar(x, means, yerr=[lo, hi], color=colors, edgecolor="black",
                capsize=6, width=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([CONFIG_LABEL.get(c, c) for c in df["config"]],
                           rotation=10)
        for xi, m in zip(x, means):
            ax.text(xi, m, f"{m:.4f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("mean smooth-L1 on B_rare (Tier-1)")
        ax.set_title("Tier-1 B_rare aggregate, 95 % bootstrap CI")
    fig.savefig(output_path)
    plt.close(fig)


def fig_tier2_box(
    perframe_csv: str,
    output_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    if not os.path.exists(perframe_csv):
        ax.text(0.5, 0.5, "tier2_per_frame_loss.csv missing",
                ha="center", va="center", transform=ax.transAxes)
        fig.savefig(output_path); plt.close(fig); return
    df = pd.read_csv(perframe_csv)
    groups: list[np.ndarray] = []
    labels: list[str] = []
    colors: list[str] = []
    for cfg in CONFIG_ORDER:
        sub = df[df["config"] == cfg]["loss"].to_numpy()
        if sub.size == 0:
            continue
        groups.append(sub); labels.append(CONFIG_LABEL[cfg])
        colors.append(CONFIG_COLOR[cfg])
    bp = ax.boxplot(groups, labels=labels, patch_artist=True,
                     showmeans=True, meanline=True,
                     medianprops={"color": "black"})
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.6)
    ax.set_ylabel("smooth-L1 per frame (Tier-2)")
    ax.set_title("Tier-2 unseen environment per-frame loss")
    fig.savefig(output_path); plt.close(fig)


def fig_per_seed_curves(
    runs_dir: str,
    output_path: str,
) -> None:
    fig, axes = plt.subplots(1, len(CONFIG_ORDER),
                              figsize=(5.0 * len(CONFIG_ORDER), 3.6),
                              sharey=True, constrained_layout=True)
    if len(CONFIG_ORDER) == 1:
        axes = [axes]
    for ax, cfg in zip(axes, CONFIG_ORDER):
        for seed in (0, 1, 2):
            run_dir = os.path.join(runs_dir, f"policy_{cfg}_seed{seed}")
            hist_path = os.path.join(run_dir, "history.json")
            if not os.path.exists(hist_path):
                continue
            try:
                with open(hist_path) as f:
                    hist = json.load(f)
            except Exception:
                continue
            ep = hist.get("epochs", [])
            if not ep:
                continue
            ax.plot(ep, hist.get("train_loss", []),
                     "--", color=CONFIG_COLOR.get(cfg, "k"), alpha=0.5,
                     label=f"train s{seed}")
            ax.plot(ep, hist.get("val_loss", []),
                     "-", color=CONFIG_COLOR.get(cfg, "k"), alpha=0.95,
                     label=f"val s{seed}")
        ax.set_title(CONFIG_LABEL[cfg])
        ax.set_xlabel("epoch")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    axes[0].set_ylabel("smooth-L1")
    fig.suptitle("Phase-5 training curves per (config, seed)")
    fig.savefig(output_path); plt.close(fig)


def fig_b_rare_diff(
    accept_json: str,
    output_path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(5.0, 4.0), constrained_layout=True)
    if not os.path.exists(accept_json):
        ax.text(0.5, 0.5, "phase5_acceptance.json missing",
                ha="center", va="center", transform=ax.transAxes)
        fig.savefig(output_path); plt.close(fig); return
    with open(accept_json) as f:
        accept = json.load(f)
    diff = accept.get("tier1_b_rare_diff_real_plus_synth_minus_real")
    if diff is None:
        ax.text(0.5, 0.5, "diff not computed (need both configs)",
                ha="center", va="center", transform=ax.transAxes)
    else:
        m, lo, hi = float(diff["diff"]), float(diff["lo"]), float(diff["hi"])
        color = "#9BBB59" if hi < 0 else ("#C0504D" if lo > 0 else "#bbbbbb")
        ax.errorbar([0], [m], yerr=[[m - lo], [hi - m]],
                     fmt="o", capsize=8, color=color, markersize=10,
                     elinewidth=2)
        ax.axhline(0.0, color="black", linewidth=1.0)
        ax.set_xlim(-0.7, 0.7)
        ax.set_xticks([])
        ax.set_ylabel("mean(loss_real_plus_synth) - mean(loss_real)")
        verdict = ("real_plus_synth beats real (CI < 0)" if hi < 0
                   else ("real_plus_synth WORSE than real (CI > 0)" if lo > 0
                         else "no detectable difference (CI overlaps 0)"))
        ax.set_title(f"Tier-1 B_rare diff: {verdict}")
        ax.text(0.0, m, f"  {m:.5f}", va="center")
    fig.savefig(output_path); plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase-5 figures")
    ap.add_argument("--results-dir", default=os.path.join(REPO_ROOT, "results"))
    ap.add_argument("--figures-dir", default=os.path.join(REPO_ROOT, "results", "figures"))
    ap.add_argument("--runs-dir", default=os.path.join(REPO_ROOT, "runs"))
    ap.add_argument("--eval-config", default=os.path.join(REPO_ROOT, "configs", "eval.yaml"))
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    eval_cfg = _load_yaml(args.eval_config)
    _ensure_dir(args.figures_dir)

    t1_summary = os.path.join(args.results_dir, "tier1_per_bin_summary.csv")
    if os.path.exists(t1_summary):
        df_t1 = pd.read_csv(t1_summary)
    else:
        df_t1 = pd.DataFrame(columns=["config", "seed", "bin_id", "loss_mean", "loss_lo", "loss_hi"])

    fig_tier1_perbin_heatmap(
        df_t1_summary=df_t1,
        eval_cfg=eval_cfg,
        output_path=os.path.join(args.figures_dir, "phase5_tier1_perbin_heatmap.png"),
    )
    fig_b_rare_bar(
        aggregate_csv=os.path.join(args.results_dir, "tier1_b_rare_aggregate.csv"),
        output_path=os.path.join(args.figures_dir, "phase5_tier1_b_rare_bar.png"),
    )
    fig_tier2_box(
        perframe_csv=os.path.join(args.results_dir, "tier2_per_frame_loss.csv"),
        output_path=os.path.join(args.figures_dir, "phase5_tier2_box.png"),
    )
    fig_per_seed_curves(
        runs_dir=args.runs_dir,
        output_path=os.path.join(args.figures_dir, "phase5_per_seed_curves.png"),
    )
    fig_b_rare_diff(
        accept_json=os.path.join(args.results_dir, "phase5_acceptance.json"),
        output_path=os.path.join(args.figures_dir, "phase5_b_rare_diff.png"),
    )

    print(f"Wrote figures to {args.figures_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
