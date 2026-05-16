"""Phase-7 metrics + figures (MASTER_PLAN section 13.2 + figures 11 / 12 / 13).

Reads `results/tier3_episodes.csv` (produced by scripts/13_eval_gazebo.py) and
emits:

    results/tier3_summary.csv          <- per-policy headline with 95 % CIs
    results/tier3_per_seed.csv         <- per (policy, seed) sanity breakdown
    results/tier3_diff.json            <- diff(real_plus_synth - real) with CI
    results/phase7_acceptance.json     <- acceptance check (270 rows + CIs)
    results/figures/phase7_success_bars.png
    results/figures/phase7_distance_hist.png
    results/figures/phase7_edge_omega_bars.png
    results/figures/phase7_termination_pies.png
    results/figures/phase7_trajectory_table.csv
        ^- machine-readable list of top-3 / bottom-3 episodes per policy
           (the slide / paper trajectory-snapshots are taken from these
           rows by inspecting the spawn pose + per-episode evolution in
           Gazebo replay).

Run:
    python scripts/14_phase7_metrics.py
    python scripts/14_phase7_metrics.py --csv results/tier3_episodes.csv

The script is read-only on tier3_episodes.csv; safe to rerun any time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from brob.eval.stats import bootstrap_ci_diff  # noqa: E402
from brob.eval.tier3 import headline_metrics, per_seed_metrics  # noqa: E402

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


# Re-use the Phase-5 colour scheme so the paper figures share a palette.
CONFIG_ORDER = ["real", "synth", "real_plus_synth"]
CONFIG_LABEL = {
    "real": "policy_real",
    "synth": "policy_synth",
    "real_plus_synth": "policy_real+synth",
}
CONFIG_COLOR = {
    "real":            "#4F81BD",
    "synth":           "#C0504D",
    "real_plus_synth": "#9BBB59",
}


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_success_bars(summary: pd.DataFrame, out: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    if summary.empty:
        ax.text(0.5, 0.5, "no Tier-3 data", ha="center", va="center",
                transform=ax.transAxes)
        fig.savefig(out); plt.close(fig); return
    order = [p for p in CONFIG_ORDER if p in summary["policy"].tolist()]
    rows = [summary[summary["policy"] == p].iloc[0] for p in order]
    x = np.arange(len(order))
    means = np.array([r["success_rate"]    for r in rows], dtype=float)
    lo    = means - np.array([r["success_rate_lo"] for r in rows], dtype=float)
    hi    = np.array([r["success_rate_hi"] for r in rows], dtype=float) - means
    colors = [CONFIG_COLOR.get(p, "#7f7f7f") for p in order]
    ax.bar(x, means, yerr=[lo, hi], color=colors, edgecolor="black",
            capsize=6, width=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABEL.get(p, p) for p in order], rotation=10)
    for xi, m, r in zip(x, means, rows):
        ax.text(xi, m, f"{m:.2%}\nn={int(r['n_episodes'])}",
                 ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("success rate (alive >= threshold AND no collision)")
    ax.set_title("Tier-3 success rate, 95 % bootstrap CI")
    fig.savefig(out); plt.close(fig)


def fig_distance_hist(df: pd.DataFrame, out: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    if df.empty:
        ax.text(0.5, 0.5, "no Tier-3 data", ha="center", va="center",
                transform=ax.transAxes)
        fig.savefig(out); plt.close(fig); return
    bins = np.linspace(0.0, max(1.0, float(df["distance_m"].max()) + 0.5), 30)
    for cfg in CONFIG_ORDER:
        sub = df[df["policy"] == cfg]["distance_m"].to_numpy()
        if sub.size == 0:
            continue
        ax.hist(sub, bins=bins, alpha=0.5,
                 color=CONFIG_COLOR[cfg], label=CONFIG_LABEL[cfg],
                 edgecolor="black", linewidth=0.5)
    ax.set_xlabel("distance traveled per episode (m)")
    ax.set_ylabel("count")
    ax.set_title("Tier-3 distance distribution")
    ax.legend()
    fig.savefig(out); plt.close(fig)


def fig_edge_omega_bars(summary: pd.DataFrame, out: str) -> None:
    """Mean |omega| under vx > threshold -- edge-case behaviour proxy."""
    fig, ax = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)
    if summary.empty:
        ax.text(0.5, 0.5, "no Tier-3 data", ha="center", va="center",
                transform=ax.transAxes)
        fig.savefig(out); plt.close(fig); return
    order = [p for p in CONFIG_ORDER if p in summary["policy"].tolist()]
    rows = [summary[summary["policy"] == p].iloc[0] for p in order]
    x = np.arange(len(order))
    means = np.array([r["edge_omega_mean"] for r in rows], dtype=float)
    lo    = means - np.array([r["edge_omega_lo"] for r in rows], dtype=float)
    hi    = np.array([r["edge_omega_hi"] for r in rows], dtype=float) - means
    valid = np.isfinite(means)
    means = np.where(valid, means, 0.0)
    lo    = np.where(valid, lo,    0.0)
    hi    = np.where(valid, hi,    0.0)
    colors = [CONFIG_COLOR.get(p, "#7f7f7f") for p in order]
    ax.bar(x, means, yerr=[lo, hi], color=colors, edgecolor="black",
            capsize=6, width=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABEL.get(p, p) for p in order], rotation=10)
    ax.set_ylabel("mean |omega| (rad/s) when vx > thr")
    ax.set_title("Tier-3 edge-case behaviour: willingness to turn at speed")
    for xi, m, ok in zip(x, means, valid):
        label = f"{m:.3f}" if ok else "n/a"
        ax.text(xi, m, label, ha="center", va="bottom", fontsize=8)
    fig.savefig(out); plt.close(fig)


def fig_termination_pies(df: pd.DataFrame, out: str) -> None:
    fig, axes = plt.subplots(1, len(CONFIG_ORDER),
                              figsize=(4.0 * len(CONFIG_ORDER), 3.6),
                              constrained_layout=True)
    if len(CONFIG_ORDER) == 1:
        axes = [axes]
    for ax, cfg in zip(axes, CONFIG_ORDER):
        sub = df[df["policy"] == cfg]
        if sub.empty:
            ax.text(0.5, 0.5, "no data", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_title(CONFIG_LABEL[cfg])
            continue
        counts = sub["terminated_by"].value_counts()
        ax.pie(counts.values, labels=counts.index.tolist(), autopct="%1.0f%%",
                startangle=90,
                colors=plt.get_cmap("Pastel1").colors[:len(counts)])
        ax.set_title(f"{CONFIG_LABEL[cfg]}  (n={int(len(sub))})")
    fig.suptitle("Tier-3 termination breakdown per policy")
    fig.savefig(out); plt.close(fig)


def top_bottom_episodes(df: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Top-k and bottom-k episodes per policy by distance_m, for the paper's
    trajectory-snapshot figure (Fig 12). Returns a long-format dataframe
    with one row per highlighted episode.
    """
    rows: list[dict[str, Any]] = []
    for cfg in CONFIG_ORDER:
        sub = df[df["policy"] == cfg]
        if sub.empty:
            continue
        for rank, idx in enumerate(sub.sort_values("distance_m",
                                                    ascending=False).index[:k]):
            r = sub.loc[idx]
            rows.append({"policy": cfg, "rank_band": "top",
                         "rank": int(rank + 1),
                         "seed": int(r["seed"]),
                         "episode_idx": int(r["episode_idx"]),
                         "spawn_name": str(r["spawn_name"]),
                         "distance_m": float(r["distance_m"]),
                         "time_alive_s": float(r["time_alive_s"]),
                         "collision": bool(r["collision"]),
                         "terminated_by": str(r["terminated_by"])})
        for rank, idx in enumerate(sub.sort_values("distance_m",
                                                    ascending=True).index[:k]):
            r = sub.loc[idx]
            rows.append({"policy": cfg, "rank_band": "bottom",
                         "rank": int(rank + 1),
                         "seed": int(r["seed"]),
                         "episode_idx": int(r["episode_idx"]),
                         "spawn_name": str(r["spawn_name"]),
                         "distance_m": float(r["distance_m"]),
                         "time_alive_s": float(r["time_alive_s"]),
                         "collision": bool(r["collision"]),
                         "terminated_by": str(r["terminated_by"])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Acceptance
# ---------------------------------------------------------------------------
def acceptance_block(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    eval_cfg: dict[str, Any],
    diff_blob: dict[str, float] | None,
) -> dict[str, Any]:
    """Phase-7 acceptance (MASTER_PLAN section 13.3).

    Bullets:
      - results/tier3_episodes.csv with 270 rows
      - headline metrics computed with CIs (covered by `summary` non-empty)
      - no system crashes -- the driver retries once, so all rows present is
        the proxy

    Returns a JSON-serialisable dict; the bool `all_acceptance_passed`
    summarises every bullet at once.
    """
    eps    = eval_cfg.get("episodes", {})
    pols   = list(eps.get("policies", []))
    seeds  = list(eps.get("seeds", []))
    n_per  = int(eps.get("n_per_seed", 30))
    expected = int(len(pols) * len(seeds) * n_per) if (pols and seeds) else 0

    n_rows = int(len(df))
    have_ci = (not summary.empty
                and all(c in summary.columns
                        for c in ("success_rate_lo", "mean_distance_lo")))
    have_270 = (expected > 0 and n_rows >= expected)
    # Missing keys
    have_keys = {(str(p), int(s), int(k)) for p, s, k in zip(df["policy"],
                                                              df["seed"],
                                                              df["episode_idx"])} \
                if not df.empty else set()
    want_keys = {(str(p), int(s), int(k))
                 for p in pols for s in seeds for k in range(n_per)}
    missing = sorted(list(want_keys - have_keys))

    return {
        "expected_episodes": expected,
        "n_rows":            n_rows,
        "all_episodes_present": bool(have_270),
        "have_ci_columns":   bool(have_ci),
        "n_missing":         int(len(missing)),
        "missing_first_20":  missing[:20],
        "diff_real_plus_synth_minus_real_success":  diff_blob,
        "all_acceptance_passed": bool(have_270 and have_ci),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase-7 metrics + figures")
    ap.add_argument("--csv",
                    default=os.path.join(REPO_ROOT, "results", "tier3_episodes.csv"))
    ap.add_argument("--eval-config",
                    default=os.path.join(REPO_ROOT, "configs", "eval.yaml"))
    ap.add_argument("--results-dir", default=os.path.join(REPO_ROOT, "results"))
    ap.add_argument("--figures-dir", default=os.path.join(REPO_ROOT, "results", "figures"))
    ap.add_argument("--bootstrap-iters", type=int, default=None,
                    help="overrides configs/eval.yaml tier3.bootstrap_iters")
    ap.add_argument("--allow-partial", action="store_true",
                    help="Don't exit non-zero if fewer than the expected 270 rows are present (testing aid)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    eval_cfg = _load_yaml(args.eval_config)
    tier3_cfg = eval_cfg.get("tier3", {}) or {}
    n_iters = int(args.bootstrap_iters or tier3_cfg.get("bootstrap_iters", 2000))

    if not os.path.exists(args.csv):
        print(f"[FATAL] {args.csv} not found. Run scripts/13_eval_gazebo.py first.",
              file=sys.stderr)
        return 2
    df = pd.read_csv(args.csv)
    print(f"[load] {args.csv}: {len(df)} rows, {sorted(df['policy'].unique())}")

    _ensure_dir(args.results_dir)
    _ensure_dir(args.figures_dir)

    summary  = headline_metrics(df, n_iters=n_iters, seed_base=17)
    per_seed = per_seed_metrics(df)
    summary_path  = os.path.join(args.results_dir, "tier3_summary.csv")
    per_seed_path = os.path.join(args.results_dir, "tier3_per_seed.csv")
    summary.to_csv(summary_path, index=False)
    per_seed.to_csv(per_seed_path, index=False)

    # diff(real_plus_synth - real) on per-episode SUCCESS flag.
    diff_blob = None
    if {"real", "real_plus_synth"}.issubset(set(df["policy"].unique())):
        a = df[df["policy"] == "real_plus_synth"]["success"].astype(int).to_numpy()
        b = df[df["policy"] == "real"]["success"].astype(int).to_numpy()
        diff_blob = bootstrap_ci_diff(a, b, n_iters=n_iters, seed=99)

    diff_path = os.path.join(args.results_dir, "tier3_diff.json")
    with open(diff_path, "w") as f:
        json.dump(diff_blob, f, indent=2)

    # Figures
    fig_success_bars(summary, os.path.join(args.figures_dir, "phase7_success_bars.png"))
    fig_distance_hist(df,       os.path.join(args.figures_dir, "phase7_distance_hist.png"))
    fig_edge_omega_bars(summary, os.path.join(args.figures_dir, "phase7_edge_omega_bars.png"))
    fig_termination_pies(df,    os.path.join(args.figures_dir, "phase7_termination_pies.png"))

    # Highlights for Figure 12 in the paper
    tb = top_bottom_episodes(df, k=3)
    tb_path = os.path.join(args.figures_dir, "phase7_trajectory_table.csv")
    tb.to_csv(tb_path, index=False)

    # Acceptance
    accept = acceptance_block(df, summary, eval_cfg=eval_cfg, diff_blob=diff_blob)
    accept_path = os.path.join(args.results_dir, "phase7_acceptance.json")
    with open(accept_path, "w") as f:
        json.dump(accept, f, indent=2)

    # Human-readable
    print("\n=== Phase-7 acceptance ===")
    print(f"Rows: {accept['n_rows']} / {accept['expected_episodes']}")
    if accept["n_missing"]:
        print(f"Missing: {accept['n_missing']} (first 20):")
        for k in accept["missing_first_20"]:
            print(f"  {k}")
    print("\nHeadline metrics (mean +/- 95 % CI):")
    for _, r in summary.iterrows():
        edge_str = (f"{r['edge_omega_mean']:.3f} [{r['edge_omega_lo']:.3f}, {r['edge_omega_hi']:.3f}]"
                    if math.isfinite(float(r["edge_omega_mean"])) else "n/a")
        print(f"  {str(r['policy']):<20s}  "
              f"success={r['success_rate']:.3f} [{r['success_rate_lo']:.3f}, {r['success_rate_hi']:.3f}]  "
              f"dist={r['mean_distance']:.2f} [{r['mean_distance_lo']:.2f}, {r['mean_distance_hi']:.2f}]  "
              f"edge_|omega|={edge_str}  "
              f"coll={r['collision_rate']:.3f}  "
              f"n={int(r['n_episodes'])}")
    if diff_blob is not None:
        print(f"\nDiff(real_plus_synth - real) on success:  "
              f"mean={diff_blob['diff']:+.3f}  CI=[{diff_blob['lo']:+.3f}, {diff_blob['hi']:+.3f}]")
    print(f"\nWrote -> {summary_path}, {per_seed_path}, {diff_path}, {accept_path}")
    print(f"Figures -> {args.figures_dir}")

    if accept["all_acceptance_passed"] or args.allow_partial:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
