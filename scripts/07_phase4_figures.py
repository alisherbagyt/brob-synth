"""Phase-4 diagnostic figures (MASTER_PLAN section 10.3).

Renders the three Phase-4 acceptance figures into results/figures/:

    phase4_synth_vs_real.png     -- 4 pairs: real | synth at matched cond
    phase4_perbin_mmd_heatmap.png -- 12x12 conditional MMD heatmap, B_rare hatched
    phase4_diversity_panel.png   -- variance-vs-z bar chart per cond (sanity)

Plus a small JSON synth-vs-real summary for the writeup.

Run:
    python scripts/07_phase4_figures.py
    python scripts/07_phase4_figures.py --ckpt runs/gan_seed1/best.pth \
        --synth-manifest data/synthetic/manifest.csv

The synth-vs-real panel selects 4 conds spanning low / mid / high vx and
samples a synth frame at each, paired with the nearest real frame in (vx, ω)
space.  The heatmap reads the per-bin MMD CSV produced by
scripts/06_eval_synthetic.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from brob.data.normalizer import CondNormalizer  # noqa: E402
from brob.data.splits import BinSpec, load_b_rare, load_bin_spec  # noqa: E402
from brob.models.decoder import Decoder  # noqa: E402


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _resolve_repo_path(p: str) -> str:
    p = os.path.expanduser(p)
    return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)


# ---------------------------------------------------------------------------
# Side-by-side panel
# ---------------------------------------------------------------------------

def _nearest_row(df: pd.DataFrame, vx: float, om: float) -> pd.Series:
    """Return the row with smallest L2 distance in (vx, ω) to the target."""
    d = (df["vx"].to_numpy() - vx) ** 2 + (df["omega"].to_numpy() - om) ** 2
    return df.iloc[int(np.argmin(d))]


@torch.no_grad()
def render_synth_vs_real_panel(
    decoder: Decoder,
    norm: CondNormalizer,
    df_real_train: pd.DataFrame,
    df_synth: pd.DataFrame,
    cond_targets: list[tuple[float, float]],
    out_path: str,
    max_range: float,
    latent_dim: int,
    device: torch.device,
) -> None:
    """4 rows: each row = real | synth (decoded) | synth-from-manifest.

    Real and synth-from-manifest are read from disk; synth (decoded) is the
    decoder's response to the matched cond at a fresh z draw (lets the reader
    see whether the decoder is consistent with what the generation script
    actually wrote).
    """
    n = len(cond_targets)
    fig, axes = plt.subplots(n, 3, figsize=(13, 2.6 * n))
    if n == 1:
        axes = axes[None, :]

    decoder.eval()
    for i, (vx_t, om_t) in enumerate(cond_targets):
        real_row = _nearest_row(df_real_train, vx_t, om_t)
        synth_row = _nearest_row(df_synth, vx_t, om_t)

        real_img = np.load(real_row["range_path"]).astype(np.float32)
        synth_img = np.load(synth_row["range_path"]).astype(np.float32)

        # Decoded fresh at the targeted cond
        cz = norm.transform(np.asarray([vx_t]), np.asarray([om_t])).astype(np.float32)
        z = torch.randn(1, latent_dim, device=device)
        cond_t = torch.from_numpy(cz).to(device)
        decoded = decoder(z, cond_t)[0, 0].clamp(0, 1).cpu().numpy() * float(max_range)

        for c, (im, title, vx_v, om_v) in enumerate([
            (real_img, f"real (nearest)\nvx={real_row['vx']:.2f} ω={real_row['omega']:.2f}",
             real_row["vx"], real_row["omega"]),
            (synth_img, f"synth (manifest)\nvx={synth_row['vx']:.2f} ω={synth_row['omega']:.2f}",
             synth_row["vx"], synth_row["omega"]),
            (decoded, f"decoder @ target\nvx={vx_t:.2f} ω={om_t:.2f}", vx_t, om_t),
        ]):
            ax = axes[i, c]
            ax.imshow(im, aspect="auto", interpolation="nearest", cmap="viridis",
                      vmin=0.0, vmax=max_range)
            ax.set_title(title, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle("Phase-4: real vs synth side-by-side", y=1.0, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-bin heatmap
# ---------------------------------------------------------------------------

def render_perbin_heatmap(
    perbin_csv: str,
    spec: BinSpec,
    b_rare: set[int],
    out_path: str,
) -> None:
    """12x12 heatmap of per-bin image MMD, rare bins hatched.

    Bins not represented in the CSV (insufficient real or synth frames) show
    as grey 'N/A'.
    """
    df = pd.read_csv(perbin_csv)
    grid = np.full((spec.n_bins_vx, spec.n_bins_omega), np.nan, dtype=np.float64)
    for _, row in df.iterrows():
        b = int(row["bin_id"])
        iv = b // spec.n_bins_omega
        io_ = b % spec.n_bins_omega
        if 0 <= iv < spec.n_bins_vx and 0 <= io_ < spec.n_bins_omega:
            grid[iv, io_] = float(row["value"])

    fig, ax = plt.subplots(figsize=(10, 6))
    finite = grid[np.isfinite(grid)]
    if finite.size:
        vmax = float(np.percentile(finite, 95)) or 1.0
    else:
        vmax = 1.0
    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="lightgrey")
    masked = np.ma.masked_invalid(grid)
    im = ax.imshow(
        masked, origin="lower", aspect="auto", cmap=cmap, vmin=0.0, vmax=vmax,
        extent=[spec.omega_min, spec.omega_max, spec.vx_min, spec.vx_max],
    )

    # Hatch rare bins
    for b in sorted(b_rare):
        iv = b // spec.n_bins_omega
        io_ = b % spec.n_bins_omega
        x0 = spec.omega_min + (spec.omega_max - spec.omega_min) * io_ / spec.n_bins_omega
        y0 = spec.vx_min + (spec.vx_max - spec.vx_min) * iv / spec.n_bins_vx
        w = (spec.omega_max - spec.omega_min) / spec.n_bins_omega
        h = (spec.vx_max - spec.vx_min) / spec.n_bins_vx
        rect = plt.Rectangle((x0, y0), w, h, fill=False,
                             edgecolor="white", lw=0.6, hatch="/")
        ax.add_patch(rect)

    ax.set_xlabel("ω (rad/s)")
    ax.set_ylabel("vx (m/s)")
    ax.set_title("Phase-4 per-bin conditional MMD² (white hatch = B_rare)")
    fig.colorbar(im, ax=ax, label="MMD²")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Diversity panel
# ---------------------------------------------------------------------------

@torch.no_grad()
def render_diversity_panel(
    decoder: Decoder,
    norm: CondNormalizer,
    cond_targets: list[tuple[float, float]],
    n_z_samples: int,
    out_path: str,
    max_range: float,
    latent_dim: int,
    device: torch.device,
) -> None:
    """For each cond, render a small grid of n_z_samples decoder outputs.
    Shows whether varying z actually moves geometry (mode-collapse sanity)."""
    n = len(cond_targets)
    fig, axes = plt.subplots(n, n_z_samples, figsize=(2.0 * n_z_samples, 2.0 * n))
    if n == 1:
        axes = axes[None, :]
    if n_z_samples == 1:
        axes = axes[:, None]

    decoder.eval()
    for i, (vx_t, om_t) in enumerate(cond_targets):
        cz = norm.transform(np.asarray([vx_t]), np.asarray([om_t])).astype(np.float32)
        cond = torch.from_numpy(cz).to(device).repeat(n_z_samples, 1)
        z = torch.randn(n_z_samples, latent_dim, device=device)
        out = decoder(z, cond)
        for j in range(n_z_samples):
            ax = axes[i, j]
            ax.imshow(out[j, 0].clamp(0, 1).cpu().numpy() * float(max_range),
                      aspect="auto", interpolation="nearest", cmap="viridis",
                      vmin=0.0, vmax=max_range)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"vx={vx_t:.2f}\nω={om_t:.2f}", rotation=0, labelpad=40,
                              fontsize=9)
            if i == 0:
                ax.set_title(f"z draw {j+1}", fontsize=9)
    fig.suptitle("Phase-4 diversity panel: same cond, different z draws", y=1.0, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase-4 diagnostic figures")
    ap.add_argument("--gen-config", default=os.path.join(REPO_ROOT, "configs", "gen.yaml"))
    ap.add_argument("--data-config", default=os.path.join(REPO_ROOT, "configs", "data.yaml"))
    ap.add_argument("--eval-config", default=os.path.join(REPO_ROOT, "configs", "eval.yaml"))
    ap.add_argument("--manifest", default=os.path.join(REPO_ROOT, "data", "processed", "manifest.csv"))
    ap.add_argument("--synth-manifest", default=os.path.join(REPO_ROOT, "data", "synthetic", "manifest.csv"))
    ap.add_argument("--normalizer", default=os.path.join(REPO_ROOT, "data", "processed", "normalizer.json"))
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--perbin-csv", default=os.path.join(REPO_ROOT, "results", "phase4_perbin_mmd.csv"))
    ap.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "results", "figures"))
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


def _resolve_device(name: str) -> torch.device:
    name = (name or "auto").lower()
    if name == "cuda":
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> int:
    args = parse_args()
    cfg = _load_yaml(args.gen_config)
    data_cfg = _load_yaml(args.data_config)
    max_range = float(data_cfg.get("max_range", 50.0))
    os.makedirs(args.out_dir, exist_ok=True)

    ckpt_path = args.ckpt or _resolve_repo_path(cfg.get("ckpt", "runs/gan_seed0/best.pth"))
    if not os.path.exists(ckpt_path):
        raise SystemExit(f"checkpoint not found: {ckpt_path}")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_cfg = state.get("config", {})
    latent_dim = int(state_cfg.get("latent_dim", 128))
    cond_dim = int(state_cfg.get("cond_dim", 2))
    device = _resolve_device(args.device)
    decoder = Decoder(latent=latent_dim, cond_dim=cond_dim).to(device).eval()
    decoder.load_state_dict(state["decoder"])

    norm = CondNormalizer.load(args.normalizer)
    df_real = pd.read_csv(args.manifest)
    df_real_train = df_real[df_real["split"] == "gan_train"].reset_index(drop=True)
    df_synth = pd.read_csv(args.synth_manifest).reset_index(drop=True)

    spec = load_bin_spec(args.eval_config)
    b_rare = set(load_b_rare(args.eval_config))

    # 4 cond targets covering low/mid/high vx with mixed omega.
    cond_targets = [
        (0.5, 0.05),
        (1.5, -0.20),
        (2.8, 0.40),
        (3.5, -0.55),
    ]

    out_synth = os.path.join(args.out_dir, "phase4_synth_vs_real.png")
    out_heat = os.path.join(args.out_dir, "phase4_perbin_mmd_heatmap.png")
    out_div = os.path.join(args.out_dir, "phase4_diversity_panel.png")

    print(f"writing -> {out_synth}")
    render_synth_vs_real_panel(
        decoder, norm, df_real_train, df_synth,
        cond_targets=cond_targets, out_path=out_synth,
        max_range=max_range, latent_dim=latent_dim, device=device,
    )
    print(f"writing -> {out_div}")
    render_diversity_panel(
        decoder, norm, cond_targets[:2], n_z_samples=4,
        out_path=out_div, max_range=max_range,
        latent_dim=latent_dim, device=device,
    )
    if os.path.exists(args.perbin_csv):
        print(f"writing -> {out_heat}")
        render_perbin_heatmap(args.perbin_csv, spec, b_rare, out_heat)
    else:
        print(f"[skip] perbin CSV not found at {args.perbin_csv} -- run scripts/06_eval_synthetic.py first")

    summary = {
        "ckpt": ckpt_path,
        "n_real_train": int(len(df_real_train)),
        "n_synth": int(len(df_synth)),
        "cond_targets": cond_targets,
        "figures": {
            "synth_vs_real": out_synth,
            "perbin_heatmap": out_heat if os.path.exists(args.perbin_csv) else None,
            "diversity_panel": out_div,
        },
    }
    summary_path = os.path.join(args.out_dir, "phase4_figures_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
