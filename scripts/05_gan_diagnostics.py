"""Phase-3 GAN diagnostics renderer (MASTER_PLAN section 9.5).

Reads a trained run's `history.json` + the best checkpoint and writes:

    results/figures/gan_seed{N}_curves.png
    results/figures/gan_seed{N}_samples.png
    results/figures/gan_seed{N}_collapse.png
    results/gan_seed{N}_summary.json   <- acceptance criteria summary

Acceptance summary (per MASTER_PLAN section 9.5):
    * recon_l1_at_step_10k       (target: < 0.05)
    * mode_collapse_alerts_last5k (target: 0)
    * val_mmd_trending_down      (target: True)
    * conditional_response_check (qualitative; we render the panels)

This script is the headless complement to notebooks/05_gan_diagnostics.ipynb;
both consume the same `history.json` so they stay consistent.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from brob.data.dataset import (  # noqa: E402
    SPLIT_GAN_TRAIN,
    SPLIT_TIER1,
    RangeImageDataset,
)
from brob.models.decoder import Decoder  # noqa: E402
from brob.models.encoder import Encoder  # noqa: E402


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_history(log_dir: str) -> dict[str, Any]:
    p = os.path.join(log_dir, "history.json")
    if not os.path.exists(p):
        raise FileNotFoundError(f"history.json not found in {log_dir}")
    with open(p, "r") as f:
        return json.load(f)


def load_config(log_dir: str) -> dict[str, Any]:
    p = os.path.join(log_dir, "config_snapshot.json")
    if not os.path.exists(p):
        return {}
    with open(p, "r") as f:
        return json.load(f)


def load_checkpoint(path: str) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


# ---------------------------------------------------------------------------
# Plotters
# ---------------------------------------------------------------------------

def plot_curves(hist: dict[str, Any], out_path: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    s = hist.get("steps", [])
    axes[0, 0].plot(s, hist.get("loss_C", []), color="#d62728")
    axes[0, 0].set_title("Critic loss"); axes[0, 0].set_xlabel("step")
    axes[0, 1].plot(s, hist.get("loss_G_adv", []), color="#1f77b4")
    axes[0, 1].set_title("Generator adv loss"); axes[0, 1].set_xlabel("step")
    axes[0, 2].plot(s, hist.get("loss_recon", []), color="#2ca02c")
    axes[0, 2].axhline(0.05, ls="--", color="grey")
    axes[0, 2].set_title("Recon L1 (target < 0.05 by step 10k)")
    axes[0, 2].set_xlabel("step")

    axes[1, 0].plot(s, hist.get("loss_kl", []), color="#9467bd")
    axes[1, 0].axhline(0.1, ls="--", color="grey")
    axes[1, 0].set_title("KL (alert if < 0.1 for 3 ckpts)"); axes[1, 0].set_xlabel("step")
    axes[1, 1].plot(s, hist.get("beta_kl", []), color="#8c564b")
    axes[1, 1].set_title("β_kl warmup"); axes[1, 1].set_xlabel("step")

    val_steps = hist.get("val_mmd_steps", [])
    if val_steps:
        axes[1, 2].plot(val_steps, hist.get("val_mmd_sampled", []),
                        marker="o", color="#e377c2", label="sampled")
        axes[1, 2].plot(val_steps, hist.get("val_mmd_recon", []),
                        marker="s", color="#7f7f7f", label="recon")
        axes[1, 2].set_title("Validation MMD^2"); axes[1, 2].set_xlabel("step")
        axes[1, 2].legend()
    else:
        axes[1, 2].text(0.5, 0.5, "no val MMD recorded",
                        ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_collapse(hist: dict[str, Any], out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    s = hist.get("steps", [])
    ax.plot(s, hist.get("loss_kl", []), label="KL", color="#9467bd")
    for st in hist.get("kl_collapse_alerts", []):
        ax.axvline(st, ls=":", color="red", alpha=0.5)
    for st in hist.get("mode_collapse_alerts", []):
        ax.axvline(st, ls=":", color="orange", alpha=0.5)
    ax.set_title("Collapse monitors (red: KL; orange: mode)")
    ax.set_xlabel("step")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


@torch.no_grad()
def render_samples(
    ckpt_path: str,
    val_ds: RangeImageDataset,
    out_path: str,
    cfg: dict[str, Any],
    n_show: int = 4,
) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = Encoder(latent=int(cfg.get("latent_dim", 128))).to(device)
    dec = Decoder(latent=int(cfg.get("latent_dim", 128)),
                  cond_dim=int(cfg.get("cond_dim", 2))).to(device)
    state = load_checkpoint(ckpt_path)
    enc.load_state_dict(state["encoder"])
    dec.load_state_dict(state["decoder"])
    enc.eval(); dec.eval()

    n = min(n_show, len(val_ds))
    if n == 0:
        return
    imgs, conds = [], []
    for i in range(n):
        img, cond = val_ds[i]
        imgs.append(img); conds.append(cond)
    real = torch.stack(imgs).to(device)
    cond = torch.stack(conds).to(device)

    mu, _ = enc(real)
    recon = dec(mu, cond)
    z = torch.randn(n, int(cfg.get("latent_dim", 128)), device=device)
    sampled_matched = dec(z, cond)
    cond_random = torch.randn_like(cond)
    sampled_random = dec(z, cond_random)

    fig, axes = plt.subplots(n, 4, figsize=(14, 2.4 * n))
    if n == 1:
        axes = axes[None, :]
    titles = ["real", "recon", "sampled @ matched cond", "sampled @ random cond"]
    panels = [real, recon, sampled_matched, sampled_random]
    for r in range(n):
        for c in range(4):
            ax = axes[r, c]
            ax.imshow(panels[c][r, 0].cpu().numpy(), aspect="auto",
                      interpolation="nearest", cmap="viridis")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c])
            if c == 0:
                ax.set_ylabel(f"vx={cond[r, 0].item():.2f}\nω={cond[r, 1].item():.2f}",
                              rotation=0, labelpad=40, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Acceptance summary
# ---------------------------------------------------------------------------

def acceptance_summary(hist: dict[str, Any]) -> dict[str, Any]:
    steps = hist.get("steps", [])
    recon = hist.get("loss_recon", [])
    val_mmd = hist.get("val_mmd_sampled", [])

    recon_at_10k = None
    if steps:
        target = 10_000
        diffs = [abs(s - target) for s in steps]
        idx = int(np.argmin(diffs))
        if diffs[idx] <= 200:  # within 200 steps of the 10k mark
            recon_at_10k = float(recon[idx])

    final_step = steps[-1] if steps else 0
    last5k_alerts = sum(1 for st in hist.get("mode_collapse_alerts", [])
                        if st >= max(0, final_step - 5000))

    val_trend_down = False
    if len(val_mmd) >= 4:
        half = len(val_mmd) // 2
        first = float(np.median(val_mmd[:half]))
        last = float(np.median(val_mmd[half:]))
        val_trend_down = bool(last <= first + 1e-6)

    return {
        "final_step": int(final_step),
        "recon_l1_at_step_10k": recon_at_10k,
        "recon_l1_target_met": (recon_at_10k is not None and recon_at_10k < 0.05),
        "mode_collapse_alerts_last5k": int(last5k_alerts),
        "kl_collapse_alerts_total": int(len(hist.get("kl_collapse_alerts", []))),
        "val_mmd_trending_down": val_trend_down,
        "n_val_mmd_points": int(len(val_mmd)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--ckpt", default=None,
                    help="Override which checkpoint to render samples from")
    ap.add_argument("--manifest",
                    default=os.path.join(REPO_ROOT, "data", "processed", "manifest.csv"))
    ap.add_argument("--normalizer",
                    default=os.path.join(REPO_ROOT, "data", "processed", "normalizer.json"))
    ap.add_argument("--out-dir",
                    default=os.path.join(REPO_ROOT, "results", "figures"))
    ap.add_argument("--seed-tag", default=None,
                    help="String used in the output filenames (default: log_dir basename)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    seed_tag = args.seed_tag or os.path.basename(os.path.normpath(args.log_dir))

    hist = load_history(args.log_dir)
    cfg = load_config(args.log_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    plot_curves(hist, os.path.join(args.out_dir, f"{seed_tag}_curves.png"))
    plot_collapse(hist, os.path.join(args.out_dir, f"{seed_tag}_collapse.png"))

    ckpt_path = args.ckpt or os.path.join(args.log_dir, "best.pth")
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(args.log_dir,
                                 f"ckpt_{int(cfg.get('total_iters', 30000))}.pth")
    if os.path.exists(ckpt_path):
        try:
            val_ds = RangeImageDataset(args.manifest, split=SPLIT_TIER1,
                                       normalizer=args.normalizer)
        except ValueError:
            val_ds = RangeImageDataset(args.manifest, split=SPLIT_GAN_TRAIN,
                                       normalizer=args.normalizer)
        render_samples(ckpt_path, val_ds,
                       os.path.join(args.out_dir, f"{seed_tag}_samples.png"),
                       cfg=cfg, n_show=4)

    summary = acceptance_summary(hist)
    summary_path = os.path.join(REPO_ROOT, "results", f"{seed_tag}_summary.json")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
