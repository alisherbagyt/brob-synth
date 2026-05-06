"""Phase-3 GAN training driver (MASTER_PLAN sections 9.4 / 9.5).

Run a single seed end-to-end:
    python scripts/04_train_gan.py --seed 0
    python scripts/04_train_gan.py --seed 1 --log-dir runs/gan_seed1
    python scripts/04_train_gan.py --seed 2

Smoke (validates the pipeline, NOT the model -- ~minutes):
    python scripts/04_train_gan.py --smoke

The smoke run uses very small total_iters / val_every, no AMP if no CUDA, and
a small batch so it terminates quickly even on a CPU. It still exercises the
full path through losses + monitors + validation MMD + ckpt save.

Each seed lives in its own log_dir (default `runs/gan_seed{seed}`). The
trainer dumps a `history.json`, a `config_snapshot.json`, periodic
`ckpt_<step>.pth`, and a `best.pth` selected by validation MMD.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from brob.data.dataset import (  # noqa: E402
    SPLIT_GAN_TRAIN,
    SPLIT_TIER1,
    RangeImageDataset,
)
from brob.train.train_gan import GANTrainer  # noqa: E402


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase-3 CVAE-WGAN-GP trainer")
    p.add_argument("--config", default=os.path.join(REPO_ROOT, "configs", "gan.yaml"))
    p.add_argument("--manifest",
                   default=os.path.join(REPO_ROOT, "data", "processed", "manifest.csv"))
    p.add_argument("--normalizer",
                   default=os.path.join(REPO_ROOT, "data", "processed", "normalizer.json"))
    p.add_argument("--seed", type=int, default=None,
                   help="Override config seed and log_dir.")
    p.add_argument("--log-dir", default=None,
                   help="Override config log_dir (otherwise runs/gan_seed{seed}).")
    p.add_argument("--total-iters", type=int, default=None,
                   help="Override total_iters from config.")
    p.add_argument("--val-every", type=int, default=None,
                   help="Override val_every (default 1000).")
    p.add_argument("--smoke", action="store_true",
                   help="Run a tiny end-to-end smoke training (no real conclusions).")
    return p.parse_args()


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def apply_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
        if args.log_dir is None:
            cfg["log_dir"] = os.path.join(REPO_ROOT, "runs", f"gan_seed{int(args.seed)}")
    if args.log_dir is not None:
        cfg["log_dir"] = args.log_dir
    if args.total_iters is not None:
        cfg["total_iters"] = int(args.total_iters)
    if args.val_every is not None:
        cfg["val_every"] = int(args.val_every)

    if args.smoke:
        cfg.update({
            "batch_size": 2,
            "total_iters": 8,
            "log_every": 1,
            "sample_every": 4,
            "ckpt_every": 4,
            "val_every": 4,
            "val_frames": 8,
            "n_critic": 1,
            "kl_warmup_steps": 4,
            "diversity_weight": 0.05,
            "diversity_n_z": 2,
            "mode_collapse_n_z": 2,
            "amp": torch.cuda.is_available(),
            "num_workers": 0,
            "log_dir": cfg.get("log_dir") or os.path.join(REPO_ROOT, "runs", "gan_smoke"),
        })

    return cfg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args)

    print("=== Phase-3 CVAE-WGAN-GP ===")
    print(f"device : {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"seed   : {cfg.get('seed')}")
    print(f"log_dir: {cfg.get('log_dir')}")
    print(f"iters  : {cfg.get('total_iters')}  val_every: {cfg.get('val_every')}")

    if not os.path.exists(args.manifest):
        raise SystemExit(
            f"manifest not found: {args.manifest}; run scripts/03_preprocess.py first"
        )
    if not os.path.exists(args.normalizer):
        raise SystemExit(
            f"normalizer not found: {args.normalizer}; run scripts/03_preprocess.py first"
        )

    train_ds = RangeImageDataset(
        args.manifest, split=SPLIT_GAN_TRAIN, normalizer=args.normalizer,
    )

    # Validation slice: held-out edge-case bins (Tier-1) -- gives the trainer
    # a real signal on whether sampled images match the kinematics-conditioned
    # geometry. Falls back to 'gan_train' if Tier-1 is empty (smoke setups).
    val_ds = None
    val_bin_ids: list[int] | None = None
    try:
        val_ds = RangeImageDataset(
            args.manifest, split=SPLIT_TIER1, normalizer=args.normalizer,
        )
        val_bin_ids = val_ds.manifest["bin_id"].astype(int).tolist()
    except ValueError as exc:
        print(f"[warn] Tier-1 split empty ({exc}); validation MMD disabled this run.")

    print(f"train frames: {len(train_ds)}    val frames: {len(val_ds) if val_ds else 0}")

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        num_workers=int(cfg.get("num_workers", 2)),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        persistent_workers=int(cfg.get("num_workers", 2)) > 0,
    )

    trainer = GANTrainer(
        dataloader=train_loader,
        config=cfg,
        val_dataset=val_ds,
        val_bin_ids=val_bin_ids,
    )
    summary = trainer.train()

    print("\n=== Phase-3 complete ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
