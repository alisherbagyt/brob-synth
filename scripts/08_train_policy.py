"""Phase-5 policy training driver (MASTER_PLAN section 11).

Single-run CLI:

    python scripts/08_train_policy.py --mode real            --seed 0
    python scripts/08_train_policy.py --mode synth           --seed 0
    python scripts/08_train_policy.py --mode real_plus_synth --seed 0

Multi-run convenience:

    python scripts/08_train_policy.py --all                    # 9 runs
    python scripts/08_train_policy.py --all --arch resnet18    # ablation, 9 runs

Each run writes:
    runs/policy_<mode>_seed<N>/
        best.pth          -- best (lowest) val-loss checkpoint
        last.pth          -- final-epoch checkpoint
        history.json      -- per-epoch metrics
        summary.json      -- one-line headline numbers
        config_snapshot.json
        events.out.*      -- TensorBoard
And a roll-up file at:
    results/phase5_train_summary.csv (one row per run; appended on each call)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import pandas as pd
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from brob.train.train_policy import train_one_run, VALID_MODES  # noqa: E402


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase-5 policy trainer")
    ap.add_argument("--config", default=os.path.join(REPO_ROOT, "configs", "policy.yaml"))
    ap.add_argument("--mode", choices=VALID_MODES, default=None,
                    help="Single-run mode. Mutually exclusive with --all.")
    ap.add_argument("--seed", type=int, default=None,
                    help="Single-run seed. Mutually exclusive with --all.")
    ap.add_argument("--all", action="store_true",
                    help="Run every (mode, seed) pair in policy.yaml.")
    ap.add_argument("--arch", choices=["small_cnn", "resnet18"], default=None,
                    help="Override policy arch from policy.yaml.")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="Tiny end-to-end run (1 epoch, batch 4); for CI smoke.")
    ap.add_argument("--log-dir", default=None,
                    help="Override the run directory; only valid with single-run mode.")
    ap.add_argument("--output", default=None,
                    help="Override the roll-up CSV path; default results/phase5_train_summary.csv")
    return ap.parse_args()


def _apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.arch is not None:
        cfg["arch"] = str(args.arch)
    if args.epochs is not None:
        cfg["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        cfg["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        cfg["lr"] = float(args.lr)
    if args.smoke:
        cfg.update({
            "epochs": 1,
            "batch_size": 4,
            "val_min_frames": 16,
            "val_fraction": 0.2,
            "early_stopping_patience": 0,
            "log_every": 0,
            "num_workers": 0,
        })
    return cfg


def _append_summary(csv_path: str, row: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df_row = pd.DataFrame([row])
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        # Replace any existing (mode, seed, arch) row to keep the table tidy.
        keys = ["mode", "seed", "arch"]
        if all(k in df.columns for k in keys):
            mask = ~((df["mode"] == row["mode"])
                     & (df["seed"] == row["seed"])
                     & (df["arch"] == row["arch"]))
            df = df[mask]
        df = pd.concat([df, df_row], ignore_index=True)
    else:
        df = df_row
    df.to_csv(csv_path, index=False)


def main() -> int:
    args = parse_args()
    cfg = _load_yaml(args.config)
    cfg = _apply_cli_overrides(cfg, args)

    if args.all and (args.mode is not None or args.seed is not None):
        raise SystemExit("--all is mutually exclusive with --mode / --seed")
    if not args.all and (args.mode is None or args.seed is None):
        raise SystemExit("either pass --all OR (--mode AND --seed)")

    rolling_csv = (os.path.abspath(args.output)
                   if args.output
                   else os.path.join(REPO_ROOT, "results", "phase5_train_summary.csv"))

    runs: list[tuple[str, int]] = (
        [(m, s) for m in cfg.get("modes", VALID_MODES) for s in cfg.get("seeds", [0, 1, 2])]
        if args.all else [(args.mode, int(args.seed))]
    )

    grand_t0 = time.time()
    summaries: list[dict[str, Any]] = []
    for i, (mode, seed) in enumerate(runs, 1):
        print(f"\n=== ({i}/{len(runs)}) Phase-5 train: mode={mode}  seed={seed}  arch={cfg.get('arch')} ===")
        run_t0 = time.time()
        log_dir_override = args.log_dir if (not args.all) else None
        summary = train_one_run(
            mode=mode, seed=int(seed),
            config=cfg, repo_root=REPO_ROOT,
            log_dir_override=log_dir_override,
        )
        summary["run_seconds"] = float(time.time() - run_t0)
        summary["arch"] = str(cfg.get("arch", "small_cnn"))
        summaries.append(summary)
        _append_summary(rolling_csv, {
            "mode": summary["mode"],
            "seed": summary["seed"],
            "arch": summary["arch"],
            "n_train": summary["n_train"],
            "n_val": summary["n_val"],
            "n_params": summary["n_params"],
            "best_epoch": summary["best_epoch"],
            "best_val_loss": summary["best_val_loss"],
            "final_train_loss": summary["final_train_loss"],
            "final_val_loss": summary["final_val_loss"],
            "epochs_completed": summary["epochs_completed"],
            "run_seconds": summary["run_seconds"],
            "log_dir": summary["log_dir"],
            "device": summary["device"],
        })
        print(json.dumps({
            "mode": summary["mode"],
            "seed": summary["seed"],
            "best_val_loss": summary["best_val_loss"],
            "best_epoch": summary["best_epoch"],
            "run_seconds": summary["run_seconds"],
        }, indent=2))

    elapsed = time.time() - grand_t0
    print(f"\n=== {len(runs)} run(s) complete in {elapsed/60:.2f} min ===")
    print(f"Roll-up CSV: {rolling_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
