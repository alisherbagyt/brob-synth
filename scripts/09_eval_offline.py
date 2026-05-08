"""Phase-5 offline policy evaluation -- Tier-1 + Tier-2 (MASTER_PLAN section 11.3).

Loads every (mode, seed) checkpoint produced by scripts/08_train_policy.py,
predicts on the Tier-1 (held-out edge-case bins) and Tier-2 (unseen
environment) splits, and writes:

    results/tier1_per_bin_loss.csv   <- one row per (config, seed, bin_id, frame)
    results/tier1_perframe.csv       <- alias of the above for clarity
    results/tier1_per_bin_summary.csv  <- one row per (config, seed, bin_id) w/ CIs
    results/tier1_b_rare_aggregate.csv <- aggregate over B_rare with bootstrap CI
    results/tier2_per_frame_loss.csv <- one row per (config, seed, frame)
    results/tier2_summary.csv        <- one row per (config, seed) w/ CI
    results/phase5_acceptance.json   <- structured acceptance check

Run:
    python scripts/09_eval_offline.py
    python scripts/09_eval_offline.py --modes real real_plus_synth
    python scripts/09_eval_offline.py --runs-dir runs/ablation_resnet18

The script auto-discovers `runs/policy_<mode>_seed<N>/best.pth` for each
mode in policy.yaml. Missing runs are listed under
`results/phase5_acceptance.json["missing_runs"]`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from brob.data.dataset import RangeImageDataset, SPLIT_TIER1, SPLIT_TIER2  # noqa: E402
from brob.data.splits import load_b_rare  # noqa: E402
from brob.eval.policy_eval import (  # noqa: E402
    per_frame_loss,
    predictions_dataframe,
)
from brob.eval.stats import (  # noqa: E402
    aggregate_per_bin,
    bootstrap_ci_diff,
    bootstrap_ci_mean,
)
from brob.models.policy import build_policy  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _resolve_device(name: str | None) -> torch.device:
    name = (name or "auto").lower()
    if name == "cuda":
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _discover_runs(
    runs_dir: str,
    modes: list[str],
    seeds: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    found: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    for mode in modes:
        for seed in seeds:
            run_dir = os.path.join(runs_dir, f"policy_{mode}_seed{seed}")
            ckpt = os.path.join(run_dir, "best.pth")
            if os.path.exists(ckpt):
                found.append({"mode": mode, "seed": int(seed),
                              "ckpt": ckpt, "run_dir": run_dir})
            else:
                missing.append({"mode": mode, "seed": int(seed),
                                "expected": ckpt})
    return found, missing


def _load_policy(ckpt_path: str, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = state.get("config", {})
    policy = build_policy(
        arch=str(cfg.get("arch", "small_cnn")),
        in_ch=int(cfg.get("in_ch", 1)),
        dropout=float(cfg.get("dropout", 0.0)),
    ).to(device)
    policy.load_state_dict(state["policy"])
    policy.eval()
    return policy, state


def _build_eval_dataset(split: str, manifest: str, normalizer: str,
                         repo_root: str) -> tuple[RangeImageDataset, np.ndarray, np.ndarray]:
    """Build a Phase-5 eval dataset and return (ds, targets[N,2], bin_ids[N])."""
    ds = RangeImageDataset(
        manifest_csv=manifest,
        split=split,
        normalizer=normalizer,
        normalize_cond=False,            # we want physical units in cond tensors
        normalize_image=True,
    )
    targ = ds.manifest[["vx", "omega"]].to_numpy().astype(np.float32)
    if "bin_id" in ds.manifest.columns:
        bins = ds.manifest["bin_id"].to_numpy().astype(np.int64)
    else:
        bins = np.full(len(ds), -1, dtype=np.int64)
    return ds, targ, bins


# ---------------------------------------------------------------------------
# Eval loops
# ---------------------------------------------------------------------------

def run_tier1(
    runs_found: list[dict[str, Any]],
    manifest: str,
    normalizer: str,
    repo_root: str,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 0,
    smooth_l1_beta: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Per-frame, per-bin, and B_rare-aggregate Tier-1 evaluation."""
    ds, targets, bins = _build_eval_dataset(SPLIT_TIER1, manifest, normalizer, repo_root)
    print(f"[Tier-1] {len(ds)} frames across {len(np.unique(bins))} bins")

    long_rows: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    aggregate_per_seed: dict[str, list[float]] = {}

    for run in runs_found:
        policy, _state = _load_policy(run["ckpt"], device=device)
        out = per_frame_loss(
            policy=policy, dataset=ds, targets=targets,
            bin_ids=bins.tolist(),
            batch_size=batch_size, device=device,
            num_workers=num_workers, amp=(device.type == "cuda"),
            beta=smooth_l1_beta,
        )
        df_long = predictions_dataframe(
            config=str(run["mode"]),
            seed=int(run["seed"]),
            bin_ids=bins,
            losses=out["losses"],
            vx_loss=out["vx_loss"],
            om_loss=out["om_loss"],
            preds=out["preds"],
            targets=targets,
        )
        long_rows.append(df_long)
        # per-bin CI summary
        per_bin = aggregate_per_bin(list(zip(bins.tolist(),
                                             out["losses"].tolist())))
        for bid, blob in per_bin.items():
            summary_rows.append({
                "config": run["mode"], "seed": int(run["seed"]),
                "bin_id": int(bid), "n": int(blob["n"]),
                "loss_mean": float(blob["mean"]),
                "loss_lo": float(blob["lo"]),
                "loss_hi": float(blob["hi"]),
            })
        aggregate_per_seed.setdefault(run["mode"], []).extend(out["losses"].tolist())
        del policy
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df_long = pd.concat(long_rows, ignore_index=True) if long_rows else pd.DataFrame()
    df_summary = pd.DataFrame(summary_rows)

    # B_rare aggregate per config
    b_rare = set(load_b_rare())
    df_brare = df_long[df_long["bin_id"].isin(b_rare)] if not df_long.empty else df_long
    rows_brare: list[dict[str, Any]] = []
    aggregates: dict[str, dict[str, Any]] = {}
    for cfg in sorted(df_brare["config"].unique()) if not df_brare.empty else []:
        sub = df_brare[df_brare["config"] == cfg]["loss"].to_numpy()
        ci = bootstrap_ci_mean(sub, seed=42)
        rows_brare.append({"config": cfg, **ci})
        aggregates[cfg] = ci

    aggregate_obj = {
        "b_rare_size": int(len(b_rare)),
        "n_frames_b_rare_total": int(len(df_brare)) if not df_brare.empty else 0,
        "per_config": aggregates,
    }
    return df_long, df_summary, {"aggregate_b_rare": aggregate_obj,
                                  "df_brare": df_brare}


def run_tier2(
    runs_found: list[dict[str, Any]],
    manifest: str,
    normalizer: str,
    repo_root: str,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 0,
    smooth_l1_beta: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-frame Tier-2 evaluation across the unseen environment."""
    ds, targets, bins = _build_eval_dataset(SPLIT_TIER2, manifest, normalizer, repo_root)
    print(f"[Tier-2] {len(ds)} frames")

    long_rows: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []
    for run in runs_found:
        policy, _state = _load_policy(run["ckpt"], device=device)
        out = per_frame_loss(
            policy=policy, dataset=ds, targets=targets,
            bin_ids=bins.tolist(),
            batch_size=batch_size, device=device,
            num_workers=num_workers, amp=(device.type == "cuda"),
            beta=smooth_l1_beta,
        )
        df_long = predictions_dataframe(
            config=str(run["mode"]),
            seed=int(run["seed"]),
            bin_ids=bins,
            losses=out["losses"],
            vx_loss=out["vx_loss"],
            om_loss=out["om_loss"],
            preds=out["preds"],
            targets=targets,
        )
        long_rows.append(df_long)

        ci = bootstrap_ci_mean(out["losses"].tolist(), seed=43 + int(run["seed"]))
        summary_rows.append({
            "config": str(run["mode"]),
            "seed": int(run["seed"]),
            "n": int(ci["n"]),
            "loss_mean": float(ci["mean"]),
            "loss_lo": float(ci["lo"]),
            "loss_hi": float(ci["hi"]),
        })
        del policy
        if device.type == "cuda":
            torch.cuda.empty_cache()
    df_long = pd.concat(long_rows, ignore_index=True) if long_rows else pd.DataFrame()
    df_summary = pd.DataFrame(summary_rows)
    return df_long, df_summary


def acceptance_block(
    tier1_aggregate: dict[str, Any],
    df_tier1: pd.DataFrame,
    runs_found: list[dict[str, Any]],
    runs_missing: list[dict[str, Any]],
) -> dict[str, Any]:
    """Phase-5 acceptance summary (MASTER_PLAN section 11.4)."""
    found_pairs = {(r["mode"], int(r["seed"])) for r in runs_found}

    expected_modes = {"real", "synth", "real_plus_synth"}
    expected_seeds = {0, 1, 2}
    expected_pairs = {(m, s) for m in expected_modes for s in expected_seeds}
    n_expected = len(expected_pairs)
    n_found = len(found_pairs & expected_pairs)

    per_cfg = tier1_aggregate.get("per_config", {})
    real_ci = per_cfg.get("real")
    rps_ci = per_cfg.get("real_plus_synth")
    diff_blob: dict[str, float] | None = None
    if real_ci is not None and rps_ci is not None and not df_tier1.empty:
        b_rare = set(load_b_rare())
        df_brare = df_tier1[df_tier1["bin_id"].isin(b_rare)]
        a = df_brare[df_brare["config"] == "real_plus_synth"]["loss"].to_numpy()
        b = df_brare[df_brare["config"] == "real"]["loss"].to_numpy()
        # Smooth-L1 is a loss -- diff < 0 means real_plus_synth beats real.
        diff_blob = bootstrap_ci_diff(a, b, seed=44)

    return {
        "expected_runs": n_expected,
        "found_runs": n_found,
        "all_runs_present": bool(n_found == n_expected),
        "missing_runs": runs_missing,
        "tier1_b_rare_per_config": per_cfg,
        "tier1_b_rare_diff_real_plus_synth_minus_real": diff_blob,
        "tier1_b_rare_size": tier1_aggregate.get("b_rare_size"),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase-5 offline Tier-1 + Tier-2 eval")
    ap.add_argument("--config", default=os.path.join(REPO_ROOT, "configs", "policy.yaml"))
    ap.add_argument("--manifest", default=os.path.join(REPO_ROOT, "data", "processed", "manifest.csv"))
    ap.add_argument("--normalizer", default=os.path.join(REPO_ROOT, "data", "processed", "normalizer.json"))
    ap.add_argument("--runs-dir", default=os.path.join(REPO_ROOT, "runs"))
    ap.add_argument("--output-dir", default=os.path.join(REPO_ROOT, "results"))
    ap.add_argument("--modes", nargs="*", default=None,
                    help="Subset of modes to evaluate (default: from policy.yaml).")
    ap.add_argument("--seeds", nargs="*", type=int, default=None,
                    help="Subset of seeds to evaluate (default: from policy.yaml).")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--smooth-l1-beta", type=float, default=1.0)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = _load_yaml(args.config)
    modes = args.modes or list(cfg.get("modes", ["real", "synth", "real_plus_synth"]))
    seeds = args.seeds or [int(s) for s in cfg.get("seeds", [0, 1, 2])]

    runs_found, runs_missing = _discover_runs(args.runs_dir, modes, seeds)
    if not runs_found:
        raise SystemExit(
            f"no policy checkpoints under {args.runs_dir}. "
            f"Run scripts/08_train_policy.py first."
        )

    print(f"=== Phase-5 offline eval: {len(runs_found)} runs, {len(runs_missing)} missing ===")
    for r in runs_found:
        print(f"  + {r['mode']:>16s}  seed={r['seed']}  ckpt={r['ckpt']}")
    for r in runs_missing:
        print(f"  - missing: mode={r['mode']:>16s}  seed={r['seed']}  expected={r['expected']}")

    device = _resolve_device(args.device)
    print(f"Device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Tier-1
    df_t1, df_t1_summary, t1_blob = run_tier1(
        runs_found=runs_found,
        manifest=args.manifest, normalizer=args.normalizer,
        repo_root=REPO_ROOT, device=device,
        batch_size=int(args.batch_size), num_workers=int(args.num_workers),
        smooth_l1_beta=float(args.smooth_l1_beta),
    )
    if not df_t1.empty:
        df_t1.to_csv(os.path.join(args.output_dir, "tier1_per_bin_loss.csv"), index=False)
        df_t1.to_csv(os.path.join(args.output_dir, "tier1_perframe.csv"), index=False)
    if not df_t1_summary.empty:
        df_t1_summary.to_csv(os.path.join(args.output_dir, "tier1_per_bin_summary.csv"),
                              index=False)
    pd.DataFrame([
        {"config": k, **v}
        for k, v in t1_blob["aggregate_b_rare"].get("per_config", {}).items()
    ]).to_csv(os.path.join(args.output_dir, "tier1_b_rare_aggregate.csv"), index=False)

    # Tier-2
    df_t2, df_t2_summary = run_tier2(
        runs_found=runs_found,
        manifest=args.manifest, normalizer=args.normalizer,
        repo_root=REPO_ROOT, device=device,
        batch_size=int(args.batch_size), num_workers=int(args.num_workers),
        smooth_l1_beta=float(args.smooth_l1_beta),
    )
    if not df_t2.empty:
        df_t2.to_csv(os.path.join(args.output_dir, "tier2_per_frame_loss.csv"), index=False)
    if not df_t2_summary.empty:
        df_t2_summary.to_csv(os.path.join(args.output_dir, "tier2_summary.csv"), index=False)

    # Acceptance
    accept = acceptance_block(
        tier1_aggregate=t1_blob["aggregate_b_rare"],
        df_tier1=df_t1,
        runs_found=runs_found,
        runs_missing=runs_missing,
    )
    accept_path = os.path.join(args.output_dir, "phase5_acceptance.json")
    with open(accept_path, "w") as f:
        json.dump(accept, f, indent=2)

    # Human-readable print
    print("\n=== Phase-5 acceptance summary ===")
    print(f"Runs found:     {accept['found_runs']}/{accept['expected_runs']}")
    if accept["missing_runs"]:
        for r in accept["missing_runs"]:
            print(f"  missing: {r['mode']} seed={r['seed']}")
    print(f"\nTier-1 B_rare aggregate (mean smooth-L1 +/- 95 % CI):")
    for cfg_name, blob in (accept.get("tier1_b_rare_per_config") or {}).items():
        print(f"  {cfg_name:<20s}  mean={blob['mean']:.5f}  CI=[{blob['lo']:.5f}, {blob['hi']:.5f}]"
              f"  n={blob['n']}")
    diff = accept.get("tier1_b_rare_diff_real_plus_synth_minus_real")
    if diff is not None:
        sign = "<" if diff["hi"] < 0 else (">" if diff["lo"] > 0 else "=")
        print(f"\nDiff(real_plus_synth - real): mean={diff['diff']:.5f}  "
              f"CI=[{diff['lo']:.5f}, {diff['hi']:.5f}]")
        if diff["hi"] < 0:
            verdict = "policy_real_plus_synth STRICTLY BEATS policy_real on B_rare (CI < 0)"
        elif diff["lo"] > 0:
            verdict = "policy_real_plus_synth IS WORSE than policy_real on B_rare (CI > 0)"
        else:
            verdict = ("policy_real_plus_synth is INDISTINGUISHABLE from policy_real on B_rare "
                       "(CI overlaps 0)")
        print(f"Verdict: {verdict}")
    print(f"\nWrote -> {accept_path}")
    return 0 if accept["all_runs_present"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
