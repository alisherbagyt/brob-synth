"""Phase-2 multi-trajectory preprocessing driver (MASTER_PLAN section 8.6).

Inputs
------
- `data/raw/<env>/data_diff/<traj>/{lidar,imu,metadata}.zip` for every
  trajectory listed in `configs/data.yaml`.
- `configs/data.yaml`: projection grid, FOV, smoothing config.
- `configs/eval.yaml`: bin grid + b_rare_bin_ids.

Outputs
-------
- `data/processed/<env>/<traj>/range/<frame_id:06d>.npy` (one per frame)
- `data/processed/manifest.csv`           merged manifest with split tags
- `data/processed/normalizer.json`        z-score (mean, std) on GAN-train
- `data/processed/b_rare_bin_ids.json`    copy of the locked B_rare list
- `data/processed/preprocess_summary.json` per-split row counts + sanity stats

Usage
-----
    python scripts/03_preprocess.py
    python scripts/03_preprocess.py --max-frames 50           # smoke / dry-run
    python scripts/03_preprocess.py --skip-existing-images    # resume mode
    python scripts/03_preprocess.py --only downtown/p1000     # one traj only
    python scripts/03_preprocess.py --no-images               # poses + manifest only

Acceptance gates (master plan section 8.7)
------------------------------------------
- pytest passes (run separately)
- manifest.csv exists with the expected columns
- no NaNs in vx, omega
- per-split counts logged in preprocess_summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import yaml

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from brob.data.conditioning import (  # noqa: E402
    _load_smoothing_config,
    build_manifest,
    compute_velocities,
)
from brob.data.ingest import (  # noqa: E402
    _check_v1_flat_layout,
    iter_lidar_frames,
    list_trajectories,
    load_metadata,
)
from brob.data.normalizer import CondNormalizer  # noqa: E402
from brob.data.projection import (  # noqa: E402
    load_projection_config,
    project_to_range_image,
)
from brob.data.splits import (  # noqa: E402
    SPLIT_GAN_TRAIN,
    SPLIT_TIER1,
    SPLIT_TIER2,
    assign_splits_dataframe,
    load_b_rare,
    load_bin_spec,
    load_trajectory_roles,
    split_summary,
)


# ---------------------------------------------------------------------------
# Driver helpers
# ---------------------------------------------------------------------------

def _output_range_dir(proc_dir: str, env: str, traj: str) -> str:
    return os.path.join(proc_dir, env, traj, "range")


def _project_one_trajectory(
    raw_dir: str, proc_dir: str, env: str, traj: str,
    proj_cfg: dict[str, Any],
    smoothing: dict[str, Any],
    pose_dt: float,
    max_frames: int | None,
    skip_existing_images: bool,
    do_images: bool,
) -> pd.DataFrame:
    """Project every LiDAR frame of one trajectory into a range image, then
    return the per-frame manifest with kinematic features.
    """
    range_dir = _output_range_dir(proc_dir, env, traj)
    os.makedirs(range_dir, exist_ok=True)

    print(f"\n--- {env}/{traj} ---")
    md = load_metadata(raw_dir, env=env, traj=traj)
    print(f"  pose rows: {len(md)}")

    lidar_frame_ids: list[int] = []
    if do_images:
        t0 = time.time()
        n_written = 0
        n_skipped = 0
        for frame_id, cloud in iter_lidar_frames(raw_dir, env=env, traj=traj):
            if max_frames is not None and len(lidar_frame_ids) >= max_frames:
                break
            out_path = os.path.join(range_dir, f"{frame_id:06d}.npy")
            if skip_existing_images and os.path.exists(out_path):
                lidar_frame_ids.append(frame_id)
                n_skipped += 1
                continue
            img = project_to_range_image(
                cloud,
                H=proj_cfg["H"], W=proj_cfg["W"],
                fov_up_deg=proj_cfg["fov_up_deg"],
                fov_down_deg=proj_cfg["fov_down_deg"],
                max_range=proj_cfg["max_range"],
                min_range=proj_cfg["min_range"],
            )
            np.save(out_path, img.astype(np.float32))
            lidar_frame_ids.append(frame_id)
            n_written += 1
            if (n_written + n_skipped) % 500 == 0:
                print(f"    [info] {n_written + n_skipped} frames "
                      f"({n_written} written, {n_skipped} skipped) "
                      f"in {time.time()-t0:.1f}s")
        print(f"  projected: {n_written} new, {n_skipped} skipped "
              f"in {time.time()-t0:.1f}s")
    else:
        # No-images mode -- discover frame ids by listing the existing range
        # directory; useful for re-building manifest only.
        existing = sorted([f for f in os.listdir(range_dir) if f.endswith(".npy")])
        lidar_frame_ids = [int(os.path.splitext(f)[0]) for f in existing]
        print(f"  no-images mode: re-using {len(lidar_frame_ids)} pre-existing frames")

    if not lidar_frame_ids:
        print(f"  [warn] no frames produced for {env}/{traj}; skipping")
        return pd.DataFrame()

    # Align metadata length to actual frame count, same logic as v1 prepro:
    # if the LiDAR yields fewer frames than poses, take the first N rows.
    if len(lidar_frame_ids) != len(md):
        print(f"  [warn] frame/pose mismatch lidar={len(lidar_frame_ids)} "
              f"poses={len(md)}; aligning to min")
        n = min(len(lidar_frame_ids), len(md))
        md = md.iloc[:n].copy()
        lidar_frame_ids = lidar_frame_ids[:n]
    md = md.copy()
    md["frame_id"] = lidar_frame_ids

    md = compute_velocities(md, dt=pose_dt, smoothing=smoothing)
    manifest = build_manifest(md, range_dir=range_dir, env=env, traj=traj)
    print(f"  manifest rows: {len(manifest)}")
    return manifest


def _emit_summary(proc_dir: str, manifest: pd.DataFrame,
                  normalizer: CondNormalizer,
                  proj_cfg: dict[str, Any],
                  b_rare: set[int]) -> dict[str, Any]:
    summary = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_total_frames": int(len(manifest)),
        "per_split_counts": split_summary(manifest).to_dict(orient="records"),
        "per_traj_counts": (manifest.groupby(["env", "traj"], as_index=False)
                            .size()
                            .rename(columns={"size": "n_frames"})
                            .to_dict(orient="records")),
        "vx_stats": {
            "mean": float(manifest["vx"].mean()),
            "std": float(manifest["vx"].std()),
            "min": float(manifest["vx"].min()),
            "max": float(manifest["vx"].max()),
        },
        "omega_stats": {
            "mean": float(manifest["omega"].mean()),
            "std": float(manifest["omega"].std()),
            "min": float(manifest["omega"].min()),
            "max": float(manifest["omega"].max()),
        },
        "normalizer": normalizer.to_dict(),
        "projection_config": proj_cfg,
        "n_b_rare": int(len(b_rare)),
    }
    out_path = os.path.join(proc_dir, "preprocess_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=os.path.join(_REPO_ROOT, "data", "raw"))
    ap.add_argument("--proc-dir", default=os.path.join(_REPO_ROOT, "data", "processed"))
    ap.add_argument("--data-config", default=os.path.join(_REPO_ROOT, "configs", "data.yaml"))
    ap.add_argument("--eval-config", default=os.path.join(_REPO_ROOT, "configs", "eval.yaml"))
    ap.add_argument("--max-frames", type=int, default=None,
                    help="Cap LiDAR frames per trajectory; useful for smoke runs.")
    ap.add_argument("--skip-existing-images", action="store_true",
                    help="Don't re-project frames whose .npy already exists.")
    ap.add_argument("--no-images", action="store_true",
                    help="Re-build manifest from existing .npy files; no projection.")
    ap.add_argument("--only", nargs="*", default=None,
                    help="Restrict to one or more 'env/traj' specs, e.g. 'downtown/p1000'.")
    args = ap.parse_args()

    print(f"=== Phase-2 multi-trajectory preprocess ===")
    print(f"raw_dir : {args.raw_dir}")
    print(f"proc_dir: {args.proc_dir}")

    _check_v1_flat_layout(args.raw_dir)

    proj_cfg = load_projection_config(args.data_config)
    smoothing = _load_smoothing_config()
    with open(args.data_config, "r") as f:
        data_cfg = yaml.safe_load(f)
    pose_dt = float(data_cfg.get("pose_dt", 0.1))

    bin_spec = load_bin_spec(args.eval_config)
    b_rare = load_b_rare(args.eval_config)
    roles = load_trajectory_roles(args.data_config)
    print(f"projection cfg: H={proj_cfg['H']} W={proj_cfg['W']} "
          f"FOV=[{proj_cfg['fov_down_deg']:.1f}, {proj_cfg['fov_up_deg']:.1f}] deg")
    print(f"bin grid: {bin_spec.n_bins_vx} x {bin_spec.n_bins_omega} "
          f"= {bin_spec.n_bins} bins; |B_rare|={len(b_rare)}")

    discovered = list_trajectories(args.raw_dir)
    if not discovered:
        print(f"[ERROR] No trajectories under {args.raw_dir}.")
        return 2

    if args.only:
        wanted = set()
        for spec in args.only:
            parts = spec.replace("\\", "/").split("/")
            if len(parts) != 2:
                print(f"[ERROR] --only expects 'env/traj' spec, got {spec!r}")
                return 2
            wanted.add((parts[0], parts[1]))
        discovered = [(e, t) for (e, t) in discovered if (e, t) in wanted]

    print(f"will process {len(discovered)} trajectories: " +
          ", ".join(f"{e}/{t}" for e, t in discovered))

    os.makedirs(args.proc_dir, exist_ok=True)
    pieces: list[pd.DataFrame] = []
    for env, traj in discovered:
        if (env, traj) not in roles:
            print(f"[warn] {env}/{traj} not listed in configs/data.yaml -- skipping")
            continue
        m = _project_one_trajectory(
            raw_dir=args.raw_dir,
            proc_dir=args.proc_dir,
            env=env, traj=traj,
            proj_cfg=proj_cfg,
            smoothing=smoothing,
            pose_dt=pose_dt,
            max_frames=args.max_frames,
            skip_existing_images=args.skip_existing_images,
            do_images=not args.no_images,
        )
        if not m.empty:
            pieces.append(m)

    if not pieces:
        print("[ERROR] No manifest produced. Check --only / --no-images flags.")
        return 3

    print("\n--- Merging ---")
    manifest = pd.concat(pieces, ignore_index=True)

    # Sanity: no NaN in vx/omega
    n_nan_vx = int(manifest["vx"].isna().sum())
    n_nan_om = int(manifest["omega"].isna().sum())
    if n_nan_vx + n_nan_om > 0:
        print(f"[warn] dropping {n_nan_vx + n_nan_om} rows with NaN vx/omega")
        manifest = manifest.dropna(subset=["vx", "omega"]).reset_index(drop=True)

    # Bin + split assignment (deterministic).
    manifest = assign_splits_dataframe(manifest,
                                       roles=roles,
                                       b_rare=b_rare,
                                       bin_spec=bin_spec)

    # Normalizer fitted on GAN-train ONLY, then applied to every row.
    pool = manifest[manifest["split"] == SPLIT_GAN_TRAIN]
    if len(pool) == 0:
        print("[ERROR] gan_train pool is empty; cannot fit normalizer.")
        return 4
    normalizer = CondNormalizer.fit(pool)
    manifest = normalizer.apply_to_dataframe(manifest)

    # Write outputs.
    manifest_path = os.path.join(args.proc_dir, "manifest.csv")
    cols = ["env", "traj", "frame_id", "range_path",
            "vx", "omega", "vx_z", "omega_z",
            "vx_raw", "omega_raw", "vx_smooth", "omega_smooth",
            "height", "bin_id", "split"]
    cols = [c for c in cols if c in manifest.columns]
    manifest = manifest[cols]
    manifest.to_csv(manifest_path, index=False)
    print(f"\nWrote {manifest_path} ({len(manifest)} rows)")

    norm_path = os.path.join(args.proc_dir, "normalizer.json")
    normalizer.save(norm_path)
    print(f"Wrote {norm_path}")

    b_rare_path = os.path.join(args.proc_dir, "b_rare_bin_ids.json")
    with open(b_rare_path, "w") as f:
        json.dump({"b_rare_bin_ids": sorted(int(b) for b in b_rare)}, f, indent=2)
    print(f"Wrote {b_rare_path}")

    summary = _emit_summary(args.proc_dir, manifest, normalizer, proj_cfg, b_rare)
    print(f"Wrote {os.path.join(args.proc_dir, 'preprocess_summary.json')}")

    print("\n=== Phase-2 SUMMARY ===")
    print(f"Total frames: {summary['n_total_frames']}")
    for r in summary["per_split_counts"]:
        print(f"  {r['split']:<18s} {r['n_frames']:>6d}")
    print(f"vx   stats: mean={summary['vx_stats']['mean']:+.3f} "
          f"std={summary['vx_stats']['std']:.3f} "
          f"min={summary['vx_stats']['min']:+.3f} "
          f"max={summary['vx_stats']['max']:+.3f}")
    print(f"om   stats: mean={summary['omega_stats']['mean']:+.3f} "
          f"std={summary['omega_stats']['std']:.3f} "
          f"min={summary['omega_stats']['min']:+.3f} "
          f"max={summary['omega_stats']['max']:+.3f}")
    print(f"normalizer: mean={normalizer.mean.tolist()} std={normalizer.std.tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
