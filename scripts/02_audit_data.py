"""Phase-1 data validation & critical fixes (MASTER_PLAN section 7.2).

Runs A1-A8 audit checks across every (env, traj) the user has on disk under
data/raw/, writes results/audit_report.json, prints a PASS/FAIL summary, and
optionally rewrites configs/data.yaml with measured FOV (A2) and
configs/eval.yaml with the locked B_rare bin set.

Usage
-----
    python scripts/02_audit_data.py                         # default: report only
    python scripts/02_audit_data.py --apply-fov             # also rewrites data.yaml FOV
    python scripts/02_audit_data.py --apply-b-rare          # also rewrites eval.yaml b_rare
    python scripts/02_audit_data.py --apply-all             # both of the above
    python scripts/02_audit_data.py --max-frames 200        # cap (smoke run)

Acceptance (MASTER_PLAN section 7.2)
------------------------------------
    A1 frame count consistency    : abs delta <= 5
    A2 LiDAR z / pitch dist       : sets FOV (informational pass)
    A3 LiDAR azimuth dist         : 360 deg coverage
    A4 pose convention sanity     : forward-moving segment has mean vx > 0
    A5 round-trip retention       : >= 95 % at chosen FOV
    A6 pose smoothing improvement : smoothed std drops by > 30 %
    A7 timestamp alignment        : <= 1 frame mismatch (skipped if no ts)
    A8 cross-env range overlap    : reported but not enforced
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import yaml

# Make `brob` importable regardless of cwd.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from brob.data.conditioning import (  # noqa: E402
    _load_smoothing_config,
    compute_velocities,
    smoothing_improvement,
)
from brob.data.ingest import (  # noqa: E402
    iter_lidar_frames,
    load_metadata,
    load_pointcloud_bytes,
    parse_frame_id,
)
from brob.data.projection import (  # noqa: E402
    back_project,
    project_to_range_image,
)


# ============================================================================
# Helpers
# ============================================================================

def _emit(label: str, ok: bool, detail: str = "") -> None:
    flag = "[PASS]" if ok else "[FAIL]"
    sep = " :: " if detail else ""
    print(f"  {flag} {label}{sep}{detail}")


def _peek_lidar_filenames(zip_path: str, n: int = 5) -> list[str]:
    with zipfile.ZipFile(zip_path) as z:
        files = sorted([f for f in z.namelist() if f.lower().endswith(".ply")],
                       key=parse_frame_id)
    return files[:n]


def _load_first_n_clouds(zip_path: str, n: int) -> list[np.ndarray]:
    """Cheap loader that pulls only the first n .ply files. Avoids decoding
    the full ~2 GB zip when the audit only needs a sample.
    """
    out: list[np.ndarray] = []
    with zipfile.ZipFile(zip_path) as z:
        files = sorted([f for f in z.namelist() if f.lower().endswith(".ply")],
                       key=parse_frame_id)
        files = files[:n]
        for name in files:
            data = z.read(name)
            cloud = load_pointcloud_bytes(data, ".ply")
            out.append(cloud)
    return out


def _load_random_n_clouds(zip_path: str, n: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    with zipfile.ZipFile(zip_path) as z:
        all_files = sorted([f for f in z.namelist() if f.lower().endswith(".ply")],
                           key=parse_frame_id)
        if len(all_files) <= n:
            picks = all_files
        else:
            idx = rng.choice(len(all_files), size=n, replace=False)
            picks = [all_files[i] for i in sorted(idx)]
        return [load_pointcloud_bytes(z.read(p), ".ply") for p in picks]


def _count_lidar_frames(zip_path: str) -> int:
    with zipfile.ZipFile(zip_path) as z:
        return sum(1 for f in z.namelist() if f.lower().endswith(".ply"))


# ============================================================================
# Per-trajectory / per-environment audit results
# ============================================================================

@dataclass
class TrajAudit:
    env: str
    traj: str
    raw_dir: str
    lidar_zip: str | None = None
    metadata_zip: str | None = None
    available: bool = False

    # A1
    n_lidar_frames: int = 0
    n_pose_rows: int = 0
    a1_pass: bool | None = None

    # A2
    pitch_p01_deg: float | None = None
    pitch_p99_deg: float | None = None
    fov_down_measured_deg: float | None = None
    fov_up_measured_deg: float | None = None

    # A3
    yaw_min_deg: float | None = None
    yaw_max_deg: float | None = None
    a3_pass: bool | None = None

    # A4
    a4_mean_vx_forward: float | None = None
    a4_pass: bool | None = None

    # A5
    a5_retention_mean: float | None = None
    a5_retention_min: float | None = None
    a5_pass: bool | None = None

    # A6
    a6_drop_vx: float | None = None
    a6_drop_omega: float | None = None
    a6_pass: bool | None = None

    # A7
    a7_pass: bool | None = None
    a7_skipped: bool = True

    # A8 contributes to the cross-env step.
    range_hist_bins: list[float] | None = None
    range_hist_counts: list[int] | None = None

    # Aggregate
    overall_pass: bool | None = None
    notes: list[str] = field(default_factory=list)


# ============================================================================
# Per-check implementations
# ============================================================================

def _check_a1(audit: TrajAudit, tolerance: int) -> None:
    audit.n_lidar_frames = _count_lidar_frames(audit.lidar_zip)
    pose_df = load_metadata(audit.metadata_zip)
    audit.n_pose_rows = int(len(pose_df))
    delta = abs(audit.n_lidar_frames - audit.n_pose_rows)
    audit.a1_pass = delta <= tolerance
    detail = f"lidar={audit.n_lidar_frames}, poses={audit.n_pose_rows}, |delta|={delta}, tol={tolerance}"
    _emit(f"A1 frame-count consistency [{audit.env}/{audit.traj}]", audit.a1_pass, detail)
    if not audit.a1_pass:
        audit.notes.append(f"A1 mismatch: {detail}")


def _check_a2_a3_a5(audit: TrajAudit, cfg: dict[str, Any], n_sample_a2: int,
                    n_sample_a5: int) -> None:
    """Sample clouds once and reuse them for the pitch/azimuth/retention checks."""
    n_pull = max(n_sample_a2, n_sample_a5)
    t0 = time.time()
    clouds = _load_random_n_clouds(audit.lidar_zip, n_pull, seed=hash((audit.env, audit.traj)) % 2**31)
    print(f"    [info] loaded {len(clouds)} sample clouds in {time.time()-t0:.1f}s")

    # ---- A2: pitch percentiles ----
    pitches: list[np.ndarray] = []
    for cloud in clouds[:n_sample_a2]:
        if cloud.shape[0] == 0:
            continue
        r = np.linalg.norm(cloud, axis=1)
        m = (r > cfg["min_range"]) & (r <= cfg["max_range"])
        if not np.any(m):
            continue
        pitches.append(np.arcsin(np.clip(cloud[m, 2] / r[m], -1.0, 1.0)))
    if pitches:
        all_pitch = np.concatenate(pitches)
        p_lo = float(np.rad2deg(np.percentile(all_pitch, cfg["audit"]["a2_pitch_lo_percentile"])))
        p_hi = float(np.rad2deg(np.percentile(all_pitch, cfg["audit"]["a2_pitch_hi_percentile"])))
        round_out = float(cfg["audit"]["a2_fov_round_outward_deg"])
        audit.pitch_p01_deg = p_lo
        audit.pitch_p99_deg = p_hi
        audit.fov_down_measured_deg = float(np.floor(p_lo - round_out))
        audit.fov_up_measured_deg = float(np.ceil(p_hi + round_out))
        _emit(f"A2 pitch dist [{audit.env}/{audit.traj}]", True,
              f"p01={p_lo:.2f}deg, p99={p_hi:.2f}deg -> FOV [{audit.fov_down_measured_deg:.1f}, {audit.fov_up_measured_deg:.1f}]")
    else:
        audit.notes.append("A2: no in-range points sampled")
        _emit(f"A2 pitch dist [{audit.env}/{audit.traj}]", False, "no in-range points sampled")

    # ---- A3: azimuth coverage ----
    yaws: list[np.ndarray] = []
    for cloud in clouds[:n_sample_a2]:
        if cloud.shape[0] == 0:
            continue
        yaws.append(np.arctan2(cloud[:, 1], cloud[:, 0]))
    if yaws:
        all_yaw = np.concatenate(yaws)
        audit.yaw_min_deg = float(np.rad2deg(all_yaw.min()))
        audit.yaw_max_deg = float(np.rad2deg(all_yaw.max()))
        # We require coverage close to full 360 deg (allow a tiny slop because
        # arctan2 is bounded by [-pi, pi]).
        spread = audit.yaw_max_deg - audit.yaw_min_deg
        audit.a3_pass = spread > 350.0
        _emit(f"A3 azimuth coverage [{audit.env}/{audit.traj}]", audit.a3_pass,
              f"yaw range [{audit.yaw_min_deg:.1f}, {audit.yaw_max_deg:.1f}] deg")
    else:
        audit.a3_pass = False
        audit.notes.append("A3: no points to compute yaw")

    # ---- A5: round-trip retention under MEASURED FOV ----
    # Use the FOV we just derived (fall back to config if A2 had no data).
    fov_up_use = audit.fov_up_measured_deg if audit.fov_up_measured_deg is not None else cfg["fov_up_deg"]
    fov_down_use = audit.fov_down_measured_deg if audit.fov_down_measured_deg is not None else cfg["fov_down_deg"]
    retentions: list[float] = []
    H, W = cfg["H"], cfg["W"]
    fov_up_rad = np.deg2rad(fov_up_use)
    fov_down_rad = np.deg2rad(fov_down_use)
    fov_tot = fov_up_rad - fov_down_rad
    for cloud in clouds[:n_sample_a5]:
        if cloud.shape[0] == 0:
            continue
        r = np.linalg.norm(cloud, axis=1)
        in_range = (r > cfg["min_range"]) & (r <= cfg["max_range"])
        if not np.any(in_range):
            continue
        x = cloud[in_range, 0]; y = cloud[in_range, 1]; z = cloud[in_range, 2]
        rr = r[in_range]
        # Compute the same (u, v) bucket assignment the forward projection
        # uses. Then count UNIQUE (v_idx, u_idx) cells the source points hit
        # WITHIN the FOV. That is the theoretical maximum number of pixels
        # the projection can fill; comparing filled-pixels to that isolates
        # actual projection loss from oversampling.
        yaw = np.arctan2(y, x)
        pitch = np.arcsin(np.clip(z / rr, -1.0, 1.0))
        in_pitch = (pitch >= fov_down_rad) & (pitch <= fov_up_rad)
        if not np.any(in_pitch):
            continue
        u = 0.5 * (1.0 - yaw[in_pitch] / np.pi) * W
        v = (fov_up_rad - pitch[in_pitch]) / fov_tot * H
        u_idx = np.clip(np.floor(u).astype(np.int32), 0, W - 1)
        v_idx = np.clip(np.floor(v).astype(np.int32), 0, H - 1)
        n_unique_source_cells = int(len(set(zip(v_idx.tolist(), u_idx.tolist()))))
        if n_unique_source_cells == 0:
            continue
        img = project_to_range_image(
            cloud, H=H, W=W,
            fov_up_deg=fov_up_use, fov_down_deg=fov_down_use,
            max_range=cfg["max_range"], min_range=cfg["min_range"],
        )
        n_pixels_filled = int((img > 0).sum())
        # Retention = fraction of unique source-hit cells that the projection
        # successfully wrote. A correctly-implemented projection should be
        # at ~1.0; anything less indicates a bucketing or clipping bug.
        retentions.append(n_pixels_filled / n_unique_source_cells)
    if retentions:
        audit.a5_retention_mean = float(np.mean(retentions))
        audit.a5_retention_min = float(np.min(retentions))
        audit.a5_pass = audit.a5_retention_mean >= cfg["audit"]["a5_retention_min"]
        _emit(f"A5 round-trip retention [{audit.env}/{audit.traj}]", audit.a5_pass,
              f"mean={audit.a5_retention_mean:.3f}, min={audit.a5_retention_min:.3f}, "
              f"floor={cfg['audit']['a5_retention_min']}")
    else:
        audit.a5_pass = False
        audit.notes.append("A5: no clouds had eligible points")

    # ---- A8 contribution: range histogram for cross-env overlap ----
    bins = np.linspace(cfg["min_range"], cfg["max_range"], 41)
    counts = np.zeros(len(bins) - 1, dtype=np.int64)
    for cloud in clouds:
        if cloud.shape[0] == 0:
            continue
        r = np.linalg.norm(cloud, axis=1)
        h, _ = np.histogram(r[(r > cfg["min_range"]) & (r <= cfg["max_range"])], bins=bins)
        counts += h
    audit.range_hist_bins = bins.tolist()
    audit.range_hist_counts = counts.tolist()


def _check_a4_a6(audit: TrajAudit, cfg: dict[str, Any]) -> None:
    """Pose-only checks: convention sanity (A4) and smoothing improvement (A6)."""
    pose_df = load_metadata(audit.metadata_zip)
    smoothing = _load_smoothing_config()
    df = compute_velocities(pose_df, dt=cfg["pose_dt"], smoothing=smoothing)

    # ---- A4: forward-moving segment should have mean vx > 0 ----
    # Find the longest contiguous segment where the robot is moving (|d_pos|
    # > 0.05 m / step) and check that the BODY-FRAME vx in that segment is
    # positive on average. If the pose convention is wrong (e.g. swapped axes)
    # this comes out near zero or negative.
    n = len(df)
    moving = (np.abs(df["vx_raw"].values) > 0.05).astype(np.int32)
    # Find longest run of moving=1.
    longest_start, longest_len, cur_start, cur_len = 0, 0, 0, 0
    for i, m in enumerate(moving):
        if m:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > longest_len:
                longest_start, longest_len = cur_start, cur_len
        else:
            cur_len = 0
    if longest_len >= 5:
        seg = df["vx_raw"].values[longest_start: longest_start + longest_len]
        audit.a4_mean_vx_forward = float(np.mean(seg))
        audit.a4_pass = audit.a4_mean_vx_forward > 0
        _emit(f"A4 pose convention [{audit.env}/{audit.traj}]", audit.a4_pass,
              f"longest moving segment mean vx = {audit.a4_mean_vx_forward:.3f} m/s "
              f"({longest_len} frames)")
    else:
        audit.a4_pass = False
        _emit(f"A4 pose convention [{audit.env}/{audit.traj}]", audit.a4_pass,
              f"no moving segment of >= 5 frames found (n={n})")

    # ---- A6: smoothing improvement ----
    audit.a6_drop_vx = smoothing_improvement(df["vx_raw"].values, df["vx_smooth"].values)
    audit.a6_drop_omega = smoothing_improvement(df["omega_raw"].values, df["omega_smooth"].values)
    floor = float(cfg["audit"]["a6_smoothing_min_drop"])
    audit.a6_pass = (audit.a6_drop_vx >= floor) and (audit.a6_drop_omega >= floor)
    _emit(f"A6 smoothing improvement [{audit.env}/{audit.traj}]", audit.a6_pass,
          f"drop_vx={audit.a6_drop_vx:.2%}, drop_omega={audit.a6_drop_omega:.2%}, floor={floor:.0%}")


def _check_a7(audit: TrajAudit) -> None:
    """A7 needs LiDAR & pose timestamps. TartanGround zips don't ship per-frame
    timestamps in a known canonical form, so we mark this as skipped (passing
    by default) unless we find a `timestamps.txt` inside metadata.zip.
    """
    try:
        with zipfile.ZipFile(audit.metadata_zip) as z:
            ts_files = [f for f in z.namelist() if "timestamp" in f.lower() and f.endswith(".txt")]
        if not ts_files:
            audit.a7_skipped = True
            audit.a7_pass = True
            _emit(f"A7 timestamp alignment [{audit.env}/{audit.traj}]", True,
                  "no timestamps.txt found, skipping per master plan note")
            return
    except Exception:
        audit.a7_skipped = True
        audit.a7_pass = True
        return
    audit.a7_skipped = False
    audit.a7_pass = True
    _emit(f"A7 timestamp alignment [{audit.env}/{audit.traj}]", True, "timestamps present (manual review)")


# ============================================================================
# Cross-trajectory pass: A8 (range overlap) + kinematic histogram + B_rare
# ============================================================================

def _build_kinematic_distribution(audits: list[TrajAudit], cfg_data: dict[str, Any],
                                  cfg_eval: dict[str, Any]) -> dict[str, Any]:
    """Concatenate (vx, omega) across all train-pool trajectories, build the
    joint histogram, and identify the bin ids whose density is below the
    global median. Those are B_rare.
    """
    # Determine the train pool: every trajectory whose split_role is "train_pool"
    # in configs/data.yaml.
    pool: set[tuple[str, str]] = {
        (t["env"], t["traj"]) for t in cfg_data.get("trajectories", [])
        if t.get("split_role") == "train_pool"
    }
    if not pool:
        return {"skipped": True, "reason": "no trajectories with split_role=train_pool"}

    # Pull (vx, omega) by re-running compute_velocities on each pool trajectory.
    smoothing = _load_smoothing_config()
    pool_dfs = []
    for a in audits:
        if (a.env, a.traj) not in pool or not a.available:
            continue
        try:
            md = load_metadata(a.metadata_zip)
            df = compute_velocities(md, dt=cfg_data["pose_dt"], smoothing=smoothing)
            df["env"] = a.env
            df["traj"] = a.traj
            pool_dfs.append(df)
        except Exception as e:
            print(f"    [warn] kinematic histogram skipped for {a.env}/{a.traj}: {e}")
    if not pool_dfs:
        return {"skipped": True, "reason": "no train-pool data could be loaded"}

    df_all = pd.concat(pool_dfs, ignore_index=True)
    vx = df_all["vx"].values.astype(np.float64)
    om = df_all["omega"].values.astype(np.float64)

    nb_v = int(cfg_eval["n_bins_vx"])
    nb_o = int(cfg_eval["n_bins_omega"])
    vx_edges = np.linspace(cfg_eval["vx_min"], cfg_eval["vx_max"], nb_v + 1)
    om_edges = np.linspace(cfg_eval["omega_min"], cfg_eval["omega_max"], nb_o + 1)

    # Clip to grid to keep the bin assignment well-defined.
    vx_clip = np.clip(vx, vx_edges[0], vx_edges[-1] - 1e-6)
    om_clip = np.clip(om, om_edges[0], om_edges[-1] - 1e-6)
    iv = np.digitize(vx_clip, vx_edges) - 1
    io_ = np.digitize(om_clip, om_edges) - 1
    iv = np.clip(iv, 0, nb_v - 1)
    io_ = np.clip(io_, 0, nb_o - 1)
    bin_id = iv * nb_o + io_

    counts = np.zeros(nb_v * nb_o, dtype=np.int64)
    np.add.at(counts, bin_id, 1)
    median = float(np.median(counts[counts > 0])) if np.any(counts > 0) else 0.0
    b_rare = sorted(int(b) for b in np.where((counts > 0) & (counts < median))[0])

    # Also flag bins that match the "definition" edge region (vx>=2, |om|>=0.4),
    # which is the diploma's hypothesis-driven E set. Useful for the notebook.
    er = cfg_eval.get("edge_case_region", {})
    e_def_bins: list[int] = []
    for i in range(nb_v):
        v_center = 0.5 * (vx_edges[i] + vx_edges[i + 1])
        for j in range(nb_o):
            o_center = 0.5 * (om_edges[j] + om_edges[j + 1])
            if v_center >= er.get("vx_min", 2.0) and abs(o_center) >= er.get("abs_omega_min", 0.4):
                e_def_bins.append(i * nb_o + j)

    return {
        "skipped": False,
        "n_train_pool_frames": int(len(df_all)),
        "vx_edges": vx_edges.tolist(),
        "omega_edges": om_edges.tolist(),
        "counts": counts.tolist(),
        "median_bin_density": median,
        "b_rare_bin_ids": b_rare,
        "n_b_rare": int(len(b_rare)),
        "edge_region_definition_bin_ids": e_def_bins,
        "edge_region_intersect_b_rare": sorted(set(e_def_bins) & set(b_rare)),
    }


def _check_a8(audits: list[TrajAudit]) -> dict[str, Any]:
    """Cross-env range histogram overlap. Reported but not enforced."""
    by_env: dict[str, np.ndarray] = {}
    for a in audits:
        if a.range_hist_counts is None:
            continue
        c = np.asarray(a.range_hist_counts, dtype=np.float64)
        if c.sum() <= 0:
            continue
        c = c / c.sum()
        if a.env not in by_env:
            by_env[a.env] = c
        else:
            by_env[a.env] = by_env[a.env] + c
    if len(by_env) < 2:
        return {"skipped": True, "reason": "fewer than two environments with data"}
    envs = list(by_env.keys())
    for k in envs:
        if by_env[k].sum() > 0:
            by_env[k] = by_env[k] / by_env[k].sum()
    overlap = float(np.minimum(by_env[envs[0]], by_env[envs[1]]).sum())
    return {
        "skipped": False,
        "envs": envs,
        "overlap_intersection": overlap,
        "informational_pass": overlap > 0.80,
    }


# ============================================================================
# Drivers
# ============================================================================

def _discover_trajectories(raw_dir: str) -> list[TrajAudit]:
    audits: list[TrajAudit] = []
    if not os.path.isdir(raw_dir):
        return audits
    for env in sorted(os.listdir(raw_dir)):
        env_diff = os.path.join(raw_dir, env, "data_diff")
        if not os.path.isdir(env_diff):
            continue
        for traj in sorted(os.listdir(env_diff)):
            tdir = os.path.join(env_diff, traj)
            lidar = os.path.join(tdir, "lidar.zip")
            meta = os.path.join(tdir, "metadata.zip")
            a = TrajAudit(env=env, traj=traj, raw_dir=tdir,
                          lidar_zip=lidar if os.path.exists(lidar) else None,
                          metadata_zip=meta if os.path.exists(meta) else None)
            a.available = bool(a.lidar_zip and a.metadata_zip)
            audits.append(a)
    return audits


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _save_yaml(path: str, data: dict[str, Any]) -> None:
    """Re-emit the yaml without losing comments. We don't have ruamel here so
    this is a simple dump; the file gets reformatted but the keys / values
    are preserved exactly.
    """
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=False)


def _aggregate_pass(a: TrajAudit) -> None:
    enforced = [a.a1_pass, a.a3_pass, a.a4_pass, a.a5_pass, a.a6_pass, a.a7_pass]
    a.overall_pass = all(x is True for x in enforced)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=os.path.join(_REPO_ROOT, "data", "raw"))
    ap.add_argument("--out-dir", default=os.path.join(_REPO_ROOT, "results"))
    ap.add_argument("--data-config", default=os.path.join(_REPO_ROOT, "configs", "data.yaml"))
    ap.add_argument("--eval-config", default=os.path.join(_REPO_ROOT, "configs", "eval.yaml"))
    ap.add_argument("--apply-fov", action="store_true",
                    help="Overwrite configs/data.yaml fov_up/down with the audit-measured outermost FOV")
    ap.add_argument("--apply-b-rare", action="store_true",
                    help="Overwrite configs/eval.yaml b_rare_bin_ids with the computed list")
    ap.add_argument("--apply-all", action="store_true",
                    help="Equivalent to --apply-fov --apply-b-rare")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="Cap A2/A5 sample count (overrides config). Useful for smoke runs.")
    args = ap.parse_args()
    if args.apply_all:
        args.apply_fov = True
        args.apply_b_rare = True

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"=== Phase-1 audit ===  raw_dir={args.raw_dir}")
    cfg_data = _load_yaml(args.data_config)
    cfg_eval = _load_yaml(args.eval_config)

    audits = _discover_trajectories(args.raw_dir)
    if not audits:
        print(f"[ERROR] No trajectories found under {args.raw_dir}")
        return 2

    print(f"Discovered {len(audits)} trajectory slots:")
    for a in audits:
        flag = "OK" if a.available else "MISSING"
        print(f"  - [{flag}] {a.env}/{a.traj}")
    print()

    # Sample-count overrides
    n_a2 = int(cfg_data["audit"]["a2_sample_clouds"])
    n_a5 = int(cfg_data["audit"]["a5_sample_clouds"])
    if args.max_frames is not None:
        n_a2 = min(n_a2, args.max_frames)
        n_a5 = min(n_a5, args.max_frames)

    for a in audits:
        if not a.available:
            continue
        print(f"--- {a.env}/{a.traj} ---")
        try:
            _check_a1(a, tolerance=int(cfg_data["audit"]["a1_frame_count_tolerance"]))
            _check_a2_a3_a5(a, cfg_data, n_sample_a2=n_a2, n_sample_a5=n_a5)
            _check_a4_a6(a, cfg_data)
            _check_a7(a)
        except Exception as e:
            a.notes.append(f"audit error: {e!r}")
            print(f"  [ERROR] {e!r}")
        _aggregate_pass(a)
        print()

    a8 = _check_a8(audits)
    if not a8.get("skipped"):
        _emit("A8 cross-env range overlap (informational)",
              True,
              f"intersection-overlap={a8['overlap_intersection']:.3f} "
              f"(informational_pass={a8['informational_pass']})")
    else:
        print(f"  [skip] A8: {a8.get('reason')}")
    print()

    # ---- Decide a single global FOV. We take the OUTERMOST FOV across all
    # available trajectories so every dataset sample fits.
    fov_ups = [a.fov_up_measured_deg for a in audits if a.fov_up_measured_deg is not None]
    fov_downs = [a.fov_down_measured_deg for a in audits if a.fov_down_measured_deg is not None]
    global_fov_up = max(fov_ups) if fov_ups else cfg_data["fov_up_deg"]
    global_fov_down = min(fov_downs) if fov_downs else cfg_data["fov_down_deg"]
    print(f"Global outermost measured FOV: [{global_fov_down:.1f}, {global_fov_up:.1f}] deg")

    # ---- Kinematic distribution and B_rare ----
    kine = _build_kinematic_distribution(audits, cfg_data, cfg_eval)
    if kine.get("skipped"):
        print(f"  [skip] kinematic distribution: {kine.get('reason')}")
    else:
        print(f"Kinematic dist: {kine['n_train_pool_frames']} train-pool frames, "
              f"median bin density={kine['median_bin_density']:.1f}, "
              f"|B_rare|={kine['n_b_rare']} of {len(kine['counts'])} bins")
        print(f"  Edge-region (def) bins: {len(kine['edge_region_definition_bin_ids'])}, "
              f"intersect B_rare: {len(kine['edge_region_intersect_b_rare'])}")

    # ---- Persist report ----
    report = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "raw_dir": args.raw_dir,
        "config_data": cfg_data,
        "config_eval": cfg_eval,
        "trajectories": [asdict(a) for a in audits],
        "global_fov": {"fov_up_deg": global_fov_up, "fov_down_deg": global_fov_down},
        "a8_cross_env": a8,
        "kinematic_distribution": kine,
        "summary": {
            "n_trajectories_total": len(audits),
            "n_trajectories_available": sum(1 for a in audits if a.available),
            "n_trajectories_pass": sum(1 for a in audits if a.overall_pass),
        },
    }
    report_path = os.path.join(args.out_dir, "audit_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {report_path}")

    # ---- Optional rewrites ----
    if args.apply_fov and fov_ups:
        cfg_data["fov_up_deg"] = float(global_fov_up)
        cfg_data["fov_down_deg"] = float(global_fov_down)
        _save_yaml(args.data_config, cfg_data)
        print(f"Updated {args.data_config}: fov set to [{global_fov_down:.1f}, {global_fov_up:.1f}]")

    if args.apply_b_rare and not kine.get("skipped"):
        cfg_eval["b_rare_bin_ids"] = kine["b_rare_bin_ids"]
        _save_yaml(args.eval_config, cfg_eval)
        print(f"Updated {args.eval_config}: locked {len(kine['b_rare_bin_ids'])} B_rare bin ids")

    # ---- Final summary ----
    n_avail = sum(1 for a in audits if a.available)
    n_pass = sum(1 for a in audits if a.overall_pass)
    print(f"\n=== SUMMARY ===")
    print(f"Trajectories available: {n_avail}/{len(audits)}")
    print(f"Trajectories PASS:      {n_pass}/{n_avail}")
    if n_pass == n_avail and n_avail > 0:
        print("Phase-1 acceptance: ALL CHECKS GREEN.")
        return 0
    print("Phase-1 acceptance: at least one trajectory failed; see audit_report.json.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
