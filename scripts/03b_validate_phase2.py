"""Phase-2 acceptance validator (MASTER_PLAN section 8.7).

Runs the seven acceptance gates against `data/processed/manifest.csv` and the
normalizer / B_rare artifacts produced by `03_preprocess.py`. Exits 0 on
PASS, 1 on FAIL.

Gates
-----
G1: pytest passes (run separately, but we sanity-check that tests/ exists).
G2: manifest.csv has the expected columns
G3: no NaNs in vx / omega
G4: per-split row counts logged + non-empty gan_train
G5: round-trip retention >= 95% on a fresh sample of N=50 frames
G6: tier1 ∩ gan_train = empty, tier2 frames are exclusively from the
    'tier2_unseen_env' role envs, gan_train avoids B_rare
G7: normalizer mean/std match the GAN-train pool stats
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from brob.data.normalizer import CondNormalizer  # noqa: E402
from brob.data.projection import (  # noqa: E402
    back_project,
    load_projection_config,
    project_to_range_image,
)
from brob.data.splits import (  # noqa: E402
    SPLIT_GAN_TRAIN,
    SPLIT_TIER1,
    SPLIT_TIER2,
    load_b_rare,
    load_trajectory_roles,
)


REQUIRED_COLS = ["env", "traj", "frame_id", "range_path", "vx", "omega",
                 "vx_z", "omega_z", "bin_id", "split"]


def _emit(label: str, ok: bool, detail: str = "") -> bool:
    flag = "[PASS]" if ok else "[FAIL]"
    print(f"  {flag} {label}{(' :: ' + detail) if detail else ''}")
    return ok


def main() -> int:
    proc = os.path.join(_REPO_ROOT, "data", "processed")
    manifest_path = os.path.join(proc, "manifest.csv")
    norm_path = os.path.join(proc, "normalizer.json")
    summary_path = os.path.join(proc, "preprocess_summary.json")

    print("=== Phase-2 acceptance validator ===")
    if not os.path.exists(manifest_path):
        print(f"[FAIL] {manifest_path} missing -- run scripts/03_preprocess.py")
        return 1
    if not os.path.exists(norm_path):
        print(f"[FAIL] {norm_path} missing")
        return 1

    df = pd.read_csv(manifest_path)
    norm = CondNormalizer.load(norm_path)
    b_rare = load_b_rare()
    roles = load_trajectory_roles()
    cfg = load_projection_config()

    all_ok = True

    # G1: tests directory exists (the actual pytest run is separate).
    tests_dir = os.path.join(_REPO_ROOT, "tests")
    all_ok &= _emit("G1 tests dir present", os.path.isdir(tests_dir),
                    f"{tests_dir}")

    # G2: manifest columns
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    all_ok &= _emit("G2 manifest columns",
                    len(missing) == 0,
                    f"missing={missing}" if missing else f"all of {REQUIRED_COLS}")

    # G3: no NaN
    n_nan = int(df[["vx", "omega"]].isna().any(axis=1).sum())
    all_ok &= _emit("G3 no NaN in vx/omega", n_nan == 0, f"NaN rows = {n_nan}")

    # G4: split counts
    counts = df.groupby("split").size().to_dict()
    n_gan = int(counts.get(SPLIT_GAN_TRAIN, 0))
    detail = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    all_ok &= _emit("G4 per-split row counts",
                    n_gan > 0,
                    f"{detail} (gan_train>0 required)")

    # G5: retention on a fresh sample.
    rng = np.random.default_rng(0)
    sample = df.sample(n=min(50, len(df)), random_state=0)
    ratios: list[float] = []
    for _, row in sample.iterrows():
        try:
            rimg = np.load(row["range_path"])
        except FileNotFoundError:
            continue
        n_pix = int((rimg > 0).sum())
        pts = back_project(rimg, fov_up_deg=cfg["fov_up_deg"], fov_down_deg=cfg["fov_down_deg"])
        re_img = project_to_range_image(
            pts, H=cfg["H"], W=cfg["W"],
            fov_up_deg=cfg["fov_up_deg"], fov_down_deg=cfg["fov_down_deg"],
            max_range=cfg["max_range"], min_range=cfg["min_range"],
        )
        n_pix2 = int((re_img > 0).sum())
        if n_pix > 0:
            ratios.append(n_pix2 / n_pix)
    if ratios:
        mean_r = float(np.mean(ratios)); min_r = float(np.min(ratios))
        all_ok &= _emit("G5 round-trip retention",
                        mean_r >= 0.95,
                        f"mean={mean_r:.4f}  min={min_r:.4f}  N={len(ratios)}")
    else:
        all_ok &= _emit("G5 round-trip retention", False, "no samples readable")

    # G6: leakage
    g = df[df["split"] == SPLIT_GAN_TRAIN]
    t1 = df[df["split"] == SPLIT_TIER1]
    t2 = df[df["split"] == SPLIT_TIER2]
    keys_g = set(zip(g["env"].astype(str), g["traj"].astype(str), g["frame_id"].astype(int)))
    keys_t1 = set(zip(t1["env"].astype(str), t1["traj"].astype(str), t1["frame_id"].astype(int)))
    keys_t2 = set(zip(t2["env"].astype(str), t2["traj"].astype(str), t2["frame_id"].astype(int)))
    leak1 = keys_g & keys_t1
    leak2 = keys_g & keys_t2
    tier2_envs = set(t2["env"].astype(str).unique())
    tier2_envs_expected = {e for (e, t), r in roles.items() if r == "tier2_unseen_env"}
    bin_in_brare = int(g["bin_id"].astype(int).isin(b_rare).sum()) if len(g) else 0
    leak_ok = (not leak1 and not leak2 and tier2_envs.issubset(tier2_envs_expected) and bin_in_brare == 0)
    all_ok &= _emit("G6 split leakage",
                    leak_ok,
                    f"|gan_AND_t1|={len(leak1)} |gan_AND_t2|={len(leak2)} "
                    f"tier2_envs={sorted(tier2_envs)} bin_in_brare={bin_in_brare}")

    # G7: normalizer matches GAN-train pool stats
    if len(g) > 0:
        pool_mean = np.array([g["vx"].mean(), g["omega"].mean()], dtype=np.float64)
        pool_std = np.array([g["vx"].std(), g["omega"].std()], dtype=np.float64)
        d_mean = float(np.max(np.abs(pool_mean - norm.mean)))
        d_std = float(np.max(np.abs(pool_std - norm.std)))
        all_ok &= _emit("G7 normalizer fit on GAN-train",
                        d_mean < 1e-3 and d_std < 1e-2,
                        f"d_mean={d_mean:.6f}  d_std={d_std:.6f}")
    else:
        all_ok &= _emit("G7 normalizer fit on GAN-train", False, "empty pool")

    print("\n=== Phase-2 verdict ===")
    if all_ok:
        print("ALL GREEN.  Manifest is ready for Phase-3 (GAN training).")
        return 0
    print("FAILED.  Inspect the FAIL lines above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
