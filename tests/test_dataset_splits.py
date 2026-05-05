"""Phase-2 split-assignment contract.

MASTER_PLAN section 8.5: Tier-1 ∩ GAN-train = ∅; Tier-2 ⊂ ModNeighborhood;
splits are deterministic given (env, traj, vx, omega).
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch

from brob.data.dataset import (
    SPLIT_GAN_TRAIN,
    SPLIT_REAL_PLUS_SYNTH,
    SPLIT_SYNTH,
    SPLIT_TIER1,
    SPLIT_TIER2,
    RangeImageDataset,
)
from brob.data.normalizer import CondNormalizer
from brob.data.splits import (
    SPLIT_GAN_TRAIN as S_GAN,
    SPLIT_TIER1 as S_T1,
    SPLIT_TIER2 as S_T2,
    BinSpec,
    assign_split,
    assign_splits_dataframe,
    load_b_rare,
    load_bin_spec,
    load_trajectory_roles,
)


def _toy_manifest(seed: int = 0, n_per_traj: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for env, traj in [("downtown", "p1000"), ("downtown", "p1001"),
                      ("modularneighborhood", "p1000"), ("modularneighborhood", "p1001")]:
        for _ in range(n_per_traj):
            rows.append({
                "env": env, "traj": traj,
                "vx": float(rng.uniform(-0.5, 3.5)),
                "omega": float(rng.uniform(-1.2, 1.2)),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Splits module (pure)
# ---------------------------------------------------------------------------

def test_bin_spec_round_trip():
    spec = load_bin_spec()
    assert spec.n_bins == spec.n_bins_vx * spec.n_bins_omega
    # Edge of the grid clips to the boundary bin, not a fictional bin.
    bid = spec.assign(np.array([spec.vx_max + 100.0]),
                      np.array([spec.omega_max + 100.0]))
    assert int(bid[0]) == spec.n_bins - 1
    bid = spec.assign(np.array([spec.vx_min - 100.0]),
                      np.array([spec.omega_min - 100.0]))
    assert int(bid[0]) == 0


def test_assign_split_pure_function():
    roles = {("downtown", "p1000"): "train_pool",
             ("downtown", "p1001"): "train_pool",
             ("modularneighborhood", "p1000"): "tier2_unseen_env"}
    b_rare = {3, 7, 9}
    assert assign_split("downtown", "p1000", 3, roles, b_rare) == S_T1
    assert assign_split("downtown", "p1000", 5, roles, b_rare) == S_GAN
    assert assign_split("modularneighborhood", "p1000", 3, roles, b_rare) == S_T2
    assert assign_split("modularneighborhood", "p1000", 5, roles, b_rare) == S_T2
    with pytest.raises(ValueError):
        assign_split("unknown_env", "p9999", 3, roles, b_rare)


def test_assign_splits_dataframe_no_overlap():
    df = _toy_manifest()
    out = assign_splits_dataframe(df,
                                  roles=load_trajectory_roles(),
                                  b_rare=load_b_rare(),
                                  bin_spec=load_bin_spec())
    assert "bin_id" in out.columns and "split" in out.columns
    assert set(out["split"].unique()).issubset({S_GAN, S_T1, S_T2})

    # Tier-1 frames must come from train-pool envs.
    t1 = out[out["split"] == S_T1]
    if len(t1) > 0:
        assert set(t1["env"].unique()).issubset({"downtown"})

    # Tier-2 frames must come from ModNeighborhood (the unseen env).
    t2 = out[out["split"] == S_T2]
    if len(t2) > 0:
        assert set(t2["env"].unique()).issubset({"modularneighborhood"})

    # GAN-train frames must NOT include any B_rare bins.
    b_rare = load_b_rare()
    gan = out[out["split"] == S_GAN]
    if len(gan) > 0 and b_rare:
        assert set(gan["bin_id"].astype(int).unique()).isdisjoint(b_rare)

    # No frame is in two splits (trivially true since `split` is a single
    # column). But row counts should sum back to total.
    assert sum((out["split"] == s).sum() for s in [S_GAN, S_T1, S_T2]) == len(out)


# ---------------------------------------------------------------------------
# RangeImageDataset (real splits)
# ---------------------------------------------------------------------------

@pytest.fixture
def synth_ranges_tmp(tmp_path):
    """Write a small synthetic manifest backed by .npy range images.

    We don't need real data here -- the dataset only needs `range_path` to
    resolve to a (H, W) array.
    """
    range_dir = tmp_path / "range"
    range_dir.mkdir()
    rows = []
    rng = np.random.default_rng(0)

    n_per_traj = 100
    for env, traj in [("downtown", "p1000"), ("downtown", "p1001"),
                      ("modularneighborhood", "p1000")]:
        for i in range(n_per_traj):
            arr = rng.uniform(0, 50, size=(64, 1024)).astype(np.float32)
            p = range_dir / f"{env}_{traj}_{i:04d}.npy"
            np.save(p, arr)
            rows.append({
                "env": env, "traj": traj, "frame_id": i, "range_path": str(p),
                "vx": float(rng.uniform(-0.5, 3.5)),
                "omega": float(rng.uniform(-1.2, 1.2)),
            })
    df = pd.DataFrame(rows)
    df = assign_splits_dataframe(df,
                                 roles=load_trajectory_roles(),
                                 b_rare=load_b_rare(),
                                 bin_spec=load_bin_spec())

    # Add normalized cond columns for completeness; the dataset re-normalizes
    # internally from the loaded normalizer.
    pool = df[df["split"] == S_GAN]
    norm = CondNormalizer.fit(pool[["vx", "omega"]])
    df = norm.apply_to_dataframe(df)

    manifest_path = tmp_path / "manifest.csv"
    df.to_csv(manifest_path, index=False)
    norm_path = tmp_path / "normalizer.json"
    norm.save(str(norm_path))
    return {"manifest": str(manifest_path), "normalizer": str(norm_path), "df": df}


def test_dataset_filters_to_split(synth_ranges_tmp):
    art = synth_ranges_tmp
    ds_gan = RangeImageDataset(art["manifest"], split=SPLIT_GAN_TRAIN, normalizer=art["normalizer"])
    ds_t1 = RangeImageDataset(art["manifest"], split=SPLIT_TIER1, normalizer=art["normalizer"]) \
        if (art["df"]["split"] == S_T1).any() else None
    ds_t2 = RangeImageDataset(art["manifest"], split=SPLIT_TIER2, normalizer=art["normalizer"])

    assert len(ds_gan) > 0
    assert len(ds_t2) > 0
    if ds_t1 is not None:
        assert len(ds_t1) > 0

    # GAN-train rows are exclusively from train-pool envs.
    rows = ds_gan.manifest
    assert set(rows["env"].unique()).issubset({"downtown"})

    # Tier-2 rows are exclusively from the unseen env.
    rows = ds_t2.manifest
    assert set(rows["env"].unique()).issubset({"modularneighborhood"})


def test_dataset_no_leak_tier1_in_gan_train(synth_ranges_tmp):
    art = synth_ranges_tmp
    df = art["df"]
    gan_ids = set(zip(df.loc[df["split"] == S_GAN, "env"],
                      df.loc[df["split"] == S_GAN, "traj"],
                      df.loc[df["split"] == S_GAN, "frame_id"]))
    t1_ids = set(zip(df.loc[df["split"] == S_T1, "env"],
                     df.loc[df["split"] == S_T1, "traj"],
                     df.loc[df["split"] == S_T1, "frame_id"]))
    assert gan_ids.isdisjoint(t1_ids)


def test_dataset_returns_normalized_cond_and_image_shape(synth_ranges_tmp):
    art = synth_ranges_tmp
    ds = RangeImageDataset(art["manifest"], split=SPLIT_GAN_TRAIN, normalizer=art["normalizer"])
    img, cond = ds[0]
    assert isinstance(img, torch.Tensor) and img.shape == (1, 64, 1024)
    assert isinstance(cond, torch.Tensor) and cond.shape == (2,)
    assert img.dtype == torch.float32 and cond.dtype == torch.float32
    # Image is in [0, 1] when normalize_image=True (default)
    assert float(img.min()) >= 0.0
    assert float(img.max()) <= 1.0 + 1e-6


def test_dataset_real_plus_synth(synth_ranges_tmp, tmp_path):
    """Build a fake synth manifest and verify real_plus_synth concatenates."""
    art = synth_ranges_tmp
    rng = np.random.default_rng(1)

    range_dir = tmp_path / "synth_range"
    range_dir.mkdir()
    n_synth = 50
    rows = []
    for i in range(n_synth):
        arr = rng.uniform(0, 50, size=(64, 1024)).astype(np.float32)
        p = range_dir / f"synth_{i:04d}.npy"
        np.save(p, arr)
        rows.append({
            "frame_id": i, "range_path": str(p),
            "vx": float(rng.uniform(-0.5, 3.5)),
            "omega": float(rng.uniform(-1.2, 1.2)),
        })
    synth_df = pd.DataFrame(rows)
    synth_path = tmp_path / "synth_manifest.csv"
    synth_df.to_csv(synth_path, index=False)

    ds_combo = RangeImageDataset(art["manifest"], split=SPLIT_REAL_PLUS_SYNTH,
                                 normalizer=art["normalizer"],
                                 synth_manifest_csv=str(synth_path))
    ds_gan_only = RangeImageDataset(art["manifest"], split=SPLIT_GAN_TRAIN,
                                    normalizer=art["normalizer"])
    assert len(ds_combo) == len(ds_gan_only) + n_synth


def test_dataset_unknown_split_errors(synth_ranges_tmp):
    with pytest.raises(ValueError):
        RangeImageDataset(synth_ranges_tmp["manifest"], split="bogus",
                          normalizer=synth_ranges_tmp["normalizer"])
