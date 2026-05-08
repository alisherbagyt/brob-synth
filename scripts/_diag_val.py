"""How is the real_plus_synth validation split composed?"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from brob.data.dataset import RangeImageDataset  # noqa: E402
from brob.data.splits import load_b_rare  # noqa: E402

ds = RangeImageDataset(
    manifest_csv=os.path.join(REPO, "data", "processed", "manifest.csv"),
    split="real_plus_synth",
    normalizer=os.path.join(REPO, "data", "processed", "normalizer.json"),
    synth_manifest_csv=os.path.join(REPO, "data", "synthetic", "manifest.csv"),
    normalize_cond=False,
)
print("len(ds):", len(ds))
print("source counts:", ds.manifest["source"].value_counts().to_dict())

b_rare = load_b_rare()
print()
for seed in [0, 1, 2]:
    g = torch.Generator().manual_seed(int(seed) + 13)
    n = len(ds)
    n_val = max(256, int(round(n * 0.10)))
    idx = torch.randperm(n, generator=g).tolist()
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    val_man = ds.manifest.iloc[val_idx]
    tr_man = ds.manifest.iloc[train_idx]
    val_real = int((val_man["source"] == "real").sum())
    val_synth = int((val_man["source"] == "synth").sum())
    val_brare = int(val_man["bin_id"].isin(b_rare).sum()) if "bin_id" in val_man.columns else 0
    tr_brare = int(tr_man["bin_id"].isin(b_rare).sum()) if "bin_id" in tr_man.columns else 0
    print(f"seed {seed}: val n={len(val_idx)}  real={val_real}  synth={val_synth}  "
          f"%real={100*val_real/len(val_idx):.1f}%  val B_rare={val_brare}  train B_rare={tr_brare}")

# Train-set source split
print()
print("Implication: In real_plus_synth val, ~64% of frames are SYNTH.")
print("Early stopping picks the epoch with min mean val loss across that mix,")
print("which is a poor proxy for performance on real B_rare (Tier-1).")
