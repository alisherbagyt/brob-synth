"""One-shot diagnostic: B_rare coverage of synth pool."""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
from brob.data.splits import load_b_rare, load_bin_spec  # noqa: E402

b_rare = load_b_rare()
spec = load_bin_spec()
print("B_rare bins (sorted):", sorted(b_rare))
print("B_rare size:", len(b_rare))

real = pd.read_csv(os.path.join(REPO, "data", "processed", "manifest.csv"))
gan_train = real[real["split"] == "gan_train"]
tier1 = real[real["split"] == "tier1_test"]
print()
print("REAL gan_train n:", len(gan_train))
print("REAL tier1     n:", len(tier1))
print("B_rare bins in REAL gan_train (must be 0):",
      sorted(set(gan_train["bin_id"].unique()) & b_rare))

synth = pd.read_csv(os.path.join(REPO, "data", "synthetic", "manifest.csv"))
print()
print("SYNTH cols:", list(synth.columns))
print("SYNTH n:", len(synth))
if "bin_id" in synth.columns:
    bins = synth["bin_id"].to_numpy()
else:
    bins = spec.assign(synth["vx"].to_numpy(), synth["omega"].to_numpy())
    synth["bin_id"] = bins

print("unique bins in synth:", int(len(np.unique(bins))))
in_brare = synth["bin_id"].isin(b_rare)
print("B_rare frames in SYNTH:", int(in_brare.sum()),
      "=", round(100 * float(in_brare.mean()), 2), "%")
print("B_rare bins represented in SYNTH:",
      sorted(set(bins.tolist()) & b_rare))
print("B_rare bins MISSING from SYNTH:",
      sorted(b_rare - set(bins.tolist())))

print()
print("Per-B_rare-bin synth counts:")
print(synth[in_brare].groupby("bin_id").size().sort_values(ascending=False).to_string())

print()
print("Per-B_rare-bin TIER-1 (held-out) counts:")
print(tier1.groupby("bin_id").size().sort_values(ascending=False).to_string())

merged = pd.concat([gan_train, synth], ignore_index=True, sort=False)
print()
print("real_plus_synth pool size:", len(merged))
print("  ... B_rare frames in pool:", int(merged["bin_id"].isin(b_rare).sum()),
      "=", round(100 * float(merged["bin_id"].isin(b_rare).mean()), 3), "%")
