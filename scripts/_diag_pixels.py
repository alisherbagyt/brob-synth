"""Are real and synth range-image pixel statistics aligned?"""
from __future__ import annotations
import os, sys, random
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

real = pd.read_csv(os.path.join(REPO, "data", "processed", "manifest.csv"))
synth = pd.read_csv(os.path.join(REPO, "data", "synthetic", "manifest.csv"))

random.seed(0)
real_paths = random.sample(list(real["range_path"]), min(500, len(real)))
synth_paths = random.sample(list(synth["range_path"]), min(500, len(synth)))


def stats(paths, name):
    pxs = []
    for p in paths:
        a = np.load(p).astype(np.float32)
        pxs.append(a.ravel())
    arr = np.concatenate(pxs)
    print(f"{name}:  n={len(arr)}  min={arr.min():.4f}  max={arr.max():.4f}  "
          f"mean={arr.mean():.4f}  median={np.median(arr):.4f}  std={arr.std():.4f}")
    return arr


print("Pixel stats (raw, before normalization):")
r = stats(real_paths, "real ")
s = stats(synth_paths, "synth")

# After divide by 50 (max_range)
print()
print("Pixel stats after /max_range=50 normalization:")
print(f"real :  mean={r.mean()/50:.4f}  std={r.std()/50:.4f}  >50 frac={(r>50).mean():.4f}")
print(f"synth:  mean={s.mean()/50:.4f}  std={s.std()/50:.4f}  >50 frac={(s>50).mean():.4f}")

# Per-percentile check
print()
print("Percentiles  | real     | synth")
for p in [1, 10, 25, 50, 75, 90, 99]:
    print(f"  p{p:>2d}        | {np.percentile(r,p):8.3f} | {np.percentile(s,p):8.3f}")
