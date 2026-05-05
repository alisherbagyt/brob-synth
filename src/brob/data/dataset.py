"""Unified Dataset for real / synth / mixed range-image splits.

Phase-2 contract (MASTER_PLAN section 8.4):

`RangeImageDataset` filters the merged manifest down to one logical split,
applies the saved `CondNormalizer` to produce `(vx_z, omega_z)`, and serves
`(image_tensor, cond_tensor)` pairs:

    image_tensor: (1, H, W) float32, normalized to [0, 1] via /max_range
    cond_tensor : (2,)      float32, z-scored (vx, omega)

The split argument controls which subset of the manifest is exposed:

    "gan_train"        -> CVAE-WGAN-GP training pool
    "tier1_test"       -> held-out edge-case bins from the train env (downtown)
    "tier2_test"       -> the unseen environment (modularneighborhood)
    "synth_train"      -> rows in the synthetic manifest only
    "real_plus_synth"  -> gan_train ∪ synth_train

The synthetic manifest path is optional; if you don't pass it and ask for a
synth-bearing split, you get a clear error.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .normalizer import CondNormalizer


SPLIT_GAN_TRAIN = "gan_train"
SPLIT_TIER1 = "tier1_test"
SPLIT_TIER2 = "tier2_test"
SPLIT_SYNTH = "synth_train"
SPLIT_REAL_PLUS_SYNTH = "real_plus_synth"

VALID_SPLITS = {
    SPLIT_GAN_TRAIN, SPLIT_TIER1, SPLIT_TIER2, SPLIT_SYNTH, SPLIT_REAL_PLUS_SYNTH
}


def _load_max_range(config_path: str | None = None) -> float:
    """Read max_range from configs/data.yaml so image normalization stays
    consistent with the projection step.
    """
    if config_path is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        config_path = os.path.join(repo_root, "configs", "data.yaml")
    if not os.path.exists(config_path):
        return 50.0
    import yaml
    with open(config_path, "r") as f:
        return float((yaml.safe_load(f) or {}).get("max_range", 50.0))


def _coerce_manifest(df: pd.DataFrame, source_tag: str) -> pd.DataFrame:
    """Ensure the manifest has the columns the dataset relies on."""
    needed = ["range_path", "vx", "omega"]
    for col in needed:
        if col not in df.columns:
            raise ValueError(f"manifest missing required column '{col}'")
    out = df.copy()
    if "split" not in out.columns:
        out["split"] = source_tag
    if "source" not in out.columns:
        out["source"] = source_tag
    return out


class RangeImageDataset(Dataset):
    """A unified Dataset that picks one logical split and z-scores cond.

    Parameters
    ----------
    manifest_csv     : Path to the *real* manifest written by 03_preprocess.py.
    split            : One of {"gan_train", "tier1_test", "tier2_test",
                       "synth_train", "real_plus_synth"}.
    normalizer       : Either a `CondNormalizer` instance or a path to
                       `normalizer.json`. Required when normalize_cond=True.
    synth_manifest_csv : Path to the synthetic manifest (Phase-4 product).
                       Required for "synth_train" / "real_plus_synth"; ignored
                       for the real-only splits.
    normalize_cond   : If True, apply CondNormalizer to (vx, omega).
    normalize_image  : If True, divide by max_range so pixels are in [0, 1].
    config_path      : Optional override for `configs/data.yaml`; defaults to
                       the repo's copy.
    """

    def __init__(
        self,
        manifest_csv: str,
        split: str,
        normalizer: CondNormalizer | str | None = None,
        synth_manifest_csv: str | None = None,
        normalize_cond: bool = True,
        normalize_image: bool = True,
        config_path: str | None = None,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"unknown split {split!r}; expected one of {sorted(VALID_SPLITS)}")
        if not os.path.exists(manifest_csv):
            raise FileNotFoundError(f"manifest not found: {manifest_csv}")

        df_real = _coerce_manifest(pd.read_csv(manifest_csv), source_tag="real")

        if split == SPLIT_SYNTH:
            df = self._load_synth(synth_manifest_csv)
        elif split == SPLIT_REAL_PLUS_SYNTH:
            df_synth = self._load_synth(synth_manifest_csv)
            df = pd.concat([df_real[df_real["split"] == SPLIT_GAN_TRAIN], df_synth],
                           ignore_index=True)
        else:
            df = df_real[df_real["split"] == split].reset_index(drop=True)

        if len(df) == 0:
            raise ValueError(f"split {split!r} has 0 rows in the manifest")

        self.manifest = df.reset_index(drop=True)
        self.split = split

        self.max_range = _load_max_range(config_path)
        self.normalize_image = bool(normalize_image)

        self.normalize_cond = bool(normalize_cond)
        if self.normalize_cond:
            if normalizer is None:
                raise ValueError("normalize_cond=True requires `normalizer` (path or instance)")
            if isinstance(normalizer, str):
                normalizer = CondNormalizer.load(normalizer)
            self.normalizer: CondNormalizer = normalizer
        else:
            self.normalizer = None  # type: ignore[assignment]

    # ------------------------------------------------------------------
    @staticmethod
    def _load_synth(synth_manifest_csv: str | None) -> pd.DataFrame:
        if not synth_manifest_csv:
            raise ValueError(
                "this split requires a `synth_manifest_csv`, but none was passed; "
                "Phase-4 produces data/synthetic/manifest.csv"
            )
        if not os.path.exists(synth_manifest_csv):
            raise FileNotFoundError(f"synth manifest not found: {synth_manifest_csv}")
        df = _coerce_manifest(pd.read_csv(synth_manifest_csv), source_tag="synth")
        df["split"] = SPLIT_SYNTH
        return df

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.manifest.iloc[i]
        img = np.load(row["range_path"]).astype(np.float32)  # (H, W)
        if self.normalize_image:
            img = np.clip(img, 0.0, self.max_range) / self.max_range
        img_tensor = torch.from_numpy(img).unsqueeze(0)  # (1, H, W)

        vx = float(row["vx"])
        om = float(row["omega"])
        if self.normalize_cond:
            z = self.normalizer.transform(vx, om)
            cond = torch.tensor([float(z[0]), float(z[1])], dtype=torch.float32)
        else:
            cond = torch.tensor([vx, om], dtype=torch.float32)
        return img_tensor, cond

    # ------------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        """Light dict useful for logging / smoke tests."""
        return {
            "split": self.split,
            "n_frames": int(len(self)),
            "vx_mean": float(self.manifest["vx"].mean()),
            "vx_std": float(self.manifest["vx"].std()),
            "omega_mean": float(self.manifest["omega"].mean()),
            "omega_std": float(self.manifest["omega"].std()),
        }


# ---------------------------------------------------------------------------
# CLI smoke (kept from v1 for convenience)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(here, "..", "..", ".."))
    manifest_path = os.path.join(repo_root, "data", "processed", "manifest.csv")
    normalizer_path = os.path.join(repo_root, "data", "processed", "normalizer.json")

    if not os.path.exists(manifest_path) or not os.path.exists(normalizer_path):
        print(f"missing manifest or normalizer; run scripts/03_preprocess.py first")
        raise SystemExit(2)

    ds = RangeImageDataset(manifest_path, split=SPLIT_GAN_TRAIN, normalizer=normalizer_path)
    img, cond = ds[0]
    print(f"len(ds)={len(ds)}  img={tuple(img.shape)}  cond={cond.tolist()}")
    print(ds.describe())
