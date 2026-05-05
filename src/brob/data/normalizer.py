"""Z-score normalizer for the 2-D conditioning vector (vx, omega).

Phase-2 contract (MASTER_PLAN section 8.2):

- Fit on the GAN-train slice ONLY. Tier-1/Tier-2/synthetic eval splits MUST
  not contribute to the statistics, otherwise we leak the held-out distribution
  into the generator's normalization scheme.
- Persist mean and std to `data/processed/normalizer.json` so the policy node,
  the generation script, and any downstream consumer all use the same numbers.
- Provide an `inverse` so we can map model-space (vx_z, omega_z) predictions
  back to physical units when needed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class CondNormalizer:
    """z-score over (vx, omega).

    Attributes
    ----------
    mean : np.ndarray, shape (2,)
    std  : np.ndarray, shape (2,)  -- guaranteed > 0 (a tiny eps replaces 0)
    """

    mean: np.ndarray
    std: np.ndarray

    EPS: float = 1e-6

    @classmethod
    def fit(cls, df_gan_train: pd.DataFrame) -> "CondNormalizer":
        if "vx" not in df_gan_train.columns or "omega" not in df_gan_train.columns:
            raise ValueError("CondNormalizer.fit requires 'vx' and 'omega' columns")
        vx = df_gan_train["vx"].astype(np.float64).to_numpy()
        om = df_gan_train["omega"].astype(np.float64).to_numpy()
        if not np.all(np.isfinite(vx)) or not np.all(np.isfinite(om)):
            raise ValueError("CondNormalizer.fit got NaN/Inf in (vx, omega)")
        mean = np.array([vx.mean(), om.mean()], dtype=np.float64)
        std = np.array([vx.std(), om.std()], dtype=np.float64)
        std = np.where(std < cls.EPS, cls.EPS, std)
        return cls(mean=mean, std=std)

    def transform(self, vx: float | np.ndarray,
                  omega: float | np.ndarray) -> np.ndarray:
        """Returns z-scored (vx, omega) stacked along the last axis."""
        v = np.asarray(vx, dtype=np.float64)
        o = np.asarray(omega, dtype=np.float64)
        z = np.stack([(v - self.mean[0]) / self.std[0],
                      (o - self.mean[1]) / self.std[1]], axis=-1)
        return z.astype(np.float32)

    def inverse(self, vx_z: float | np.ndarray,
                omega_z: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = np.asarray(vx_z, dtype=np.float64) * self.std[0] + self.mean[0]
        o = np.asarray(omega_z, dtype=np.float64) * self.std[1] + self.mean[1]
        return v.astype(np.float32), o.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "mean": [float(self.mean[0]), float(self.mean[1])],
            "std": [float(self.std[0]), float(self.std[1])],
            "feature_order": ["vx", "omega"],
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "CondNormalizer":
        with open(path, "r") as f:
            blob = json.load(f)
        if blob.get("feature_order") != ["vx", "omega"]:
            raise ValueError(f"normalizer.json has unexpected feature_order: {blob.get('feature_order')}")
        return cls(
            mean=np.asarray(blob["mean"], dtype=np.float64),
            std=np.asarray(blob["std"], dtype=np.float64),
        )

    def apply_to_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add `vx_z` and `omega_z` columns in-place style (returns new df)."""
        out = df.copy()
        z = self.transform(out["vx"].to_numpy(), out["omega"].to_numpy())
        out["vx_z"] = z[..., 0].astype(np.float32)
        out["omega_z"] = z[..., 1].astype(np.float32)
        return out
