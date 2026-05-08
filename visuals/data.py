"""Data loading helpers for visualization scripts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from brob.data.projection import load_projection_config

from .paths import repo_root


@dataclass(frozen=True)
class ManifestPaths:
    real: Path
    synth: Path


def default_manifests() -> ManifestPaths:
    root = repo_root()
    return ManifestPaths(
        real=root / "data" / "processed" / "manifest.csv",
        synth=root / "data" / "synthetic" / "manifest.csv",
    )


def load_manifest(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "range_path" not in df.columns:
        raise ValueError(f"manifest {path} missing 'range_path' column")
    return df


def load_range_image(path: str | Path, normalize: bool = True) -> np.ndarray:
    img = np.load(path).astype(np.float32)
    if normalize:
        cfg = load_projection_config()
        img = np.clip(img, 0.0, float(cfg["max_range"])) / float(cfg["max_range"])
    return img


def sample_rows(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def stack_range_images(paths: Iterable[str | Path], normalize: bool = True) -> np.ndarray:
    imgs = [load_range_image(p, normalize=normalize) for p in paths]
    return np.stack(imgs, axis=0)

