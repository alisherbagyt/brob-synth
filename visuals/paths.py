"""Path helpers for visualization outputs."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    here = Path(__file__).resolve()
    return here.parents[1]


def results_dir() -> Path:
    return repo_root() / "results"


def figures_dir() -> Path:
    return results_dir() / "figures"


def ensure_dir(path: os.PathLike | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

