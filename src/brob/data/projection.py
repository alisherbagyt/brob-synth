"""Spherical projection between LiDAR point clouds and 2-D range images.

Phase-1 changes vs v1 (MASTER_PLAN section 7.3):

- Defaults now reflect the locked grid: 64 x 1024 (was 64 x 512) and a wider
  FOV bracket of [-35, +30] deg (was the under-sized +/-22.5).
- A `load_projection_config()` helper reads `configs/data.yaml` so that any
  call site (tests, scripts, ROS policy node) can stay consistent with the
  audit-locked numbers without duplicating constants.
- Round-trip `back_project(project_to_range_image(cloud))` is expected to
  retain >= 95 % of in-range points under the audit-locked FOV. This is
  enforced by `tests/test_projection.py` (added in Phase-1 deliverables).

The on-disk file `configs/data.yaml` is the single source of truth. If an
audit overwrites the FOV there, every consumer that calls
`load_projection_config()` picks it up automatically.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

# Default config file location relative to the repo root. We resolve it lazily
# so that consumers running from any CWD still find it.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_DEFAULT_CONFIG_PATH = os.path.join(_REPO_ROOT, "configs", "data.yaml")


@lru_cache(maxsize=4)
def load_projection_config(path: str | None = None) -> dict[str, Any]:
    """Read projection params from `configs/data.yaml`.

    Returns a dict with at minimum the keys: H, W, fov_up_deg, fov_down_deg,
    max_range, min_range. Cached because we call it on every batch in the
    dataset code path.
    """
    import yaml  # local import keeps this module fast at import time

    cfg_path = path or _DEFAULT_CONFIG_PATH
    if not os.path.exists(cfg_path):
        # Fall back silently to library defaults so unit tests that don't ship
        # a config still work.
        return {
            "H": 64,
            "W": 1024,
            "fov_up_deg": 30.0,
            "fov_down_deg": -35.0,
            "max_range": 50.0,
            "min_range": 0.1,
        }
    with open(cfg_path, "r") as f:
        raw = yaml.safe_load(f)
    # Pull only the projection-relevant keys; the YAML has more.
    return {
        "H": int(raw["H"]),
        "W": int(raw["W"]),
        "fov_up_deg": float(raw["fov_up_deg"]),
        "fov_down_deg": float(raw["fov_down_deg"]),
        "max_range": float(raw.get("max_range", 50.0)),
        "min_range": float(raw.get("min_range", 0.1)),
    }


# ---------------------------------------------------------------------------
# Forward projection: 3-D points -> 2-D range image
# ---------------------------------------------------------------------------

def project_to_range_image(
    points: np.ndarray,
    H: int = 64,
    W: int = 1024,
    fov_up_deg: float = 30.0,
    fov_down_deg: float = -35.0,
    max_range: float = 50.0,
    min_range: float = 0.1,
) -> np.ndarray:
    """Project an (N, 3) point cloud to an (H, W) range image.

    A pixel value of 0 means "no return". Points beyond `max_range` or closer
    than `min_range` are dropped. When multiple points fall in the same pixel
    the nearest one wins (we sort by descending range so the smaller value
    overwrites).
    """
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"expected (N, 3) cloud, got {points.shape}")

    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    r = np.linalg.norm(points, axis=1)

    valid = (r > min_range) & (r <= max_range)
    if not np.any(valid):
        return np.zeros((H, W), dtype=np.float32)
    x, y, z, r = x[valid], y[valid], z[valid], r[valid]

    yaw = np.arctan2(y, x)
    pitch = np.arcsin(np.clip(z / r, -1.0, 1.0))

    fov_up = np.deg2rad(fov_up_deg)
    fov_down = np.deg2rad(fov_down_deg)
    fov_tot = fov_up - fov_down
    if fov_tot <= 0:
        raise ValueError(f"fov_up_deg ({fov_up_deg}) must exceed fov_down_deg ({fov_down_deg})")

    # Map (yaw, pitch) -> (u, v) pixel coords. Same convention as the v1
    # implementation; only the resolution and FOV defaults changed.
    u = 0.5 * (1.0 - yaw / np.pi) * W
    v = (fov_up - pitch) / fov_tot * H

    # Drop points whose pitch is outside the FOV before clipping (clipping
    # would smear them into the top/bottom rows and inflate retention).
    in_fov = (v >= 0) & (v < H)
    u, v, r = u[in_fov], v[in_fov], r[in_fov]
    if u.size == 0:
        return np.zeros((H, W), dtype=np.float32)

    u_idx = np.clip(np.floor(u).astype(np.int32), 0, W - 1)
    v_idx = np.clip(np.floor(v).astype(np.int32), 0, H - 1)

    # Nearest-wins via descending sort.
    order = np.argsort(r)[::-1]
    range_image = np.zeros((H, W), dtype=np.float32)
    range_image[v_idx[order], u_idx[order]] = r[order].astype(np.float32)

    return range_image


# ---------------------------------------------------------------------------
# Inverse projection: 2-D range image -> 3-D points
# ---------------------------------------------------------------------------

def back_project(
    range_image: np.ndarray,
    fov_up_deg: float = 30.0,
    fov_down_deg: float = -35.0,
) -> np.ndarray:
    """Reconstruct an (M, 3) cloud from a range image. Pixels with value 0 are
    treated as "no return" and skipped.

    `M` <= the number of unique (v, u) pixels written by the forward pass. The
    audit's A5 check measures the round-trip ratio M / N_in_range and requires
    >= 95 %.
    """
    if range_image.ndim != 2:
        raise ValueError(f"expected 2-D range image, got shape {range_image.shape}")
    H, W = range_image.shape
    v, u = np.where(range_image > 0)
    r = range_image[v, u]
    if r.size == 0:
        return np.zeros((0, 3), dtype=np.float32)

    fov_up = np.deg2rad(fov_up_deg)
    fov_down = np.deg2rad(fov_down_deg)
    fov_tot = fov_up - fov_down

    pitch = fov_up - (v + 0.5) / H * fov_tot
    yaw = (1.0 - (u + 0.5) / W * 2.0) * np.pi

    z = r * np.sin(pitch)
    xy_len = r * np.cos(pitch)
    x = xy_len * np.cos(yaw)
    y = xy_len * np.sin(yaw)
    return np.column_stack((x, y, z)).astype(np.float32)


# ---------------------------------------------------------------------------
# Convenience wrappers that pull params from configs/data.yaml
# ---------------------------------------------------------------------------

def project_from_config(points: np.ndarray, config_path: str | None = None) -> np.ndarray:
    cfg = load_projection_config(config_path)
    return project_to_range_image(
        points,
        H=cfg["H"],
        W=cfg["W"],
        fov_up_deg=cfg["fov_up_deg"],
        fov_down_deg=cfg["fov_down_deg"],
        max_range=cfg["max_range"],
        min_range=cfg["min_range"],
    )


def back_project_from_config(range_image: np.ndarray, config_path: str | None = None) -> np.ndarray:
    cfg = load_projection_config(config_path)
    return back_project(range_image, fov_up_deg=cfg["fov_up_deg"], fov_down_deg=cfg["fov_down_deg"])
