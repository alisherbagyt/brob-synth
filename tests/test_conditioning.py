"""Phase-2 conditioning contract.

MASTER_PLAN section 8.5: smoothed velocity variance < raw velocity variance,
i.e. Savitzky-Golay actually reduces noise rather than amplifying it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from brob.data.conditioning import (
    _load_smoothing_config,
    compute_velocities,
    smoothing_improvement,
)


def _synthetic_pose_dataframe(n: int = 400, dt: float = 0.1, seed: int = 0) -> pd.DataFrame:
    """Build a moving-along-x trajectory with multiplicative Gaussian noise on
    each step. The smoothed signal must have lower std than the raw one.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    x = 1.0 * t + rng.normal(scale=0.05, size=n)  # ~ vx 1.0 m/s + noise
    y = 0.05 * np.sin(0.2 * t) + rng.normal(scale=0.01, size=n)
    z = np.full(n, 1.5, dtype=np.float64)
    yaw = 0.05 * np.sin(0.1 * t) + rng.normal(scale=0.02, size=n)
    qz = np.sin(yaw / 2)
    qw = np.cos(yaw / 2)
    qx = np.zeros(n)
    qy = np.zeros(n)
    return pd.DataFrame({"x": x, "y": y, "z": z, "qx": qx, "qy": qy, "qz": qz, "qw": qw})


def test_smoothing_reduces_velocity_variance():
    df = _synthetic_pose_dataframe(n=400, dt=0.1, seed=42)
    out = compute_velocities(df, dt=0.1)
    assert "vx_raw" in out.columns and "vx_smooth" in out.columns
    assert "omega_raw" in out.columns and "omega_smooth" in out.columns

    raw_std = float(np.nanstd(out["vx_raw"].values))
    smooth_std = float(np.nanstd(out["vx_smooth"].values))
    assert smooth_std < raw_std, (
        f"Savitzky-Golay must reduce vx variance: raw_std={raw_std:.4f}, "
        f"smooth_std={smooth_std:.4f}"
    )


def test_smoothing_improvement_helper_matches_definition():
    raw = np.random.default_rng(0).normal(scale=1.0, size=500)
    # smoothed = halved std
    smooth = raw * 0.5
    drop = smoothing_improvement(raw, smooth)
    assert abs(drop - 0.5) < 1e-9


def test_active_columns_are_smoothed_when_enabled():
    cfg = _load_smoothing_config()
    df = _synthetic_pose_dataframe(n=200, dt=0.1, seed=1)
    out = compute_velocities(df, dt=0.1, smoothing=cfg)
    if cfg.get("enabled", True):
        # vx and omega must equal vx_smooth and omega_smooth
        assert np.allclose(out["vx"].values, out["vx_smooth"].values)
        assert np.allclose(out["omega"].values, out["omega_smooth"].values)


def test_height_column_is_present():
    df = _synthetic_pose_dataframe(n=50, dt=0.1)
    out = compute_velocities(df, dt=0.1)
    assert "height" in out.columns
    assert np.allclose(out["height"].values, 1.5)
