"""Pose -> body-frame velocity conditioning, with Savitzky-Golay smoothing.

Phase-1 changes vs v1 (MASTER_PLAN section 7.4):

- Adds `vx_smooth` / `omega_smooth` columns from a Savitzky-Golay filter
  (window=5, polyorder=2) so that downstream code can train on a less-noisy
  conditioning signal.
- Keeps `vx_raw` / `omega_raw` columns alongside so the audit's check A6
  ("smoothed std drops by > 30 %") can quantify the improvement.
- The "primary" `vx` / `omega` columns now point at the smoothed series when
  smoothing is enabled in `configs/data.yaml`. This keeps every downstream
  consumer (dataset, normalizer, GAN) automatically on the smoothed signal
  without having to know that smoothing exists.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as R


def _load_smoothing_config() -> dict[str, Any]:
    """Pull velocity-smoothing config from configs/data.yaml. Returns sane
    defaults if the file is missing.
    """
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    cfg_path = os.path.join(repo_root, "configs", "data.yaml")
    if not os.path.exists(cfg_path):
        return {"enabled": True, "window": 5, "polyorder": 2}
    import yaml

    with open(cfg_path, "r") as f:
        raw = yaml.safe_load(f)
    smoothing = (raw or {}).get("velocity_smoothing", {}) or {}
    return {
        "enabled": bool(smoothing.get("enabled", True)),
        "window": int(smoothing.get("window", 5)),
        "polyorder": int(smoothing.get("polyorder", 2)),
    }


def _yaw_from_quat(quats: np.ndarray) -> np.ndarray:
    """Extract yaw (rotation around world z) from an (N, 4) (qx, qy, qz, qw) array."""
    rotations = R.from_quat(quats)
    return rotations.as_euler("zyx")[:, 0]


def _wrap_to_pi(angles: np.ndarray) -> np.ndarray:
    return (angles + np.pi) % (2 * np.pi) - np.pi


def compute_velocities(metadata: pd.DataFrame, dt: float = 0.1,
                       smoothing: dict[str, Any] | None = None) -> pd.DataFrame:
    r"""Finite-difference poses and (optionally) Savitzky-Golay-smooth them.

    Output columns added:
      - vx_raw, omega_raw   : finite-difference body-frame velocity
      - vx_smooth, omega_smooth : Savitzky-Golay-smoothed (NaN-filled if
                                  the trajectory is shorter than the window)
      - vx, omega           : the "active" series (smoothed if enabled in
                              configs/data.yaml, else raw)
      - height              : raw z; carried for completeness, dropped from
                              the GAN cond per D3 in the master plan.
    """
    df = metadata.copy().reset_index(drop=True)
    if len(df) < 2:
        # Nothing to differentiate; leave NaNs so downstream code can drop.
        for col in ("vx_raw", "omega_raw", "vx_smooth", "omega_smooth", "vx", "omega"):
            df[col] = np.nan
        df["height"] = df["z"].astype(np.float32) if "z" in df.columns else np.nan
        return df

    pos = df[["x", "y", "z"]].values.astype(np.float64)
    quats = df[["qx", "qy", "qz", "qw"]].values.astype(np.float64)
    yaws = _yaw_from_quat(quats)

    # Centred difference would be slightly nicer, but the v1 pipeline uses
    # forward finite-difference with `prepend`, which is what every existing
    # script and notebook expects. Keep the same.
    d_pos = np.diff(pos, axis=0, prepend=pos[:1])
    d_yaw = _wrap_to_pi(np.diff(yaws, prepend=yaws[0]))

    vx_raw = (d_pos[:, 0] * np.cos(yaws) + d_pos[:, 1] * np.sin(yaws)) / dt
    omega_raw = d_yaw / dt

    smoothing = smoothing or _load_smoothing_config()
    enabled = bool(smoothing.get("enabled", True))
    window = int(smoothing.get("window", 5))
    polyorder = int(smoothing.get("polyorder", 2))

    if enabled and len(df) >= window:
        vx_smooth = savgol_filter(vx_raw, window_length=window, polyorder=polyorder, mode="interp")
        omega_smooth = savgol_filter(omega_raw, window_length=window, polyorder=polyorder, mode="interp")
    else:
        # Trajectory too short to smooth, or smoothing disabled.
        vx_smooth = vx_raw.copy()
        omega_smooth = omega_raw.copy()

    df["vx_raw"] = vx_raw.astype(np.float32)
    df["omega_raw"] = omega_raw.astype(np.float32)
    df["vx_smooth"] = vx_smooth.astype(np.float32)
    df["omega_smooth"] = omega_smooth.astype(np.float32)
    df["vx"] = (vx_smooth if enabled else vx_raw).astype(np.float32)
    df["omega"] = (omega_smooth if enabled else omega_raw).astype(np.float32)
    df["height"] = df["z"].astype(np.float32)
    return df


def build_manifest(metadata: pd.DataFrame, range_dir: str,
                   env: str | None = None, traj: str | None = None) -> pd.DataFrame:
    """Map each pose row to its on-disk range image and emit the manifest.

    The Phase-1 contract carries `vx_raw`, `omega_raw`, `vx_smooth`,
    `omega_smooth` so the audit can compute A6 on the same manifest
    Phase-2 will consume.
    """
    metadata = metadata.copy()
    metadata["range_path"] = metadata["frame_id"].apply(
        lambda fid: os.path.abspath(os.path.join(range_dir, f"{int(fid):06d}.npy"))
    )
    metadata["exists"] = metadata["range_path"].apply(os.path.exists)
    manifest = metadata[metadata["exists"]].copy()

    if env is not None:
        manifest["env"] = env
    if traj is not None:
        manifest["traj"] = traj

    cols = [c for c in [
        "env", "traj", "frame_id", "range_path",
        "vx", "omega",
        "vx_raw", "omega_raw", "vx_smooth", "omega_smooth",
        "height",
    ] if c in manifest.columns]
    return manifest[cols]


# ---------------------------------------------------------------------------
# Stand-alone helper used by the audit (A6)
# ---------------------------------------------------------------------------

def smoothing_improvement(vx_raw: np.ndarray, vx_smooth: np.ndarray) -> float:
    """Fractional drop in std from raw -> smoothed. >= 0.30 is the audit pass.

    A negative number means smoothing made the signal NOISIER (very bad sign;
    indicates a coding error or a truly stationary trajectory).
    """
    s_raw = float(np.nanstd(vx_raw))
    s_smooth = float(np.nanstd(vx_smooth))
    if s_raw == 0.0:
        return 0.0
    return (s_raw - s_smooth) / s_raw
