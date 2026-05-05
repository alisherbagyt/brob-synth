"""Multi-trajectory ingest for TartanGround Urban subset.

Phase-2 contract (MASTER_PLAN section 8.1):

The on-disk layout is

    data/raw/<env>/data_diff/<traj>/{lidar.zip, imu.zip, metadata.zip}

So every (env, traj) pair maps to a single directory, and the loaders take
explicit `(raw_dir, env, traj)` arguments rather than hardcoded paths. The
v1 flat layout `data/raw/{lidar.zip, metadata.zip}` is no longer supported;
if it's detected we raise an error with a clear message instead of trying to
silently auto-migrate (the migration would be ambiguous about which env/traj
to assign).
"""

from __future__ import annotations

import io
import os
import re
import zipfile
from typing import Iterator, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Filename helpers
# ---------------------------------------------------------------------------

def parse_frame_id(filename: str) -> int:
    """Extract the first contiguous integer in the basename. -1 if none."""
    matches = re.findall(r"\d+", os.path.basename(filename))
    return int(matches[0]) if matches else -1


def load_pointcloud_bytes(data: bytes, ext: str) -> np.ndarray:
    """Decode raw LiDAR bytes into an (N, 3) float32 array.

    Supports `.ply` (TartanGround default) and `.npy` for the convenience of
    tests. The `.ply` path goes through Open3D, which writes a tempfile
    because the Python API requires a path -- this is fine, the tempfile
    lives on a local disk and gets cleaned up immediately.
    """
    if ext == ".ply":
        import tempfile

        import open3d as o3d
        with tempfile.NamedTemporaryFile(suffix=".ply", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            pcd = o3d.io.read_point_cloud(tmp_path)
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return np.asarray(pcd.points, dtype=np.float32)
    if ext == ".npy":
        return np.load(io.BytesIO(data))
    raise ValueError(f"Unsupported extension: {ext}")


# ---------------------------------------------------------------------------
# Multi-trajectory layout helpers
# ---------------------------------------------------------------------------

def trajectory_dir(raw_dir: str, env: str, traj: str) -> str:
    return os.path.join(raw_dir, env, "data_diff", traj)


def lidar_zip_path(raw_dir: str, env: str, traj: str) -> str:
    return os.path.join(trajectory_dir(raw_dir, env, traj), "lidar.zip")


def metadata_zip_path(raw_dir: str, env: str, traj: str) -> str:
    return os.path.join(trajectory_dir(raw_dir, env, traj), "metadata.zip")


def list_trajectories(raw_dir: str) -> list[Tuple[str, str]]:
    """Return [('downtown', 'p1000'), ('downtown', 'p1001'), ...] for every
    (env, traj) pair found on disk under `raw_dir`. Quietly ignores
    directories without the expected zips so partial downloads don't poison
    the audit / preprocess.
    """
    out: list[Tuple[str, str]] = []
    if not os.path.isdir(raw_dir):
        return out
    for env in sorted(os.listdir(raw_dir)):
        env_diff = os.path.join(raw_dir, env, "data_diff")
        if not os.path.isdir(env_diff):
            continue
        for traj in sorted(os.listdir(env_diff)):
            tdir = os.path.join(env_diff, traj)
            if (os.path.exists(os.path.join(tdir, "lidar.zip"))
                    and os.path.exists(os.path.join(tdir, "metadata.zip"))):
                out.append((env, traj))
    return out


def _check_v1_flat_layout(raw_dir: str) -> None:
    """If we still see `data/raw/lidar.zip` without an env/traj folder,
    raise loud and stop. Auto-migration is unsafe — we'd have to guess the
    (env, traj). The user is one `mv` away from the new layout.
    """
    if (os.path.exists(os.path.join(raw_dir, "lidar.zip"))
            and not list_trajectories(raw_dir)):
        raise FileNotFoundError(
            f"Detected legacy flat raw layout in {raw_dir}.\n"
            "Phase 2 requires data/raw/<env>/data_diff/<traj>/{lidar,imu,metadata}.zip.\n"
            "Move the existing files to e.g. data/raw/downtown/data_diff/p1000/."
        )


# ---------------------------------------------------------------------------
# Frame iterators
# ---------------------------------------------------------------------------

def iter_lidar_frames(raw_dir_or_zip: str,
                      env: str | None = None,
                      traj: str | None = None) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield `(frame_id, cloud)` in chronological order from a trajectory.

    Two calling conventions:

    1. Multi-trajectory (Phase-2 default):
           iter_lidar_frames(raw_dir="data/raw", env="downtown", traj="p1000")

    2. Direct zip path (audit code, tests):
           iter_lidar_frames("data/raw/downtown/data_diff/p1000/lidar.zip")
    """
    if env is not None and traj is not None:
        zip_path = lidar_zip_path(raw_dir_or_zip, env, traj)
    else:
        zip_path = raw_dir_or_zip

    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"lidar zip not found: {zip_path}")

    with zipfile.ZipFile(zip_path) as z:
        files = [f for f in z.namelist() if f.lower().endswith(".ply")]
        files.sort(key=parse_frame_id)
        for name in files:
            frame_id = parse_frame_id(name)
            cloud = load_pointcloud_bytes(z.read(name), ".ply")
            yield frame_id, cloud


def load_metadata(raw_dir_or_zip: str,
                  env: str | None = None,
                  traj: str | None = None) -> pd.DataFrame:
    """Load `pose_lcam_front.txt` for one (env, traj) and return columns
    `[x, y, z, qx, qy, qz, qw]`.

    Two calling conventions, mirroring `iter_lidar_frames`:

    1. load_metadata(raw_dir="data/raw", env="downtown", traj="p1000")
    2. load_metadata("data/raw/downtown/data_diff/p1000/metadata.zip")
    """
    if env is not None and traj is not None:
        zip_path = metadata_zip_path(raw_dir_or_zip, env, traj)
    else:
        zip_path = raw_dir_or_zip

    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"metadata zip not found: {zip_path}")

    with zipfile.ZipFile(zip_path) as z:
        target = "pose_lcam_front.txt"
        if target not in z.namelist():
            pose_files = [f for f in z.namelist()
                          if "pose" in f.lower() and f.endswith(".txt")]
            if not pose_files:
                raise FileNotFoundError(f"no pose_*.txt in {zip_path}")
            target = pose_files[0]
        with z.open(target) as f:
            df = pd.read_csv(f, sep=r"\s+", header=None,
                             names=["x", "y", "z", "qx", "qy", "qz", "qw"])
    return df


# ---------------------------------------------------------------------------
# Sanity helpers (used by audit and preprocess)
# ---------------------------------------------------------------------------

def count_lidar_frames(raw_dir_or_zip: str,
                       env: str | None = None,
                       traj: str | None = None) -> int:
    if env is not None and traj is not None:
        zip_path = lidar_zip_path(raw_dir_or_zip, env, traj)
    else:
        zip_path = raw_dir_or_zip
    with zipfile.ZipFile(zip_path) as z:
        return sum(1 for f in z.namelist() if f.lower().endswith(".ply"))
