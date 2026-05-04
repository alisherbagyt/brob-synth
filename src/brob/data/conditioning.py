import os
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R


def compute_velocities(metadata: pd.DataFrame, dt: float = 0.1) -> pd.DataFrame:
    """
    Finite-difference poses to get $v_x$ and $\omega$.
    """
    df = metadata.copy().reset_index(drop=True)

    # 1. Position delta
    pos = df[['x', 'y', 'z']].values
    d_pos = np.diff(pos, axis=0, prepend=pos[:1])

    # 2. Orientation delta
    quats = df[['qx', 'qy', 'qz', 'qw']].values
    rotations = R.from_quat(quats)
    yaws = rotations.as_euler('zyx')[:, 0]

    d_yaw = np.diff(yaws, prepend=yaws[0])
    d_yaw = (d_yaw + np.pi) % (2 * np.pi) - np.pi  # Normalize to [-pi, pi]

    # 3. Calculate Body-frame Forward Velocity (vx)
    # Project the world-frame displacement (dx, dy) onto the robot's current heading
    vx = (d_pos[:, 0] * np.cos(yaws) + d_pos[:, 1] * np.sin(yaws)) / dt
    omega = d_yaw / dt

    df['vx'] = vx.astype(np.float32)
    df['omega'] = omega.astype(np.float32)
    df['height'] = df['z'].astype(np.float32)

    return df


def build_manifest(metadata: pd.DataFrame, range_dir: str) -> pd.DataFrame:
    """Maps frame_ids to saved .npy files and conditions."""
    # Ensure range_path points to existing files
    metadata['range_path'] = metadata['frame_id'].apply(
        lambda fid: os.path.abspath(os.path.join(range_dir, f"{int(fid):06d}.npy"))
    )

    # Verify file existence on disk
    metadata['exists'] = metadata['range_path'].apply(os.path.exists)
    manifest = metadata[metadata['exists']].copy()

    return manifest[['frame_id', 'range_path', 'vx', 'omega', 'height']]