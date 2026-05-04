import os
import re
import io
import zipfile
import numpy as np
import pandas as pd
from typing import Iterator, Tuple


def parse_frame_id(filename: str) -> int:
    """Extracts the first continuous integer found in a filename."""
    matches = re.findall(r'\d+', os.path.basename(filename))
    return int(matches[0]) if matches else -1


def load_pointcloud_bytes(data: bytes, ext: str) -> np.ndarray:
    """Parses raw pointcloud bytes into an (N, 3) float32 array."""
    if ext == '.ply':
        import open3d as o3d
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.ply', delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        pcd = o3d.io.read_point_cloud(tmp_path)
        os.remove(tmp_path)
        return np.asarray(pcd.points, dtype=np.float32)
    elif ext == '.npy':
        return np.load(io.BytesIO(data))
    else:
        raise ValueError(f"Unsupported extension: {ext}")


def iter_lidar_frames(zip_path: str) -> Iterator[Tuple[int, np.ndarray]]:
    """Yields (frame_id, point_cloud) in chronological order based on frame_id."""
    with zipfile.ZipFile(zip_path) as z:
        files = [f for f in z.namelist() if f.lower().endswith('.ply')]
        # CRITICAL: Sort by the frame index extracted from the name
        files.sort(key=parse_frame_id)

        for name in files:
            frame_id = parse_frame_id(name)
            data_bytes = z.read(name)
            cloud = load_pointcloud_bytes(data_bytes, '.ply')
            yield frame_id, cloud


def load_metadata(metadata_zip: str) -> pd.DataFrame:
    """
    Loads TartanGround pose text files.
    Format is typically: tx ty tz qx qy qz qw
    """
    with zipfile.ZipFile(metadata_zip) as z:
        # We target the front camera pose as the primary reference
        target_file = "pose_lcam_front.txt"
        if target_file not in z.namelist():
            # Fallback to any file starting with 'pose' if specific one isn't found
            pose_files = [f for f in z.namelist() if 'pose' in f and f.endswith('.txt')]
            if not pose_files:
                raise FileNotFoundError(f"Could not find any pose .txt files in {metadata_zip}")
            target_file = pose_files[0]

        print(f"Loading metadata from: {target_file}")
        with z.open(target_file) as f:
            # TartanGround uses space-delimited text files
            df = pd.read_csv(f, sep=r'\s+', header=None,
                             names=['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
    return df