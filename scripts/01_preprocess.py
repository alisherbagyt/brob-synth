import os
import sys
import numpy as np
import pandas as pd

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from brob.data.ingest import iter_lidar_frames, load_metadata
from brob.data.projection import project_to_range_image
from brob.data.conditioning import compute_velocities, build_manifest


def main():
    RAW_DIR = "data/raw"
    PROC_DIR = "data/processed"
    RANGE_DIR = os.path.join(PROC_DIR, "range")
    os.makedirs(RANGE_DIR, exist_ok=True)

    LIDAR_ZIP = os.path.join(RAW_DIR, "lidar.zip")
    META_ZIP = os.path.join(RAW_DIR, "metadata.zip")

    # 1. Load Metadata First
    print("--- Step 1: Loading Metadata ---")
    metadata = load_metadata(META_ZIP)

    # 2. Process LiDAR and capture the frame IDs we actually have
    print("--- Step 2: Projecting LiDAR ---")
    available_frame_ids = []

    # Adjust FOV if you want to fill more of the image:
    # try fov_up=30.0, fov_down=-30.0 if data looks cut off
    for frame_id, cloud in iter_lidar_frames(LIDAR_ZIP):
        range_img = project_to_range_image(cloud, H=64, W=512)
        out_path = os.path.join(RANGE_DIR, f"{frame_id:06d}.npy")
        np.save(out_path, range_img)
        available_frame_ids.append(frame_id)

        if len(available_frame_ids) % 500 == 0:
            print(f"Processed {len(available_frame_ids)} frames...")

    # 3. Alignment
    # TartanGround pose files are usually 1-to-1 with the LIDAR sequence
    # We assign the frame IDs from the files to the metadata rows
    if len(available_frame_ids) == len(metadata):
        metadata['frame_id'] = available_frame_ids
    else:
        print(f"Warning: Frame mismatch. LiDAR: {len(available_frame_ids)}, Poses: {len(metadata)}")
        # If mismatch, we assume the first N rows of metadata match the first N LiDAR frames
        min_len = min(len(available_frame_ids), len(metadata))
        metadata = metadata.iloc[:min_len].copy()
        metadata['frame_id'] = available_frame_ids[:min_len]

    # 4. Conditioning
    print("--- Step 3: Computing Kinematics ---")
    metadata = compute_velocities(metadata)

    # 5. Manifest
    print("--- Step 4: Saving Manifest ---")
    manifest = build_manifest(metadata, RANGE_DIR)
    manifest.to_csv(os.path.join(PROC_DIR, "manifest.csv"), index=False)

    print("\nPre-processing Complete!")
    print(f"Total valid frames in manifest: {len(manifest)}")
    print(manifest[['vx', 'omega', 'height']].agg(['mean', 'std', 'min', 'max']))


if __name__ == "__main__":
    main()