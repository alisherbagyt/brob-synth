import numpy as np


def project_to_range_image(
        points: np.ndarray,
        H: int = 64,
        W: int = 512,
        fov_up_deg: float = 22.5,
        fov_down_deg: float = -22.5,
        max_range: float = 50.0,
) -> np.ndarray:
    """Projects 3D points to a 2D range image."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]

    # Calculate range
    r = np.linalg.norm(points, axis=1)

    # Filter points beyond max_range or effectively zero
    valid_mask = (r > 0.1) & (r <= max_range)
    x, y, z, r = x[valid_mask], y[valid_mask], z[valid_mask], r[valid_mask]

    # Calculate yaw and pitch
    yaw = np.arctan2(y, x)
    pitch = np.arcsin(z / r)

    # Convert FOV to radians
    fov_up = np.deg2rad(fov_up_deg)
    fov_down = np.deg2rad(fov_down_deg)
    fov_tot = fov_up - fov_down

    # Map to image coordinates (u, v)
    u = 0.5 * (1.0 - yaw / np.pi) * W
    v = (fov_up - pitch) / fov_tot * H

    u = np.clip(np.floor(u).astype(int), 0, W - 1)
    v = np.clip(np.floor(v).astype(int), 0, H - 1)

    # Sort by range descending so nearest points overwrite farther points in the image
    order = np.argsort(r)[::-1]
    v_sorted = v[order]
    u_sorted = u[order]
    r_sorted = r[order]

    range_image = np.zeros((H, W), dtype=np.float32)
    range_image[v_sorted, u_sorted] = r_sorted

    return range_image


def back_project(
        range_image: np.ndarray,
        fov_up_deg: float = 22.5,
        fov_down_deg: float = -22.5,
) -> np.ndarray:
    """Inverse: maps pixels with range > 0 back to 3D points."""
    H, W = range_image.shape
    v, u = np.where(range_image > 0)
    r = range_image[v, u]

    fov_up = np.deg2rad(fov_up_deg)
    fov_down = np.deg2rad(fov_down_deg)
    fov_tot = fov_up - fov_down

    # Reconstruct pitch and yaw
    pitch = fov_up - (v + 0.5) / H * fov_tot
    yaw = (1.0 - (u + 0.5) / W * 2.0) * np.pi

    # Reconstruct x, y, z
    z = r * np.sin(pitch)
    xy_len = r * np.cos(pitch)
    x = xy_len * np.cos(yaw)
    y = xy_len * np.sin(yaw)

    return np.column_stack((x, y, z)).astype(np.float32)