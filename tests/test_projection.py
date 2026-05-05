"""Phase-1 round-trip retention contract.

MASTER_PLAN section 7.2, check A5: round-trip retention >= 95% under the
audit-locked FOV. This test uses synthetic clouds shaped like LiDAR returns
(sparse, ring-structured, within FOV) so it can run without any data
download.

If you change the defaults in `configs/data.yaml` you SHOULD see this test
either still pass (good — the new FOV is well-fitted) or fail with a
retention number printed out (bad — the new FOV doesn't cover the data).
"""

from __future__ import annotations

import numpy as np
import pytest

from brob.data.projection import (
    back_project,
    load_projection_config,
    project_to_range_image,
)


def _synthetic_lidar_cloud(n_rings: int = 32, points_per_ring: int = 1024,
                           pitch_lo_deg: float = -30.0, pitch_hi_deg: float = 25.0,
                           range_min: float = 1.0, range_max: float = 30.0,
                           seed: int = 0) -> np.ndarray:
    """A dense, ring-structured, FOV-respecting synthetic cloud.

    Points lie strictly inside the audit FOV bracket so retention should be
    very high (~ all of them survive bucketing). We pick rings smaller than
    the H of the image so we don't accidentally land >1 point in the same
    pixel and make the test trivially pass at high N.
    """
    rng = np.random.default_rng(seed)
    pitches = np.deg2rad(np.linspace(pitch_lo_deg, pitch_hi_deg, n_rings))
    yaws = np.linspace(-np.pi, np.pi, points_per_ring, endpoint=False)
    # Add small random jitter so points don't perfectly stack.
    pitches = pitches[:, None] + rng.normal(scale=0.001, size=(n_rings, points_per_ring))
    yaws_grid = yaws[None, :] + rng.normal(scale=0.001, size=(n_rings, points_per_ring))
    ranges = rng.uniform(range_min, range_max, size=(n_rings, points_per_ring))

    pitch_flat = pitches.ravel()
    yaw_flat = yaws_grid.ravel()
    r_flat = ranges.ravel()

    z = r_flat * np.sin(pitch_flat)
    xy = r_flat * np.cos(pitch_flat)
    x = xy * np.cos(yaw_flat)
    y = xy * np.sin(yaw_flat)
    return np.column_stack([x, y, z]).astype(np.float32)


def test_round_trip_retention_synthetic():
    cfg = load_projection_config()
    cloud = _synthetic_lidar_cloud(
        n_rings=32, points_per_ring=512,
        pitch_lo_deg=cfg["fov_down_deg"] + 1.0,   # stay strictly inside FOV
        pitch_hi_deg=cfg["fov_up_deg"]   - 1.0,
        range_min=cfg["min_range"] + 0.5,
        range_max=min(cfg["max_range"] - 0.5, 30.0),
    )

    img = project_to_range_image(
        cloud,
        H=cfg["H"], W=cfg["W"],
        fov_up_deg=cfg["fov_up_deg"], fov_down_deg=cfg["fov_down_deg"],
        max_range=cfg["max_range"], min_range=cfg["min_range"],
    )
    back = back_project(img, fov_up_deg=cfg["fov_up_deg"], fov_down_deg=cfg["fov_down_deg"])

    # Number of unique (v, u) pixels written; this is the upper bound on
    # back-projected M (each pixel emits exactly one point on inverse). The
    # retention check compares that to the number of in-FOV / in-range source
    # points; with non-trivial duplication some loss is expected at high
    # density, so we assert the pixel-occupancy ratio is high relative to the
    # # of unique angular cells the cloud actually covers.
    n_pixels_written = int((img > 0).sum())
    n_back = back.shape[0]
    assert n_back == n_pixels_written, "back-project must emit one point per non-zero pixel"

    # Cell coverage ratio: how many distinct azimuth-bin x channel cells the
    # cloud SHOULD have hit. With 32 rings and 512 yaws, we should cover
    # min(32 * 512, 64*1024) = 16384 unique cells (capped by image size).
    expected_cells = min(32 * 512, cfg["H"] * cfg["W"])
    coverage = n_pixels_written / expected_cells
    assert coverage >= 0.95, (
        f"projection lost too many cells: wrote {n_pixels_written} of an "
        f"expected {expected_cells} ({coverage:.3f}). "
        f"Check FOV in configs/data.yaml or audit report A5."
    )


def test_back_project_inverse_consistency_within_pixel_quantization():
    """Back-projecting and re-projecting the same image should be a fixed point.

    This guards against accidental sign flips or off-by-one in the (u, v) <->
    (yaw, pitch) mapping; if the inverse is correct the second projection
    yields exactly the same image (up to pixel-binning ties, which are zero
    here because we go through the inverse first).
    """
    cfg = load_projection_config()
    cloud = _synthetic_lidar_cloud(
        n_rings=8, points_per_ring=64,
        pitch_lo_deg=cfg["fov_down_deg"] + 2.0,
        pitch_hi_deg=cfg["fov_up_deg"]   - 2.0,
    )
    img1 = project_to_range_image(
        cloud, H=cfg["H"], W=cfg["W"],
        fov_up_deg=cfg["fov_up_deg"], fov_down_deg=cfg["fov_down_deg"],
        max_range=cfg["max_range"], min_range=cfg["min_range"],
    )
    back = back_project(img1, fov_up_deg=cfg["fov_up_deg"], fov_down_deg=cfg["fov_down_deg"])
    img2 = project_to_range_image(
        back, H=cfg["H"], W=cfg["W"],
        fov_up_deg=cfg["fov_up_deg"], fov_down_deg=cfg["fov_down_deg"],
        max_range=cfg["max_range"], min_range=cfg["min_range"],
    )

    # The two images must agree on which pixels are filled.
    assert np.array_equal(img1 > 0, img2 > 0), "fixed-point property violated"
    # Range values within filled pixels should be very close (allow a tiny
    # eps for cos/sin round-trip floating point).
    mask = img1 > 0
    if mask.any():
        delta = np.abs(img1[mask] - img2[mask]).max()
        assert delta < 1e-3, f"max range delta {delta} after round-trip too large"


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_round_trip_retention_random_seeds(seed):
    """Same as the main retention test but with multiple random seeds, to
    catch projection bugs that only manifest with certain point distributions.
    """
    cfg = load_projection_config()
    cloud = _synthetic_lidar_cloud(
        n_rings=16, points_per_ring=256,
        pitch_lo_deg=cfg["fov_down_deg"] + 1.0,
        pitch_hi_deg=cfg["fov_up_deg"]   - 1.0,
        range_min=cfg["min_range"] + 0.5,
        range_max=min(cfg["max_range"] - 0.5, 25.0),
        seed=seed,
    )
    img = project_to_range_image(
        cloud, H=cfg["H"], W=cfg["W"],
        fov_up_deg=cfg["fov_up_deg"], fov_down_deg=cfg["fov_down_deg"],
        max_range=cfg["max_range"], min_range=cfg["min_range"],
    )
    n_pixels = int((img > 0).sum())
    expected = min(16 * 256, cfg["H"] * cfg["W"])
    assert n_pixels / expected >= 0.95, f"seed {seed}: coverage {n_pixels}/{expected}"
