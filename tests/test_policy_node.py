"""Phase-6 (MASTER_PLAN section 12.5/12.6) tests for the steering-policy node.

These tests exercise the *numeric* layer of `brob.ros.policy_node` -- the part
that converts a raw (N, 3) point cloud into a normalized range-image tensor and
runs a Phase-5 checkpoint. The ROS layer (rclpy / sensor_msgs imports) is
intentionally guarded behind `main()` so these tests never need ROS installed.

Train-vs-deploy parity is the load-bearing assertion: the same `(1, 1, H, W)`
tensor that comes out of `points_to_range_image_tensor` is what
`RangeImageDataset.__getitem__` would have produced for the same cloud.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest
import torch

from brob.data.projection import load_projection_config, project_to_range_image
from brob.models.policy import build_policy
from brob.ros.policy_node import (
    load_policy_for_inference,
    points_to_range_image_tensor,
    run_policy_step,
)


# ---------------------------------------------------------------------------
# Synthetic LiDAR cloud (mirrors tests/test_projection.py)
# ---------------------------------------------------------------------------
def _ring_cloud(n_rings: int = 16, points_per_ring: int = 256, seed: int = 0,
                pitch_lo_deg: float = -10.0, pitch_hi_deg: float = 10.0,
                r_min: float = 1.0, r_max: float = 25.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pitches = np.deg2rad(np.linspace(pitch_lo_deg, pitch_hi_deg, n_rings))
    yaws = np.linspace(-np.pi, np.pi, points_per_ring, endpoint=False)
    pitches = pitches[:, None] + rng.normal(scale=0.001, size=(n_rings, points_per_ring))
    yaws = yaws[None, :] + rng.normal(scale=0.001, size=(n_rings, points_per_ring))
    ranges = rng.uniform(r_min, r_max, size=(n_rings, points_per_ring))
    pf, yf, rf = pitches.ravel(), yaws.ravel(), ranges.ravel()
    z = rf * np.sin(pf)
    xy = rf * np.cos(pf)
    x = xy * np.cos(yf)
    y = xy * np.sin(yf)
    return np.column_stack([x, y, z]).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. shape + dtype + range
# ---------------------------------------------------------------------------
def test_points_to_range_image_tensor_shape_and_dtype():
    cfg = load_projection_config()
    cloud = _ring_cloud(seed=0,
                        pitch_lo_deg=cfg["fov_down_deg"] + 1.0,
                        pitch_hi_deg=cfg["fov_up_deg"] - 1.0)
    x = points_to_range_image_tensor(cloud, config=cfg)
    assert x.shape == (1, 1, cfg["H"], cfg["W"])
    assert x.dtype == torch.float32
    assert x.min().item() >= 0.0
    assert x.max().item() <= 1.0


def test_points_to_range_image_tensor_rejects_bad_shape():
    with pytest.raises(ValueError):
        points_to_range_image_tensor(np.zeros((10, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        points_to_range_image_tensor(np.zeros((10,), dtype=np.float32))


def test_points_to_range_image_tensor_accepts_list_input():
    """A python list of triples should auto-convert to (N, 3) float32."""
    pts = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.1], [-1.0, 0.0, -0.1]]
    x = points_to_range_image_tensor(pts)
    cfg = load_projection_config()
    assert x.shape == (1, 1, cfg["H"], cfg["W"])


# ---------------------------------------------------------------------------
# 2. parity with RangeImageDataset preprocessing
# ---------------------------------------------------------------------------
def test_train_vs_deploy_parity_byte_exact():
    """The ROS preprocessing must produce the exact tensor that the
    RangeImageDataset would have produced for the same cloud (Phase-2 contract,
    MASTER_PLAN section 4.1)."""
    cfg = load_projection_config()
    cloud = _ring_cloud(seed=7,
                        pitch_lo_deg=cfg["fov_down_deg"] + 1.0,
                        pitch_hi_deg=cfg["fov_up_deg"] - 1.0)
    img = project_to_range_image(
        cloud,
        H=cfg["H"], W=cfg["W"],
        fov_up_deg=cfg["fov_up_deg"], fov_down_deg=cfg["fov_down_deg"],
        max_range=cfg["max_range"], min_range=cfg["min_range"],
    )
    img_norm = np.clip(img, 0.0, cfg["max_range"]) / cfg["max_range"]
    ref = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0)

    via_helper = points_to_range_image_tensor(cloud, config=cfg)
    assert torch.equal(via_helper, ref), \
        "ROS-side preprocessing diverged from the dataset path"


# ---------------------------------------------------------------------------
# 3. ckpt round-trip (in-memory model -> tmp file -> load_policy_for_inference)
# ---------------------------------------------------------------------------
def _save_phase5_style_ckpt(tmp_path: str, arch: str = "small_cnn") -> str:
    model = build_policy(arch=arch, in_ch=1, dropout=0.0, seed=0)
    blob = {"model": model.state_dict(), "arch": arch, "epoch": 7,
            "best_val_loss": 0.123}
    torch.save(blob, tmp_path)
    return tmp_path


def test_load_policy_for_inference_phase5_layout():
    with tempfile.TemporaryDirectory() as td:
        ckpt = _save_phase5_style_ckpt(os.path.join(td, "best.pth"))
        model, dev = load_policy_for_inference(ckpt, arch="small_cnn", device="cpu")
        assert next(model.parameters()).device.type == "cpu"
        assert dev.type == "cpu"
        # Predict on zeros and confirm shape.
        cfg = load_projection_config()
        x = torch.zeros(1, 1, cfg["H"], cfg["W"], dtype=torch.float32)
        vx, om = run_policy_step(model, x, dev)
        assert isinstance(vx, float) and isinstance(om, float)


def test_load_policy_for_inference_raw_state_dict():
    """A bare state_dict (legacy save format) should also load."""
    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "raw.pth")
        torch.save(build_policy(arch="small_cnn", seed=0).state_dict(), ckpt)
        model, dev = load_policy_for_inference(ckpt, arch="small_cnn", device="cpu")
        x = torch.zeros(1, 1, 64, 1024)
        vx, om = run_policy_step(model, x, dev)
        assert isinstance(vx, float) and isinstance(om, float)


def test_load_policy_for_inference_bad_path():
    with pytest.raises(FileNotFoundError):
        load_policy_for_inference("/nonexistent/no.pth", arch="small_cnn", device="cpu")


# ---------------------------------------------------------------------------
# 4. End-to-end: cloud -> tensor -> policy -> (vx, omega) tuple
# ---------------------------------------------------------------------------
def test_end_to_end_inference_on_synthetic_cloud():
    cfg = load_projection_config()
    cloud = _ring_cloud(seed=1,
                        pitch_lo_deg=cfg["fov_down_deg"] + 1.0,
                        pitch_hi_deg=cfg["fov_up_deg"] - 1.0)
    x = points_to_range_image_tensor(cloud, config=cfg)
    model = build_policy(arch="small_cnn", in_ch=1, dropout=0.0, seed=42)
    model.eval()
    vx, om = run_policy_step(model, x, torch.device("cpu"))
    # The exact values depend on init -- we just check finiteness and type.
    assert np.isfinite(vx) and np.isfinite(om)
    assert -10.0 < vx < 10.0
    assert -10.0 < om < 10.0


def test_run_policy_step_rejects_batched_input():
    model = build_policy(arch="small_cnn", seed=0).eval()
    x = torch.zeros(2, 1, 64, 1024)  # batch=2 -- should error
    with pytest.raises(ValueError):
        run_policy_step(model, x, torch.device("cpu"))


def test_run_policy_step_accepts_3d_input():
    """A (1, H, W) or (C, H, W)=(1, 64, 1024) tensor should be auto-batched."""
    model = build_policy(arch="small_cnn", seed=0).eval()
    x = torch.zeros(1, 64, 1024)
    vx, om = run_policy_step(model, x, torch.device("cpu"))
    assert isinstance(vx, float) and isinstance(om, float)
