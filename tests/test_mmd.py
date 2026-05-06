"""Phase-3 tests for the MMD suite (MASTER_PLAN section 8 / D8 / 9.3)."""

from __future__ import annotations

import numpy as np
import torch

from brob.eval.mmd import (
    diversity_per_cond,
    four_metric_suite,
    image_mmd2,
    mmd2_unbiased,
    per_bin_image_mmd2,
    pointcloud_mmd2,
)


def test_mmd_zero_for_identical_distributions():
    """MMD(P, P) should sit near zero with the unbiased estimator."""
    torch.manual_seed(0)
    x = torch.randn(64, 16)
    y = torch.randn(64, 16)
    val = mmd2_unbiased(x, y)
    # Two iid samples from the same N(0, I) — unbiased MMD^2 fluctuates
    # around 0 by ~1/n; we just need to be small.
    assert abs(val) < 0.2


def test_mmd_separates_obviously_different_distributions():
    torch.manual_seed(1)
    x = torch.randn(128, 8)
    y = torch.randn(128, 8) + 5.0  # huge mean shift
    val = mmd2_unbiased(x, y)
    assert val > 0.3, f"expected large MMD, got {val}"


def test_image_mmd_runs_on_4d_tensors():
    real = torch.rand(8, 1, 16, 32)
    fake = torch.rand(8, 1, 16, 32)
    val = image_mmd2(real, fake)
    assert isinstance(val, float)
    assert np.isfinite(val)


def test_per_bin_image_mmd_handles_missing_bins():
    real = torch.rand(8, 1, 16, 32)
    fake = torch.rand(8, 1, 16, 32)
    real_bins = [0, 0, 0, 0, 1, 1, 1, 1]
    fake_bins = [0, 0, 0, 0, 2, 2, 2, 2]   # bin 2 has no real partner
    out = per_bin_image_mmd2(real, real_bins, fake, fake_bins)
    assert set(out.keys()) == {0}, f"only the shared bin should be reported, got {out.keys()}"
    assert np.isfinite(out[0])


def test_pointcloud_mmd_runs():
    rng = np.random.default_rng(42)
    real = [rng.normal(size=(2000, 3)).astype(np.float32) for _ in range(8)]
    fake = [rng.normal(size=(2000, 3)).astype(np.float32) for _ in range(8)]
    val = pointcloud_mmd2(real, fake, n_points=512)
    assert np.isfinite(val)


def test_diversity_per_cond_positive_for_random_decoder():
    class _RandomDec(torch.nn.Module):
        def forward(self, z, cond):
            # Output depends on z so multiple draws differ.
            return torch.tanh(z[:, :8].view(-1, 1, 4, 2)) + 0.0 * cond[:, :1, None, None]

    dec = _RandomDec()
    cond = torch.randn(4, 2)
    val = diversity_per_cond(dec, cond, latent_dim=8, n_samples=8)
    assert val > 0.0


def test_four_metric_suite_keys():
    real = torch.rand(8, 1, 16, 32)
    fake = torch.rand(8, 1, 16, 32)
    out = four_metric_suite(real, fake)
    assert set(out.keys()) == {
        "image_mmd2", "per_bin_image_mmd2", "pointcloud_mmd2", "diversity_per_cond",
    }
    assert np.isfinite(out["image_mmd2"])


# ---------------------------------------------------------------------------
# Phase-4 baseline + gate (MASTER_PLAN section 10.2)
# ---------------------------------------------------------------------------

def test_real_vs_real_baseline_returns_finite_stats():
    from brob.eval.mmd import real_vs_real_baseline

    torch.manual_seed(0)
    real = torch.rand(64, 1, 8, 16)
    out = real_vs_real_baseline(real, n_iters=20, seed=0)
    assert out["n_iters"] == 20
    assert np.isfinite(out["mean"])
    assert np.isfinite(out["p95"])
    assert out["p95"] >= out["median"] - 1e-9
    # Same-source bootstrap MMD clusters near 0; well below 0.5.
    assert out["mean"] < 0.5


def test_gate_pass_logic():
    from brob.eval.mmd import gate_pass

    passed, ratio = gate_pass(0.10, baseline_p95=0.05, multiplier=3.0)
    assert ratio == 2.0
    assert passed is True

    passed, ratio = gate_pass(0.50, baseline_p95=0.05, multiplier=3.0)
    assert ratio == 10.0
    assert passed is False

    # Non-finite or zero baseline -> N/A pass.
    passed, ratio = gate_pass(0.10, baseline_p95=0.0, multiplier=3.0)
    assert passed is True
    assert np.isnan(ratio)
    passed, _ = gate_pass(float("nan"), baseline_p95=0.05, multiplier=3.0)
    assert passed is True
