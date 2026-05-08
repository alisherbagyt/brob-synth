"""Phase-5 policy_eval + stats library tests (MASTER_PLAN section 11.3)."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from brob.eval.policy_eval import (
    per_bin_aggregate,
    per_frame_loss,
    predict_policy,
    smooth_l1_per_sample,
)
from brob.eval.stats import (
    aggregate_per_bin,
    bootstrap_ci_diff,
    bootstrap_ci_mean,
)


class _DummyDataset(Dataset):
    def __init__(self, n: int = 8, h: int = 64, w: int = 1024):
        self.n = n
        self.x = torch.zeros(n, 1, h, w, dtype=torch.float32)
        self.y = torch.zeros(n, 2, dtype=torch.float32)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        return self.x[i], self.y[i]


class _ConstPolicy(torch.nn.Module):
    """Predicts (vx, omega) = (0.5, -0.25) for any input."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        return torch.tensor([0.5, -0.25], dtype=torch.float32).expand(n, -1)


def test_predict_policy_const_shape():
    ds = _DummyDataset(n=10)
    pred = predict_policy(_ConstPolicy(), ds, batch_size=4, device="cpu")
    assert pred.shape == (10, 2)
    assert np.allclose(pred[:, 0], 0.5)
    assert np.allclose(pred[:, 1], -0.25)


def test_smooth_l1_per_sample_zero_when_match():
    pred = np.array([[0.5, -0.25]] * 5, dtype=np.float32)
    targ = np.array([[0.5, -0.25]] * 5, dtype=np.float32)
    losses = smooth_l1_per_sample(pred, targ)
    assert np.allclose(losses, 0.0)


def test_smooth_l1_per_sample_handles_small_offset():
    pred = np.array([[0.5, 0.0]], dtype=np.float32)
    targ = np.array([[0.0, 0.0]], dtype=np.float32)
    # element-wise smooth-L1: in the |x| < beta region, value = 0.5 * x^2 / beta
    losses = smooth_l1_per_sample(pred, targ, beta=1.0)  # 0.5 * (0.25 + 0) / 2
    expected = 0.5 * (0.5 ** 2) / 1.0 / 2  # mean over 2 components
    assert np.allclose(losses, expected, atol=1e-5)


def test_per_frame_loss_pipeline():
    ds = _DummyDataset(n=12)
    targets = np.zeros((12, 2), dtype=np.float32)
    bin_ids = np.array([0, 1, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2], dtype=np.int64)
    out = per_frame_loss(_ConstPolicy(), ds, targets, bin_ids=bin_ids,
                         batch_size=4, device="cpu")
    assert out["losses"].shape == (12,)
    assert out["bin_ids"].shape == (12,)
    # Per-bin agg should have 3 bins with equal predictions -> equal means.
    pb = per_bin_aggregate(out["losses"], out["bin_ids"])
    assert set(pb.keys()) == {0, 1, 2}
    means = [pb[b]["mean"] for b in (0, 1, 2)]
    assert np.allclose(means, means[0])


def test_bootstrap_ci_mean_on_constant_zero():
    ci = bootstrap_ci_mean([0.0] * 100, n_iters=200, seed=7)
    assert ci["mean"] == 0.0
    assert ci["lo"] == 0.0
    assert ci["hi"] == 0.0
    assert ci["n"] == 100


def test_bootstrap_ci_mean_handles_empty_and_singleton():
    ci_empty = bootstrap_ci_mean([], n_iters=100, seed=0)
    assert ci_empty["n"] == 0
    ci_single = bootstrap_ci_mean([1.5], n_iters=100, seed=0)
    assert ci_single["n"] == 1
    assert ci_single["mean"] == 1.5
    assert ci_single["lo"] == 1.5
    assert ci_single["hi"] == 1.5


def test_bootstrap_ci_mean_is_around_mean():
    rng = np.random.default_rng(0)
    samples = rng.normal(loc=2.0, scale=0.5, size=400)
    ci = bootstrap_ci_mean(samples, n_iters=500, seed=11)
    # Sample mean is well within the bootstrap CI by construction.
    assert ci["lo"] <= ci["mean"] <= ci["hi"]
    # CI should bracket the population mean of 2.0 with high probability.
    assert ci["lo"] < 2.0 < ci["hi"]


def test_bootstrap_ci_diff_separates_means():
    rng = np.random.default_rng(1)
    a = rng.normal(loc=0.10, scale=0.05, size=200)   # smaller losses
    b = rng.normal(loc=0.20, scale=0.05, size=200)   # larger losses
    diff = bootstrap_ci_diff(a, b, seed=23)
    assert diff["diff"] < 0
    # CI excludes 0 -> "a strictly beats b"
    assert diff["hi"] < 0


def test_aggregate_per_bin_matches_keys():
    pairs = [(1, 0.1), (1, 0.2), (2, 0.05), (3, 0.0), (3, 0.0)]
    out = aggregate_per_bin(pairs, n_iters=100, seed=0)
    assert set(out.keys()) == {1, 2, 3}
    assert abs(out[1]["mean"] - 0.15) < 1e-6
    assert out[2]["mean"] == 0.05
    assert out[3]["mean"] == 0.0
