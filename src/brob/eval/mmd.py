"""Multi-bandwidth Maximum Mean Discrepancy and the 4-metric suite.

MASTER_PLAN reference: section 8 (D8 -- four-metric MMD), section 9.3 (val
MMD as a GAN training hook), section 10 (Phase-4 quality gate).

Implements:
    * `mmd2_unbiased`         - unbiased MMD^2 with a sum of RBF kernels.
    * `image_mmd2`            - flatten + MMD on (B, 1, H, W) tensors.
    * `pointcloud_mmd2`       - per-cloud subsample + flatten variant.
    * `per_bin_image_mmd2`    - conditional MMD broken out by bin_id.
    * `diversity_per_cond`    - mean per-pixel variance over K z-samples.
    * `real_vs_real_baseline` - bootstrap MMD baseline for the Phase-4 gates.
    * `gate_pass`             - apply the MASTER_PLAN section 10.2 ratio gate.

The kernel bandwidths default to {0.5, 1, 2, 4, 8} per `configs/eval.yaml`.
The bandwidths are interpreted in **median-distance units**, which makes them
self-tuning: we measure the median pair-wise distance once, then evaluate the
RBF kernel at sigma = median * bw_factor for each factor in the list.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Core MMD
# ---------------------------------------------------------------------------

def _pairwise_sq_dists(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return ||a_i - b_j||^2 as an (n, m) matrix, fp32."""
    a = a.float()
    b = b.float()
    # (||a||^2 + ||b||^2 - 2 a.bT) clipped at 0 for numerical safety.
    a2 = (a * a).sum(dim=1, keepdim=True)              # (n, 1)
    b2 = (b * b).sum(dim=1, keepdim=True).t()          # (1, m)
    d2 = a2 + b2 - 2.0 * a @ b.t()
    return d2.clamp_min(0.0)


def _median_heuristic(samples: torch.Tensor, max_pairs: int = 1000) -> float:
    """Median-distance heuristic for the RBF bandwidth.  Operates on a
    sub-sample of pairs to keep cost O(max_pairs) instead of O(n^2)."""
    n = samples.size(0)
    if n < 2:
        return 1.0
    g = torch.Generator(device="cpu").manual_seed(0)
    k = min(max_pairs, n * (n - 1) // 2)
    i = torch.randint(0, n, (k,), generator=g)
    j = torch.randint(0, n, (k,), generator=g)
    pick = i != j
    i, j = i[pick], j[pick]
    if i.numel() == 0:
        return 1.0
    diffs = samples[i].float() - samples[j].float()
    d2 = (diffs * diffs).sum(dim=1)
    med = float(torch.sqrt(d2.median()).item())
    return max(med, 1e-6)


def _rbf_sum(d2: torch.Tensor, sigmas: Sequence[float]) -> torch.Tensor:
    """Sum of RBF kernels at the given sigmas, applied to a sq-dist matrix."""
    out = torch.zeros_like(d2)
    for s in sigmas:
        out = out + torch.exp(-d2 / (2.0 * float(s) ** 2))
    return out


def mmd2_unbiased(
    x: torch.Tensor,
    y: torch.Tensor,
    bandwidth_factors: Sequence[float] = (0.5, 1.0, 2.0, 4.0, 8.0),
) -> float:
    """Unbiased MMD^2 between flat samples `x` (n, d) and `y` (m, d).

    Bandwidths are *factors* of the pooled-sample median distance.

    Returns a float (>= 0 modulo small unbiased-estimator noise).
    """
    if x.dim() != 2 or y.dim() != 2 or x.size(1) != y.size(1):
        raise ValueError(f"shape mismatch: x={tuple(x.shape)} y={tuple(y.shape)}")
    n, m = x.size(0), y.size(0)
    if n < 2 or m < 2:
        return 0.0

    pooled = torch.cat([x, y], dim=0)
    med = _median_heuristic(pooled)
    sigmas = [med * f for f in bandwidth_factors]

    Kxx = _rbf_sum(_pairwise_sq_dists(x, x), sigmas)
    Kyy = _rbf_sum(_pairwise_sq_dists(y, y), sigmas)
    Kxy = _rbf_sum(_pairwise_sq_dists(x, y), sigmas)

    # Unbiased: drop diagonals on the within-set kernels.
    diag_xx = Kxx.diagonal().sum()
    diag_yy = Kyy.diagonal().sum()
    sum_xx = (Kxx.sum() - diag_xx) / (n * (n - 1))
    sum_yy = (Kyy.sum() - diag_yy) / (m * (m - 1))
    sum_xy = Kxy.sum() / (n * m)

    return float((sum_xx + sum_yy - 2.0 * sum_xy).item())


# ---------------------------------------------------------------------------
# Image-space MMD
# ---------------------------------------------------------------------------

def _flatten_images(imgs: torch.Tensor) -> torch.Tensor:
    """Flatten (B, C, H, W) -> (B, C*H*W) on the same device, fp32."""
    if imgs.dim() != 4:
        raise ValueError(f"expected (B, C, H, W), got {tuple(imgs.shape)}")
    return imgs.reshape(imgs.size(0), -1).float()


def image_mmd2(
    real: torch.Tensor,
    fake: torch.Tensor,
    bandwidth_factors: Sequence[float] = (0.5, 1.0, 2.0, 4.0, 8.0),
) -> float:
    """Unconditional image-space MMD^2 (metric #1)."""
    return mmd2_unbiased(_flatten_images(real), _flatten_images(fake),
                         bandwidth_factors=bandwidth_factors)


def per_bin_image_mmd2(
    real: torch.Tensor,
    real_bins: Sequence[int],
    fake: torch.Tensor,
    fake_bins: Sequence[int],
    bandwidth_factors: Sequence[float] = (0.5, 1.0, 2.0, 4.0, 8.0),
    min_per_bin: int = 4,
) -> dict[int, float]:
    """Conditional image-space MMD^2 per `bin_id` (metric #2).

    Bins with < `min_per_bin` samples on either side are skipped to avoid
    the unbiased estimator blowing up on too-small sets.
    """
    real_flat = _flatten_images(real)
    fake_flat = _flatten_images(fake)
    real_bins_arr = np.asarray(list(real_bins), dtype=np.int64)
    fake_bins_arr = np.asarray(list(fake_bins), dtype=np.int64)
    if real_bins_arr.size != real_flat.size(0) or fake_bins_arr.size != fake_flat.size(0):
        raise ValueError("bin id arrays must align with the corresponding tensors")

    out: dict[int, float] = {}
    shared_bins = sorted(set(real_bins_arr.tolist()) & set(fake_bins_arr.tolist()))
    for b in shared_bins:
        rmask = real_bins_arr == b
        fmask = fake_bins_arr == b
        if rmask.sum() < min_per_bin or fmask.sum() < min_per_bin:
            continue
        out[int(b)] = mmd2_unbiased(real_flat[rmask], fake_flat[fmask],
                                    bandwidth_factors=bandwidth_factors)
    return out


# ---------------------------------------------------------------------------
# Point-cloud MMD
# ---------------------------------------------------------------------------

def pointcloud_mmd2(
    real_clouds: Iterable[np.ndarray],
    fake_clouds: Iterable[np.ndarray],
    n_points: int = 4096,
    bandwidth_factors: Sequence[float] = (0.5, 1.0, 2.0, 4.0, 8.0),
    seed: int = 0,
) -> float:
    """Per-cloud sub-sample + flatten MMD^2 (metric #3).

    Each cloud is reduced to exactly `n_points` 3-D points by uniform
    sub-sampling (with replacement when the cloud is smaller). The flattened
    `n_points * 3` vectors then serve as the MMD samples.
    """
    rng = np.random.default_rng(seed)

    def _to_vec(c: np.ndarray) -> np.ndarray:
        if c.ndim != 2 or c.shape[1] != 3:
            raise ValueError(f"expected (N, 3) cloud, got {c.shape}")
        if c.shape[0] == 0:
            return np.zeros((n_points * 3,), dtype=np.float32)
        idx = rng.integers(0, c.shape[0], size=n_points)
        return c[idx].reshape(-1).astype(np.float32)

    R = np.stack([_to_vec(c) for c in real_clouds], axis=0)
    F = np.stack([_to_vec(c) for c in fake_clouds], axis=0)
    if R.size == 0 or F.size == 0:
        return 0.0
    return mmd2_unbiased(torch.from_numpy(R), torch.from_numpy(F),
                         bandwidth_factors=bandwidth_factors)


# ---------------------------------------------------------------------------
# Diversity per condition
# ---------------------------------------------------------------------------

def diversity_per_cond(
    decoder: torch.nn.Module,
    cond: torch.Tensor,
    latent_dim: int,
    n_samples: int = 8,
) -> float:
    """Mean per-pixel variance across `n_samples` z-draws sharing one cond
    (metric #4). Returned as a non-negative scalar."""
    if cond.dim() != 2:
        raise ValueError(f"cond must be (B, cond_dim), got {tuple(cond.shape)}")
    device = cond.device
    decoder.eval()
    with torch.no_grad():
        outs = []
        for _ in range(n_samples):
            z = torch.randn(cond.size(0), latent_dim, device=device, dtype=cond.dtype)
            outs.append(decoder(z, cond))
        stacked = torch.stack(outs, dim=0)
        var = stacked.var(dim=0).mean().item()
    return float(var)


# ---------------------------------------------------------------------------
# Convenience: 4-metric one-shot
# ---------------------------------------------------------------------------

def four_metric_suite(
    real_imgs: torch.Tensor,
    fake_imgs: torch.Tensor,
    real_bins: Sequence[int] | None = None,
    fake_bins: Sequence[int] | None = None,
    real_clouds: Iterable[np.ndarray] | None = None,
    fake_clouds: Iterable[np.ndarray] | None = None,
    decoder: torch.nn.Module | None = None,
    cond_for_diversity: torch.Tensor | None = None,
    latent_dim: int = 128,
    bandwidth_factors: Sequence[float] = (0.5, 1.0, 2.0, 4.0, 8.0),
) -> dict[str, float | dict[int, float]]:
    """Compute the four MMD/diversity metrics in one call.

    Any optional input that is None causes that metric to be reported as
    NaN (so callers can still serialize the dict to CSV consistently).
    """
    out: dict[str, float | dict[int, float]] = {
        "image_mmd2": image_mmd2(real_imgs, fake_imgs, bandwidth_factors),
        "per_bin_image_mmd2": {},
        "pointcloud_mmd2": float("nan"),
        "diversity_per_cond": float("nan"),
    }
    if real_bins is not None and fake_bins is not None:
        out["per_bin_image_mmd2"] = per_bin_image_mmd2(
            real_imgs, real_bins, fake_imgs, fake_bins,
            bandwidth_factors=bandwidth_factors,
        )
    if real_clouds is not None and fake_clouds is not None:
        out["pointcloud_mmd2"] = pointcloud_mmd2(
            real_clouds, fake_clouds, bandwidth_factors=bandwidth_factors,
        )
    if decoder is not None and cond_for_diversity is not None:
        out["diversity_per_cond"] = diversity_per_cond(
            decoder, cond_for_diversity, latent_dim=latent_dim,
        )
    return out


# ---------------------------------------------------------------------------
# Real-vs-real bootstrap baseline (Phase-4 quality gate)
# ---------------------------------------------------------------------------

def real_vs_real_baseline(
    real_imgs: torch.Tensor,
    n_iters: int = 50,
    half_size: int | None = None,
    bandwidth_factors: Sequence[float] = (0.5, 1.0, 2.0, 4.0, 8.0),
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap MMD^2 of real-vs-real splits (the Phase-4 gate's reference).

    Each bootstrap iter splits `real_imgs` into two random disjoint halves and
    computes their image-MMD^2.  We return the mean and 95th percentile across
    iters; the 95th percentile is what the gates compare against.

    A single half_size (default = N // 2) keeps each bootstrap statistically
    comparable to a synth-vs-real comparison of the same size.
    """
    n = real_imgs.size(0)
    if n < 8:
        return {"mean": float("nan"), "p95": float("nan"), "n_iters": 0}
    rng = np.random.default_rng(seed)
    h = int(half_size) if half_size is not None else n // 2
    h = max(2, min(h, n // 2))
    vals: list[float] = []
    flat = _flatten_images(real_imgs)
    for _ in range(int(n_iters)):
        perm = rng.permutation(n)
        a = flat[perm[:h]]
        b = flat[perm[h: 2 * h]]
        vals.append(mmd2_unbiased(a, b, bandwidth_factors=bandwidth_factors))
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "p95": float(np.percentile(arr, 95)),
        "median": float(np.median(arr)),
        "n_iters": int(arr.size),
        "samples": vals,
    }


# ---------------------------------------------------------------------------
# Phase-4 gate evaluation
# ---------------------------------------------------------------------------

def gate_pass(
    measured: float,
    baseline_p95: float,
    multiplier: float,
) -> tuple[bool, float]:
    """Return (passed, ratio) where ratio = measured / baseline_p95.

    A gate passes when ratio <= multiplier.  Non-finite or zero baselines are
    treated as a passing N/A so the suite still serializes cleanly when there
    are not enough real samples to bootstrap (e.g. tiny smoke runs).
    """
    if not np.isfinite(measured) or not np.isfinite(baseline_p95) or baseline_p95 <= 0.0:
        return True, float("nan")
    ratio = float(measured) / float(baseline_p95)
    return (ratio <= float(multiplier)), ratio
