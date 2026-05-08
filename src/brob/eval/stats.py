"""Statistical helpers for Phase-5 / Phase-7 evaluation.

MASTER_PLAN reference: section 3.3 (statistical rigor: bootstrap CIs on every
reported number) and section 11.3 (Tier-1 + Tier-2 offline eval reports
bootstrap CIs). Tiny by design -- one place to look for the CI semantics.

All functions are deterministic at a given `seed` so re-running an eval
gives identical CIs.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def bootstrap_ci_mean(
    values: Sequence[float] | np.ndarray,
    *,
    n_iters: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Percentile bootstrap CI for the *mean* of a 1-D sample.

    Returns
    -------
    {
        "mean": float,
        "lo":   float,    # lower bound (e.g. 2.5th percentile)
        "hi":   float,    # upper bound (e.g. 97.5th percentile)
        "n":    int,      # input size
        "n_iters": int,
        "confidence": float,
    }

    The default `confidence=0.95` => 2.5 / 97.5 percentiles; we use the
    percentile method (not BCa) for simplicity -- with N>=30 the percentile
    bootstrap is good enough for the diploma's per-bin loss aggregates.
    """
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "n": 0, "n_iters": int(n_iters), "confidence": float(confidence)}
    if n == 1:
        v = float(arr[0])
        return {"mean": v, "lo": v, "hi": v, "n": 1,
                "n_iters": int(n_iters), "confidence": float(confidence)}

    rng = np.random.default_rng(int(seed))
    means = np.empty(int(n_iters), dtype=np.float64)
    for i in range(int(n_iters)):
        sample = arr[rng.integers(0, n, size=n)]
        means[i] = float(sample.mean())
    alpha = (1.0 - float(confidence)) * 0.5
    lo = float(np.percentile(means, 100.0 * alpha))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha)))
    return {
        "mean": float(arr.mean()),
        "lo": lo,
        "hi": hi,
        "n": n,
        "n_iters": int(n_iters),
        "confidence": float(confidence),
    }


def bootstrap_ci_diff(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    n_iters: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Percentile bootstrap CI for `mean(a) - mean(b)` (independent samples).

    Used to test whether `policy_real+synth` strictly beats `policy_real` on
    the B_rare aggregate (MASTER_PLAN section 1.3): we draw with replacement
    from each side, take the difference of bootstrap means, and report the
    CI of the difference. CI overlapping zero -> no detectable improvement.
    """
    a_arr = np.asarray(list(a), dtype=np.float64)
    b_arr = np.asarray(list(b), dtype=np.float64)
    a_arr = a_arr[np.isfinite(a_arr)]
    b_arr = b_arr[np.isfinite(b_arr)]
    if a_arr.size == 0 or b_arr.size == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "n_a": int(a_arr.size), "n_b": int(b_arr.size),
                "n_iters": int(n_iters), "confidence": float(confidence)}

    rng = np.random.default_rng(int(seed))
    diffs = np.empty(int(n_iters), dtype=np.float64)
    for i in range(int(n_iters)):
        sa = a_arr[rng.integers(0, a_arr.size, size=a_arr.size)]
        sb = b_arr[rng.integers(0, b_arr.size, size=b_arr.size)]
        diffs[i] = float(sa.mean() - sb.mean())
    alpha = (1.0 - float(confidence)) * 0.5
    lo = float(np.percentile(diffs, 100.0 * alpha))
    hi = float(np.percentile(diffs, 100.0 * (1.0 - alpha)))
    return {
        "diff": float(a_arr.mean() - b_arr.mean()),
        "lo": lo,
        "hi": hi,
        "n_a": int(a_arr.size),
        "n_b": int(b_arr.size),
        "n_iters": int(n_iters),
        "confidence": float(confidence),
    }


def aggregate_per_bin(
    df_bin_loss: "list[tuple[int, float]] | np.ndarray",
    *,
    n_iters: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[int, dict[str, float]]:
    """Apply `bootstrap_ci_mean` to each unique bin_id."""
    by_bin: dict[int, list[float]] = {}
    for bid, loss in df_bin_loss:
        by_bin.setdefault(int(bid), []).append(float(loss))
    out: dict[int, dict[str, float]] = {}
    for bid, vals in by_bin.items():
        out[int(bid)] = bootstrap_ci_mean(vals, n_iters=n_iters,
                                          confidence=confidence,
                                          seed=int(seed) + int(bid))
    return out
