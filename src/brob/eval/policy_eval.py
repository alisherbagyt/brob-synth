"""Offline policy evaluation utilities for Tier-1 + Tier-2 (MASTER_PLAN §11.3).

The trainer / eval split is intentional: the training loop in
`brob.train.train_policy` knows nothing about Tier-1 or Tier-2; this module
takes a trained policy and evaluates it on a held-out manifest split,
returning per-frame and per-bin loss arrays that the offline eval driver
(`scripts/09_eval_offline.py`) consumes.

Public API
----------

`predict_policy(policy, dataset, ...)`        -> ndarray (vx_pred, omega_pred)
`per_frame_loss(...)                          -> ndarray smooth-L1 per frame
`per_bin_aggregate(...)                       -> dict[bin_id -> mean loss]
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


@torch.no_grad()
def predict_policy(
    policy: torch.nn.Module,
    dataset: Dataset,
    *,
    batch_size: int = 64,
    device: torch.device | str = "cpu",
    num_workers: int = 0,
    amp: bool = False,
) -> np.ndarray:
    """Run `policy` over `dataset` and return predictions in physical units.

    The policy returns (vx, omega) in physical units already (MASTER_PLAN
    §11.1) so we just stack the batch outputs. Returns `(N, 2)` float32.
    """
    policy.eval()
    dev = torch.device(device)
    policy.to(dev)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=int(num_workers), pin_memory=(dev.type == "cuda"))
    out_chunks: list[np.ndarray] = []
    for batch in loader:
        imgs, _cond = batch
        imgs = imgs.to(dev, non_blocking=True)
        if amp and dev.type == "cuda":
            with torch.amp.autocast("cuda"):
                preds = policy(imgs)
        else:
            preds = policy(imgs)
        out_chunks.append(preds.detach().to(torch.float32).cpu().numpy())
    if not out_chunks:
        return np.empty((0, 2), dtype=np.float32)
    return np.concatenate(out_chunks, axis=0).astype(np.float32, copy=False)


def smooth_l1_per_sample(
    pred: np.ndarray,
    target: np.ndarray,
    *,
    beta: float = 1.0,
    reduction: str = "mean_per_sample",
) -> np.ndarray:
    """Smooth-L1 loss reduced over the (vx, omega) dimension only.

    `pred` and `target` are both `(N, 2)` arrays of physical units. We compute
    smooth-L1 elementwise, average over the 2 components, and return one
    scalar per sample (`reduction="mean_per_sample"`) so per-frame and
    per-bin aggregates are well-defined.

    `reduction="none"` returns the raw `(N, 2)` matrix.
    """
    pred_t = torch.from_numpy(np.asarray(pred, dtype=np.float32))
    targ_t = torch.from_numpy(np.asarray(target, dtype=np.float32))
    elem = F.smooth_l1_loss(pred_t, targ_t, beta=float(beta), reduction="none")
    arr = elem.detach().cpu().numpy().astype(np.float32, copy=False)
    if reduction == "none":
        return arr
    if reduction == "mean_per_sample":
        return arr.mean(axis=1).astype(np.float32, copy=False)
    raise ValueError(f"unknown reduction {reduction!r}")


def per_frame_loss(
    policy: torch.nn.Module,
    dataset: Dataset,
    targets: np.ndarray,
    *,
    bin_ids: Iterable[int] | None = None,
    batch_size: int = 64,
    device: torch.device | str = "cpu",
    num_workers: int = 0,
    amp: bool = False,
    beta: float = 1.0,
) -> dict[str, np.ndarray]:
    """Predict + per-frame smooth-L1.

    Parameters
    ----------
    targets   : (N, 2) ground-truth (vx, omega) in physical units.
    bin_ids   : optional iterable of length N; if given it's returned alongside
                so the caller can group losses by bin.

    Returns
    -------
    {
        "preds"   : (N, 2) predicted (vx, omega)
        "losses"  : (N,)   smooth-L1 per sample (mean over the 2 components)
        "vx_loss" : (N,)   smooth-L1 on vx component only
        "om_loss" : (N,)   smooth-L1 on omega component only
        "bin_ids" : (N,)   if provided, otherwise None
    }
    """
    preds = predict_policy(policy, dataset,
                            batch_size=batch_size,
                            device=device,
                            num_workers=num_workers,
                            amp=amp)
    targ = np.asarray(targets, dtype=np.float32)
    if preds.shape != targ.shape:
        raise ValueError(f"preds shape {preds.shape} != targets shape {targ.shape}")
    raw = smooth_l1_per_sample(preds, targ, beta=beta, reduction="none")
    losses = raw.mean(axis=1).astype(np.float32, copy=False)
    bins_arr = (np.asarray(list(bin_ids), dtype=np.int64)
                if bin_ids is not None else None)
    return {
        "preds": preds,
        "losses": losses,
        "vx_loss": raw[:, 0].astype(np.float32, copy=False),
        "om_loss": raw[:, 1].astype(np.float32, copy=False),
        "bin_ids": bins_arr,
    }


def per_bin_aggregate(
    losses: np.ndarray,
    bin_ids: np.ndarray,
) -> dict[int, dict[str, float]]:
    """Plain mean / count per bin (no CI). The CI version is on
    `brob.eval.stats.aggregate_per_bin`.
    """
    losses = np.asarray(losses, dtype=np.float64).ravel()
    bins = np.asarray(bin_ids, dtype=np.int64).ravel()
    if losses.size != bins.size:
        raise ValueError(f"losses ({losses.size}) and bin_ids ({bins.size}) length mismatch")
    out: dict[int, dict[str, float]] = {}
    for bid in np.unique(bins):
        sub = losses[bins == int(bid)]
        out[int(bid)] = {"mean": float(sub.mean()),
                         "n": int(sub.size),
                         "std": float(sub.std()) if sub.size > 1 else 0.0}
    return out


def predictions_dataframe(
    *,
    config: str,
    seed: int,
    bin_ids: np.ndarray,
    losses: np.ndarray,
    vx_loss: np.ndarray,
    om_loss: np.ndarray,
    preds: np.ndarray,
    targets: np.ndarray,
    extra: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Compose the long-format dataframe `09_eval_offline.py` writes."""
    n = int(losses.size)
    df = pd.DataFrame({
        "config": [config] * n,
        "seed":   [int(seed)] * n,
        "bin_id": np.asarray(bin_ids, dtype=np.int64),
        "loss":   np.asarray(losses, dtype=np.float32),
        "vx_loss": np.asarray(vx_loss, dtype=np.float32),
        "om_loss": np.asarray(om_loss, dtype=np.float32),
        "vx_pred": np.asarray(preds[:, 0], dtype=np.float32),
        "om_pred": np.asarray(preds[:, 1], dtype=np.float32),
        "vx_true": np.asarray(targets[:, 0], dtype=np.float32),
        "om_true": np.asarray(targets[:, 1], dtype=np.float32),
    })
    if extra:
        for k, v in extra.items():
            df[k] = np.asarray(v).astype(np.float32 if np.asarray(v).dtype.kind == "f"
                                          else "object")
    return df
