"""GAN training callbacks: validation, mode-collapse, KL-collapse monitors.

MASTER_PLAN section 9.3 specifies validation hooks every 1000 iters:

    * 4-metric MMD on a held-out 256-frame validation slice
    * Mode-collapse detector: per-cond pixel variance over 16 z-samples;
      alert if < 1% of training-data pixel variance.
    * KL-collapse detector: alert if KL < 0.1 for 3 consecutive checks.
    * TensorBoard image grid: real / recon / sampled @ same conds /
      sampled @ random conds.

Each monitor is a small, stateless-ish callable so the trainer can compose
them without coupling the training loop to monitor implementation details.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from brob.eval.mmd import (
    diversity_per_cond,
    image_mmd2,
    per_bin_image_mmd2,
)


# ---------------------------------------------------------------------------
# KL warmup schedule
# ---------------------------------------------------------------------------

def kl_warmup(step: int, kl_weight: float, warmup_steps: int) -> float:
    """β_kl(s) = kl_weight * min(1.0, s / warmup_steps).

    `warmup_steps == 0` collapses to a constant `kl_weight` (no warmup).
    """
    if warmup_steps <= 0:
        return float(kl_weight)
    return float(kl_weight) * float(min(1.0, max(0.0, step) / float(warmup_steps)))


# ---------------------------------------------------------------------------
# KL-collapse detector
# ---------------------------------------------------------------------------

@dataclass
class KLCollapseMonitor:
    """Alert if `KL` falls below `threshold` for `consecutive` checks."""

    threshold: float = 0.1
    consecutive: int = 3
    history: deque[float] = field(default_factory=lambda: deque(maxlen=128))
    _below_streak: int = 0

    def update(self, kl_value: float) -> bool:
        """Return True if alert is raised this call."""
        kl_value = float(kl_value)
        self.history.append(kl_value)
        if kl_value < self.threshold:
            self._below_streak += 1
        else:
            self._below_streak = 0
        return self._below_streak >= self.consecutive

    def reset(self) -> None:
        self._below_streak = 0
        self.history.clear()


# ---------------------------------------------------------------------------
# Mode-collapse detector
# ---------------------------------------------------------------------------

@dataclass
class ModeCollapseMonitor:
    """Alert when per-cond decoder variance falls below `min_ratio` of the
    training-data pixel variance.

    The training-data pixel variance is fitted once via `set_reference()` and
    cached; all subsequent calls compare against that reference.
    """

    n_z_samples: int = 16
    min_ratio: float = 0.01
    reference_variance: float = 0.0
    last_alert_step: int = -1
    last_step: int = -1
    last_ratio: float = 0.0

    def set_reference(self, real_pixel_variance: float) -> None:
        self.reference_variance = float(real_pixel_variance)

    @torch.no_grad()
    def check(
        self,
        decoder: torch.nn.Module,
        cond: torch.Tensor,
        latent_dim: int,
        step: int = 0,
    ) -> tuple[bool, float]:
        """Return (alert?, ratio). alert==True when ratio < min_ratio."""
        if self.reference_variance <= 0:
            return False, float("nan")
        var = diversity_per_cond(decoder, cond, latent_dim=latent_dim,
                                 n_samples=self.n_z_samples)
        ratio = var / self.reference_variance
        self.last_step = int(step)
        self.last_ratio = float(ratio)
        if ratio < self.min_ratio:
            self.last_alert_step = step
            return True, ratio
        return False, ratio


# ---------------------------------------------------------------------------
# Validation MMD hook
# ---------------------------------------------------------------------------

@dataclass
class ValidationMMD:
    """Compute image MMD^2 + a few per-bin MMDs on a held-out validation
    slice. Records a small history so the trainer can decide whether MMD is
    trending downwards (Phase-3 acceptance criterion §9.5)."""

    bandwidth_factors: Sequence[float] = (0.5, 1.0, 2.0, 4.0, 8.0)
    history: list[tuple[int, float]] = field(default_factory=list)
    history_per_bin: list[tuple[int, dict[int, float]]] = field(default_factory=list)

    @torch.no_grad()
    def compute(
        self,
        encoder: torch.nn.Module,
        decoder: torch.nn.Module,
        real_imgs: torch.Tensor,
        cond: torch.Tensor,
        bin_ids: Sequence[int] | None,
        latent_dim: int,
        step: int,
        device: torch.device | str,
    ) -> dict[str, float | dict[int, float]]:
        encoder.eval()
        decoder.eval()
        real_imgs = real_imgs.to(device).float()
        cond = cond.to(device).float()

        # Reconstruction path -- mu means deterministic
        mu, _logvar = encoder(real_imgs)
        recon = decoder(mu, cond)

        # Sampling path -- z ~ N(0, I)
        z = torch.randn(real_imgs.size(0), latent_dim, device=device,
                        dtype=real_imgs.dtype)
        sampled = decoder(z, cond)

        unc_recon = image_mmd2(real_imgs, recon,
                               bandwidth_factors=self.bandwidth_factors)
        unc_sampled = image_mmd2(real_imgs, sampled,
                                 bandwidth_factors=self.bandwidth_factors)

        per_bin: dict[int, float] = {}
        if bin_ids is not None:
            per_bin = per_bin_image_mmd2(
                real_imgs, bin_ids, sampled, bin_ids,
                bandwidth_factors=self.bandwidth_factors,
            )

        self.history.append((int(step), float(unc_sampled)))
        self.history_per_bin.append((int(step), {int(k): float(v) for k, v in per_bin.items()}))

        return {
            "image_mmd2_recon": unc_recon,
            "image_mmd2_sampled": unc_sampled,
            "per_bin_image_mmd2": per_bin,
        }

    def is_trending_down(self, last_n: int = 5, tolerance: float = 1e-4) -> bool:
        """True if the median of the most recent N values is below the median
        of the preceding N. Used by acceptance reporting only -- never gates
        training.  `tolerance` lets a near-flat plateau still count as 'down'."""
        if len(self.history) < 2 * last_n:
            return False
        recent = np.median([v for _, v in self.history[-last_n:]])
        prior = np.median([v for _, v in self.history[-2 * last_n:-last_n]])
        return bool(recent <= prior + tolerance)


# ---------------------------------------------------------------------------
# Pixel variance estimator (for the ModeCollapseMonitor reference)
# ---------------------------------------------------------------------------

@torch.no_grad()
def estimate_real_pixel_variance(
    loader,
    max_batches: int = 50,
    device: torch.device | str = "cpu",
) -> float:
    """Mean of the per-pixel variance across `max_batches` real batches.

    A streaming average keeps memory bounded.
    """
    total = 0.0
    n_batches = 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        if isinstance(batch, (list, tuple)):
            imgs = batch[0]
        else:
            imgs = batch
        imgs = imgs.to(device).float()
        var = float(imgs.var(dim=0).mean().item())
        total += var
        n_batches += 1
    return total / max(n_batches, 1)
