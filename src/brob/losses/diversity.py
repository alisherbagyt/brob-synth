"""Diversity loss for CVAE-WGAN-GP (MASTER_PLAN section 9.2).

Penalises mode collapse by encouraging the decoder to produce varied outputs
when the same conditioning vector is paired with different z samples.

Concretely: for each item in the batch, draw K additional z samples, decode
them with the same cond, and compute the mean per-pixel variance across those
K outputs.  The loss is *negative* of that variance (we minimise the negative,
i.e. maximise diversity).  β_div = 0.05 by default — low enough to not
dominate the reconstruction term.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def diversity_loss(
    decoder: nn.Module,
    cond: torch.Tensor,
    latent_dim: int,
    n_samples: int = 4,
) -> torch.Tensor:
    """Return mean negative pixel-variance across n_samples z draws per cond.

    Args:
        decoder:    The decoder module (must accept (z, cond)).
        cond:       Conditioning vectors, shape (B, cond_dim).
        latent_dim: Dimensionality of the latent space.
        n_samples:  Number of z draws per conditioning vector.

    Returns:
        Scalar tensor: -mean_pixel_variance (lower = more diverse outputs).
    """
    B = cond.size(0)
    device = cond.device

    imgs = []
    for _ in range(n_samples):
        z = torch.randn(B, latent_dim, device=device, dtype=cond.dtype)
        imgs.append(decoder(z, cond))  # (B, 1, H, W)

    # Stack → (n_samples, B, 1, H, W), then compute variance over the sample axis
    stacked = torch.stack(imgs, dim=0)          # (K, B, 1, H, W)
    pixel_var = stacked.var(dim=0).mean()       # scalar: mean pixel variance

    return -pixel_var
