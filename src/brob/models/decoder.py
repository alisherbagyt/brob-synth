"""CVAE decoder for 64x1024 range images, conditioned on 2-D (vx_z, omega_z).

Phase-2 / Phase-3 contract (MASTER_PLAN sections 4.1, 9.1):

Input  : z (B, latent) + cond (B, 2)  -- cond_dim defaults to 2 per D3.
fc     : Linear(latent + 2, 32768) -> reshape (B, 128, 4, 64)
Stage 1: 128 channels, ( 8, 128)
Stage 2:  64 channels, (16, 256)
Stage 3:  32 channels, (32, 512)
Stage 4:   1 channel,  (64, 1024)  -- sigmoid -> [0, 1]
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Decoder(nn.Module):
    def __init__(self, out_ch: int = 1, base: int = 32, latent: int = 128, cond_dim: int = 2):
        super().__init__()
        self.base = base
        self.latent = latent
        self.cond_dim = cond_dim
        in_features = latent + cond_dim

        flattened_size = base * 4 * 4 * 64  # 32768
        self.flattened_size = flattened_size
        self.fc = nn.Linear(in_features, flattened_size)

        self.net = nn.Sequential(
            # Input: (B, 128, 4, 64)
            nn.ConvTranspose2d(base * 4, base * 4, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 128, 8, 128)

            nn.ConvTranspose2d(base * 4, base * 2, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 64, 16, 256)

            nn.ConvTranspose2d(base * 2, base, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 32, 32, 512)

            nn.ConvTranspose2d(base, out_ch, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
            # Output: (B, 1, 64, 1024) in [0, 1]
        )

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, cond], dim=1)
        h = self.fc(x)
        h = h.view(-1, self.base * 4, 4, 64)
        return self.net(h)
