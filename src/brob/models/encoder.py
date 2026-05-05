"""CVAE encoder for 64x1024 range images.

Phase-2 / Phase-3 contract (MASTER_PLAN sections 4.1, 9.1):

Input  : (B, 1, 64, 1024)
Stage 1: 32  channels, (32, 512)
Stage 2: 64  channels, (16, 256)
Stage 3: 128 channels, ( 8, 128)
Stage 4: 128 channels, ( 4,  64)
Flatten: 128 * 4 * 64 = 32768

The 4 -> 64 spatial bottleneck is twice as wide as v1's 4 -> 32 because the
new image is 1024 wide instead of 512. Param count grows by a constant
factor (~2x in the linear heads), which still fits comfortably under the
10 M parameter budget set in the master plan.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, in_ch: int = 1, base: int = 32, latent: int = 128):
        super().__init__()
        self.base = base
        self.latent = latent
        # Input: (B, 1, 64, 1024)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 32, 32, 512)

            nn.Conv2d(base, base * 2, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 64, 16, 256)

            nn.Conv2d(base * 2, base * 4, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 128, 8, 128)

            nn.Conv2d(base * 4, base * 4, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 128, 4, 64)
        )
        self.flat = nn.Flatten()

        flattened_size = base * 4 * 4 * 64  # 32768
        self.flattened_size = flattened_size

        self.mu = nn.Linear(flattened_size, latent)
        self.logvar = nn.Linear(flattened_size, latent)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        h = self.flat(h)
        return self.mu(h), self.logvar(h)
