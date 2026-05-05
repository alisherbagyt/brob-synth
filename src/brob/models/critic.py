"""WGAN-GP critic for 64x1024 range images, projection-conditioned on (vx_z, omega_z).

Phase-2 / Phase-3 contract (MASTER_PLAN sections 4.1, 9.1):

Input  : (B, 1, 64, 1024) + cond (B, 2)  -- cond_dim defaults to 2 per D3.
Stage 1: 32  channels, (32, 512)
Stage 2: 64  channels, (16, 256)
Stage 3: 128 channels, ( 8, 128)
Stage 4: 128 channels, ( 4,  64)  -- 32768-d feature
Score  : linear(features) + projection(cond) . features
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Critic(nn.Module):
    def __init__(self, in_ch: int = 1, base: int = 32, cond_dim: int = 2):
        super().__init__()
        self.base = base
        self.cond_dim = cond_dim

        # Input: (B, 1, 64, 1024)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 32, 32, 512)

            nn.Conv2d(base, base * 2, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 64, 16, 256)

            nn.Conv2d(base * 2, base * 4, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 128, 8, 128)

            nn.Conv2d(base * 4, base * 4, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 128, 4, 64)

            nn.Flatten(),
        )

        feature_dim = base * 4 * 4 * 64  # 32768
        self.feature_dim = feature_dim
        self.cond_proj = nn.Linear(cond_dim, feature_dim)
        self.linear = nn.Linear(feature_dim, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        features = self.net(x)
        score = self.linear(features) + (self.cond_proj(cond) * features).sum(dim=1, keepdim=True)
        return score
