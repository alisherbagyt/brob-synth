import torch
import torch.nn as nn


class Critic(nn.Module):
    def __init__(self, in_ch: int = 1, base: int = 32, cond_dim: int = 3):
        super().__init__()
        # Input: (B, 1, 64, 512)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base, base * 2, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base * 2, base * 4, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base * 4, base * 4, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Flatten()
        )

        feature_dim = base * 4 * 4 * 32

        # Projection conditioning elements
        self.cond_proj = nn.Linear(cond_dim, feature_dim)
        self.linear = nn.Linear(feature_dim, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        features = self.net(x)
        # linear(features) + dot_product(cond_proj(cond), features)
        score = self.linear(features) + (self.cond_proj(cond) * features).sum(dim=1, keepdim=True)
        return score