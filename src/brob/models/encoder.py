import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, in_ch: int = 1, base: int = 32, latent: int = 128):
        super().__init__()
        # Input: (B, 1, 64, 512)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 32, 32, 256)

            nn.Conv2d(base, base * 2, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 64, 16, 128)

            nn.Conv2d(base * 2, base * 4, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 128, 8, 64)

            nn.Conv2d(base * 4, base * 4, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 128, 4, 32)
        )
        self.flat = nn.Flatten()

        # 128 channels * 4 height * 32 width = 16384
        flattened_size = base * 4 * 4 * 32

        self.mu = nn.Linear(flattened_size, latent)
        self.logvar = nn.Linear(flattened_size, latent)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        h = self.flat(h)
        return self.mu(h), self.logvar(h)