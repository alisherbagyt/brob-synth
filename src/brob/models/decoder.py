import torch
import torch.nn as nn


class Decoder(nn.Module):
    def __init__(self, out_ch: int = 1, base: int = 32, latent: int = 128, cond_dim: int = 3):
        super().__init__()
        self.base = base
        # z + condition vector
        in_features = latent + cond_dim

        flattened_size = base * 4 * 4 * 32
        self.fc = nn.Linear(in_features, flattened_size)

        self.net = nn.Sequential(
            # Input: (B, 128, 4, 32)
            nn.ConvTranspose2d(base * 4, base * 4, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 128, 8, 64)

            nn.ConvTranspose2d(base * 4, base * 2, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 64, 16, 128)

            nn.ConvTranspose2d(base * 2, base, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # (B, 32, 32, 256)

            nn.ConvTranspose2d(base, out_ch, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
            # Output: (B, 1, 64, 512) in range [0, 1]
        )

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # Concatenate latent space and kinematics
        x = torch.cat([z, cond], dim=1)
        h = self.fc(x)
        # Reshape to spatial tensor
        h = h.view(-1, self.base * 4, 4, 32)
        return self.net(h)