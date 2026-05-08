"""Steering policies for Phase-5 (MASTER_PLAN section 11).

Two architectures behind a common interface:

    `SteeringPolicySmallCNN`  -- the headline policy. ~2 M params, ~8 strides
        of (2,2) downsample on a (1, 64, 1024) input -> (B, C, 1, 4) ->
        global average pool -> 2-head FC -> (vx, omega).

    `SteeringPolicyResNet18`  -- the ablation. A torchvision-style ResNet-18
        adapted for single-channel input and a 2-D regression head; ~11 M
        params. Used to confirm the headline result is not architecture-
        specific (MASTER_PLAN section 11.1, fallback ladder step 2).

Output convention (MASTER_PLAN section 4.1):
    Forward returns (B, 2) physical (vx, omega) in m/s and rad/s.
    The trainer applies smooth-L1 loss directly on these physical units.

Input convention:
    (B, 1, 64, 1024) float32 range image, normalized to [0, 1] by the
    `RangeImageDataset` (i.e. raw_meters / max_range from configs/data.yaml).

Determinism:
    Both classes call `torch.manual_seed(seed)` only when the trainer
    explicitly requests it via `build_policy(... seed=...)`; the bare
    constructor leaves the global RNG untouched.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn


def _conv_bn_relu(in_ch: int, out_ch: int, stride: int = 2) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class SteeringPolicySmallCNN(nn.Module):
    """Headline policy network for Phase-5.

    Stage 0: stem  conv 7x7 stride 2 -> (B, 32, 32, 512)
    Stage 1: conv  stride 2          -> (B, 64, 16, 256)
    Stage 2: conv  stride 2          -> (B, 128, 8, 128)
    Stage 3: conv  stride 2          -> (B, 128, 4, 64)
    Stage 4: conv  stride 2          -> (B, 128, 2, 32)
    Stage 5: conv  stride 2          -> (B, 128, 1, 16)
    GAP                              -> (B, 128)
    head_vx, head_omega              -> (B,), (B,)
    """

    def __init__(self, in_ch: int = 1, base: int = 32, dropout: float = 0.1):
        super().__init__()
        self.in_ch = in_ch
        self.base = base
        self.dropout_p = float(dropout)

        # Stem: 7x7 stride 2 stem keeps the receptive field large enough that
        # the very wide 1024-azimuth grid sees neighbouring rays in the very
        # first layer.
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
        )
        # Body: five stride-2 convs.
        self.body = nn.Sequential(
            _conv_bn_relu(base, base * 2),         # 32 ->  64
            _conv_bn_relu(base * 2, base * 4),     # 64 -> 128
            _conv_bn_relu(base * 4, base * 4),     # 128
            _conv_bn_relu(base * 4, base * 4),     # 128
            _conv_bn_relu(base * 4, base * 4),     # 128
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        feat_dim = base * 4
        self.feat_dim = feat_dim
        self.dropout = nn.Dropout(p=self.dropout_p) if self.dropout_p > 0 else nn.Identity()
        # Two scalar heads (separate from the start; the linear head budget is
        # negligible and a per-head bias is easier to interpret in ablations).
        self.head_vx = nn.Linear(feat_dim, 1)
        self.head_omega = nn.Linear(feat_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.body(h)
        h = self.gap(h).flatten(1)
        h = self.dropout(h)
        vx = self.head_vx(h)
        om = self.head_omega(h)
        return torch.cat([vx, om], dim=1)


# ---------------------------------------------------------------------------
# ResNet-18 variant (ablation)
# ---------------------------------------------------------------------------

class _BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class SteeringPolicyResNet18(nn.Module):
    """ResNet-18 adapted to (1, 64, 1024) range images and (vx, omega) output."""

    def __init__(self, in_ch: int = 1, dropout: float = 0.1):
        super().__init__()
        self.dropout_p = float(dropout)
        self.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64,  64,  blocks=2, stride=1)
        self.layer2 = self._make_layer(64,  128, blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, blocks=2, stride=2)
        self.layer4 = self._make_layer(256, 512, blocks=2, stride=2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=self.dropout_p) if self.dropout_p > 0 else nn.Identity()
        self.head_vx = nn.Linear(512, 1)
        self.head_omega = nn.Linear(512, 1)
        self.feat_dim = 512

    def _make_layer(self, in_ch: int, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [_BasicBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, blocks):
            layers.append(_BasicBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.relu(self.bn1(self.conv1(x)))
        h = self.maxpool(h)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = self.gap(h).flatten(1)
        h = self.dropout(h)
        vx = self.head_vx(h)
        om = self.head_omega(h)
        return torch.cat([vx, om], dim=1)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

PolicyArch = Literal["small_cnn", "resnet18"]


def build_policy(arch: PolicyArch = "small_cnn",
                 in_ch: int = 1,
                 dropout: float = 0.1,
                 seed: int | None = None) -> nn.Module:
    """Construct a policy network by name.

    Parameters
    ----------
    arch     : "small_cnn" (default, headline) or "resnet18" (ablation)
    in_ch    : input channels (1 for range image)
    dropout  : dropout probability before the (vx, omega) heads
    seed     : if given, calls torch.manual_seed(seed) BEFORE constructing the
               network so weight init is reproducible per (config, seed).
    """
    if seed is not None:
        torch.manual_seed(int(seed))
    if arch == "small_cnn":
        return SteeringPolicySmallCNN(in_ch=in_ch, dropout=dropout)
    if arch == "resnet18":
        return SteeringPolicyResNet18(in_ch=in_ch, dropout=dropout)
    raise ValueError(f"unknown policy arch {arch!r}; expected 'small_cnn' or 'resnet18'")


def policy_param_count(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
