"""Phase-5 policy network shape, gradient flow, and arch-variant tests
(MASTER_PLAN section 11.1)."""

from __future__ import annotations

import torch

from brob.models.policy import (
    SteeringPolicyResNet18,
    SteeringPolicySmallCNN,
    build_policy,
    policy_param_count,
)


B = 2
H = 64
W = 1024


def test_small_cnn_output_shape():
    p = SteeringPolicySmallCNN(in_ch=1)
    x = torch.randn(B, 1, H, W)
    y = p(x)
    assert y.shape == (B, 2)


def test_resnet18_output_shape():
    p = SteeringPolicyResNet18(in_ch=1)
    x = torch.randn(B, 1, H, W)
    y = p(x)
    assert y.shape == (B, 2)


def test_build_policy_factory():
    sm = build_policy(arch="small_cnn", in_ch=1, dropout=0.1, seed=0)
    rn = build_policy(arch="resnet18", in_ch=1, dropout=0.1, seed=0)
    assert isinstance(sm, SteeringPolicySmallCNN)
    assert isinstance(rn, SteeringPolicyResNet18)


def test_build_policy_seed_repeatability():
    a = build_policy(arch="small_cnn", seed=42)
    b = build_policy(arch="small_cnn", seed=42)
    # Same seed -> identical initial weights.
    for pa, pb in zip(a.state_dict().values(), b.state_dict().values()):
        if pa.dtype.is_floating_point:
            assert torch.allclose(pa, pb)


def test_small_cnn_param_budget():
    """Headline policy is small (no more than 5 M params) so it can be trained
    to convergence in 30 epochs on the 5.6k gan_train set within the diploma's
    compute budget."""
    p = SteeringPolicySmallCNN(in_ch=1)
    n = policy_param_count(p)
    assert n < 5_000_000, f"small_cnn too large: {n} params"


def test_resnet18_param_budget_under_15M():
    """ResNet-18 ablation: ~11 M params on the canonical config; we leave a
    little headroom for the FC heads and the modified stem."""
    p = SteeringPolicyResNet18(in_ch=1)
    n = policy_param_count(p)
    assert n < 15_000_000, f"resnet18 too large: {n} params"


def test_gradients_flow_smoke():
    p = build_policy(arch="small_cnn", in_ch=1, seed=0)
    x = torch.randn(B, 1, H, W, requires_grad=False)
    y_true = torch.randn(B, 2)
    pred = p(x)
    loss = torch.nn.functional.smooth_l1_loss(pred, y_true)
    loss.backward()
    # At least one parameter accumulated a gradient.
    assert any(p_.grad is not None and p_.grad.abs().sum().item() > 0.0
               for p_ in p.parameters())


def test_eval_mode_dropout_disabled():
    p = build_policy(arch="small_cnn", in_ch=1, seed=0, dropout=0.5)
    p.eval()
    x = torch.randn(B, 1, H, W)
    a = p(x)
    b = p(x)
    assert torch.allclose(a, b)
