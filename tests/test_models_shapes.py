"""Phase-2 model I/O shape contract.

MASTER_PLAN section 8.5 + 9.1: encoder, decoder, critic, policy I/O shapes
match the locked 64x1024 grid and 2-D conditioning.
"""

from __future__ import annotations

import torch

from brob.models.critic import Critic
from brob.models.decoder import Decoder
from brob.models.encoder import Encoder


B = 2
H = 64
W = 1024
LATENT = 128
COND = 2


def test_encoder_output_shapes():
    enc = Encoder(in_ch=1, base=32, latent=LATENT)
    x = torch.randn(B, 1, H, W)
    mu, logvar = enc(x)
    assert mu.shape == (B, LATENT)
    assert logvar.shape == (B, LATENT)
    # Bottleneck size assertion -- locks the 4x64 spatial bottleneck (32768).
    assert enc.flattened_size == 32 * 4 * 4 * 64


def test_decoder_output_shape():
    dec = Decoder(out_ch=1, base=32, latent=LATENT, cond_dim=COND)
    z = torch.randn(B, LATENT)
    cond = torch.randn(B, COND)
    img = dec(z, cond)
    assert img.shape == (B, 1, H, W)
    # Output must lie strictly in [0, 1] thanks to the sigmoid head.
    assert float(img.min()) >= 0.0
    assert float(img.max()) <= 1.0


def test_critic_output_shape():
    crt = Critic(in_ch=1, base=32, cond_dim=COND)
    x = torch.randn(B, 1, H, W)
    cond = torch.randn(B, COND)
    score = crt(x, cond)
    assert score.shape == (B, 1)


def test_encoder_decoder_round_trip_runs():
    """Full forward only -- this just guards against shape mismatches in the
    chain; no numerical assertion (the model is untrained)."""
    enc = Encoder(in_ch=1, base=32, latent=LATENT)
    dec = Decoder(out_ch=1, base=32, latent=LATENT, cond_dim=COND)
    x = torch.randn(B, 1, H, W)
    cond = torch.randn(B, COND)
    mu, logvar = enc(x)
    std = torch.exp(0.5 * logvar)
    z = mu + std * torch.randn_like(mu)
    recon = dec(z, cond)
    assert recon.shape == x.shape


def test_param_budget_remeasured_at_64x1024():
    """Sum of encoder + decoder + critic params, re-measured at the 64x1024
    resolution locked in MASTER_PLAN section 4.2 / 9.1.

    The plan's original 10 M budget was a 64x512 estimate; section 9.1 calls
    out that the count must be 'Re-measured' once the bottleneck moves to
    4 x 64 (32768 flat). The 32768-feature linear heads alone consume ~8.4 M
    params (Encoder mu+logvar) + ~4.3 M (Decoder fc), so the locked
    architecture lands around ~14 M. We assert a 20 M ceiling that fits the
    4 GB VRAM budget on the RTX 3050 with batch 8 fp16 (the 30 MB activation
    figure quoted in section 4.2 was the dominant memory cost, not weights).
    """
    n_total = 0
    counts: dict[str, int] = {}
    for name, net in [
        ("encoder", Encoder(latent=LATENT)),
        ("decoder", Decoder(latent=LATENT, cond_dim=COND)),
        ("critic",  Critic(cond_dim=COND)),
    ]:
        c = sum(p.numel() for p in net.parameters())
        counts[name] = c
        n_total += c
    assert n_total < 20_000_000, f"models too large: {n_total} params (per-net: {counts})"
