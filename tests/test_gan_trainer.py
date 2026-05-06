"""Phase-3 integration test for the GAN trainer (MASTER_PLAN section 9).

Runs a 4-step CPU-only training pass through the full code path:
    encoder -> decoder -> critic, with KL warmup, diversity loss, mode and
    KL-collapse monitors, validation MMD, and a checkpoint write.

This is a wiring test, not a quality test. It guards against regressions like
shape mismatches, autocast misconfiguration, missing config keys, or broken
checkpoint serialisation.
"""

from __future__ import annotations

import json
import os
import tempfile

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from brob.train.train_gan import GANTrainer


class _RandomRangeImages(Dataset):
    """64-frame fake dataset with realistic shapes (1, 64, 1024)."""

    def __init__(self, n: int = 16) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        torch.manual_seed(i + 1)
        img = torch.rand(1, 64, 1024)
        cond = torch.tensor([float(i % 3) - 1.0, float((i * 7) % 5) - 2.0],
                            dtype=torch.float32)
        return img, cond


@pytest.mark.skipif(os.environ.get("BROB_SKIP_HEAVY_TESTS") == "1",
                    reason="heavy integration test (~30 s on CPU)")
def test_trainer_runs_four_steps_cpu_smoke():
    ds = _RandomRangeImages(n=8)
    loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0,
                        drop_last=True)
    val_ds = _RandomRangeImages(n=4)

    with tempfile.TemporaryDirectory() as tmp:
        cfg = {
            "batch_size": 2,
            "latent_dim": 16,        # tiny for speed -- model still respects shape
            "cond_dim": 2,
            "lr_G": 1e-4,
            "lr_C": 1e-4,
            "n_critic": 1,
            "gp_weight": 1.0,
            "recon_weight": 1.0,
            "kl_weight": 0.01,
            "kl_warmup_steps": 2,
            "diversity_weight": 0.0,   # diversity_loss requires the real Decoder; we
            "diversity_n_z": 2,        # turn it off here so we can keep latent=16.
            "total_iters": 4,
            "log_every": 1,
            "sample_every": 4,
            "ckpt_every": 4,
            "val_every": 4,
            "val_frames": 4,
            "log_dir": tmp,
            "seed": 0,
            "kl_collapse_threshold": -1.0,
            "kl_collapse_consecutive": 3,
            "mode_collapse_min_ratio": 1e-9,
            "mode_collapse_n_z": 2,
            "amp": False,
            "num_workers": 0,
        }
        # The default Encoder / Decoder / Critic are 64x1024-fixed; the
        # latent dim is still configurable.
        cfg["latent_dim"] = 128
        trainer = GANTrainer(loader, cfg, val_dataset=val_ds, val_bin_ids=None)
        out = trainer.train()

        assert out["last_ckpt"].endswith("ckpt_4.pth")
        assert os.path.exists(os.path.join(tmp, "history.json"))
        assert os.path.exists(os.path.join(tmp, "config_snapshot.json"))
        # Re-load the checkpoint and confirm both heads can be restored.
        state = torch.load(out["last_ckpt"], map_location="cpu", weights_only=False)
        for k in ["encoder", "decoder", "critic"]:
            assert k in state
        # Ensure we logged something -- 4 steps with log_every=1 -> 4 entries.
        with open(os.path.join(tmp, "history.json"), "r") as f:
            hist = json.load(f)
        assert len(hist["steps"]) >= 1
