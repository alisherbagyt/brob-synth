"""Phase-5 trainer 1-step smoke + integration test.

Skips when the real manifest hasn't been preprocessed (`data/processed/manifest.csv`
absent) so the test suite stays green on a fresh clone before Phase-1 has run.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile

import pytest
import torch


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST = os.path.join(REPO_ROOT, "data", "processed", "manifest.csv")
SYNTH_MANIFEST = os.path.join(REPO_ROOT, "data", "synthetic", "manifest.csv")
NORMALIZER = os.path.join(REPO_ROOT, "data", "processed", "normalizer.json")


def _have_real_manifest() -> bool:
    return (os.path.exists(MANIFEST)
            and os.path.exists(NORMALIZER))


def _have_synth_manifest() -> bool:
    return os.path.exists(SYNTH_MANIFEST)


@pytest.mark.skipif(not _have_real_manifest(),
                     reason="data/processed/manifest.csv not present (Phase-1 not run)")
def test_policy_trainer_smoke_real():
    """1-epoch real-mode smoke that writes ckpts in a tempdir; checks
    summary.json has the expected keys."""
    from brob.train.train_policy import train_one_run

    with tempfile.TemporaryDirectory() as tmp:
        cfg = {
            "arch": "small_cnn",
            "epochs": 1,
            "batch_size": 4,
            "val_fraction": 0.2,
            "val_min_frames": 16,
            "early_stopping_patience": 0,
            "log_every": 0,
            "num_workers": 0,
            "amp": False,                # CPU-friendly
            "manifest_csv": MANIFEST,
            "synth_manifest_csv": SYNTH_MANIFEST,
            "normalizer_path": NORMALIZER,
        }
        summary = train_one_run(
            mode="real", seed=0, config=cfg,
            repo_root=REPO_ROOT,
            log_dir_override=os.path.join(tmp, "policy_real_seed0"),
        )
        assert summary["mode"] == "real"
        assert summary["seed"] == 0
        assert summary["epochs_completed"] >= 1
        assert os.path.exists(summary["best_ckpt"])
        # Loaded ckpt has the expected keys
        state = torch.load(summary["best_ckpt"], map_location="cpu", weights_only=False)
        assert "policy" in state
        assert state["mode"] == "real"


@pytest.mark.skipif(not (_have_real_manifest() and _have_synth_manifest()),
                     reason="real or synth manifest missing")
def test_policy_trainer_smoke_real_plus_synth():
    """1-epoch real_plus_synth smoke; verifies the union dataset wiring."""
    from brob.train.train_policy import train_one_run

    with tempfile.TemporaryDirectory() as tmp:
        cfg = {
            "arch": "small_cnn",
            "epochs": 1,
            "batch_size": 4,
            "val_fraction": 0.2,
            "val_min_frames": 16,
            "early_stopping_patience": 0,
            "log_every": 0,
            "num_workers": 0,
            "amp": False,
            "manifest_csv": MANIFEST,
            "synth_manifest_csv": SYNTH_MANIFEST,
            "normalizer_path": NORMALIZER,
        }
        summary = train_one_run(
            mode="real_plus_synth", seed=0, config=cfg,
            repo_root=REPO_ROOT,
            log_dir_override=os.path.join(tmp, "policy_real_plus_synth_seed0"),
        )
        assert summary["mode"] == "real_plus_synth"
        # Union should be strictly larger than real-only
        # (we don't assert exact counts because that's covered by dataset tests).
        assert summary["n_train"] > 100
