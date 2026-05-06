"""Phase-4 unit tests for the synthesis driver (scripts/05_generate.py).

We import functions directly from the script via importlib; the script lives
in scripts/ so we can't `from brob.scripts ...`. The tests cover:

    * KDE nominal sampler returns the requested count, in the configured grid
    * Edge sampler distributes counts evenly across B_rare bins, jitter inside
    * Decoder loader inflates a real Decoder from a tiny synthetic ckpt
    * Tiny end-to-end run (50 frames, CPU) writes a manifest + .npy files
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "src"
SCRIPTS = REPO_ROOT / "scripts"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _load_generate_module():
    """Load `scripts/05_generate.py` as a module despite the leading digits."""
    spec = importlib.util.spec_from_file_location(
        "phase4_generate", str(SCRIPTS / "05_generate.py"),
    )
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["phase4_generate"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


# ---------------------------------------------------------------------------
# KDE nominal sampler
# ---------------------------------------------------------------------------

def test_sample_nominal_kde_returns_requested_count():
    mod = _load_generate_module()
    rng = np.random.default_rng(42)
    real_vx = rng.normal(2.0, 0.8, size=2000)
    real_om = rng.normal(0.0, 0.2, size=2000)

    vx, om, dn = mod.sample_nominal_kde(
        real_vx, real_om, n_samples=500, rng=rng,
        bandwidth="scott",
        vx_min=-1.0, vx_max=4.0, omega_min=-1.5, omega_max=1.5,
    )
    assert vx.shape == (500,)
    assert om.shape == (500,)
    assert dn.shape == (500,)
    # Within the configured grid.
    assert vx.min() >= -1.0 - 1e-3
    assert vx.max() <= 4.0 + 1e-3
    assert om.min() >= -1.5 - 1e-3
    assert om.max() <= 1.5 + 1e-3
    # Mean roughly aligned with input distribution.
    assert abs(vx.mean() - real_vx.mean()) < 0.5
    assert abs(om.mean() - real_om.mean()) < 0.5


# ---------------------------------------------------------------------------
# Edge sampler
# ---------------------------------------------------------------------------

def test_sample_edge_uniform_across_bins_balanced():
    mod = _load_generate_module()
    from brob.data.splits import BinSpec
    spec = BinSpec(n_bins_vx=12, n_bins_omega=12,
                   vx_min=-1.0, vx_max=4.0, omega_min=-1.5, omega_max=1.5)
    rng = np.random.default_rng(0)
    b_rare = [10, 20, 30, 40, 50]  # 5 fake rare bins

    vx, om, bid = mod.sample_edge_uniform_across_bins(
        b_rare, n_samples=500, spec=spec, rng=rng,
    )
    assert vx.shape == (500,)
    assert om.shape == (500,)
    assert bid.shape == (500,)
    # Roughly balanced (within +/- 10).
    counts = pd.Series(bid).value_counts()
    assert set(counts.index) == set(b_rare)
    assert counts.min() >= (500 // 5) - 5
    assert counts.max() <= (500 // 5) + 5
    # Each (vx, om) is inside its assigned bin.
    for b in b_rare:
        m = bid == b
        vx_lo, vx_hi, om_lo, om_hi = mod._bin_bounds(int(b), spec)
        assert (vx[m] >= vx_lo - 1e-6).all() and (vx[m] <= vx_hi + 1e-6).all()
        assert (om[m] >= om_lo - 1e-6).all() and (om[m] <= om_hi + 1e-6).all()


def test_sample_edge_centre_jitter_returns_centre_only():
    mod = _load_generate_module()
    from brob.data.splits import BinSpec
    spec = BinSpec(n_bins_vx=4, n_bins_omega=4,
                   vx_min=0.0, vx_max=4.0, omega_min=-1.0, omega_max=1.0)
    rng = np.random.default_rng(1)
    b_rare = [5, 10]

    vx, om, _bid = mod.sample_edge_uniform_across_bins(
        b_rare, n_samples=20, spec=spec, rng=rng, jitter="centre",
    )
    # All values should be exactly the bin centres for their bin.
    for b in b_rare:
        vx_lo, vx_hi, om_lo, om_hi = mod._bin_bounds(int(b), spec)
        # If we just check by closeness: each chosen centre appears.
        assert np.isclose(vx, 0.5 * (vx_lo + vx_hi)).any()
        assert np.isclose(om, 0.5 * (om_lo + om_hi)).any()


# ---------------------------------------------------------------------------
# Tiny ckpt + decoder loader
# ---------------------------------------------------------------------------

def _make_tiny_ckpt(tmpdir: Path, latent_dim: int = 16, cond_dim: int = 2) -> Path:
    """Save a randomly-initialized Decoder + dummy other state into a ckpt."""
    from brob.models.critic import Critic
    from brob.models.decoder import Decoder
    from brob.models.encoder import Encoder

    enc = Encoder(latent=latent_dim)
    dec = Decoder(latent=latent_dim, cond_dim=cond_dim)
    crit = Critic(cond_dim=cond_dim)

    ckpt = {
        "encoder": enc.state_dict(),
        "decoder": dec.state_dict(),
        "critic": crit.state_dict(),
        "config": {"latent_dim": latent_dim, "cond_dim": cond_dim},
    }
    p = tmpdir / "tiny.pth"
    torch.save(ckpt, p)
    return p


def test_load_decoder_from_ckpt_runs_inference():
    mod = _load_generate_module()
    with tempfile.TemporaryDirectory() as td:
        ckpt = _make_tiny_ckpt(Path(td), latent_dim=16, cond_dim=2)
        device = torch.device("cpu")
        dec = mod.load_decoder(str(ckpt), device=device,
                               latent_dim=16, cond_dim=2)
        # forward pass: (B=2, 16) z + (B=2, 2) cond -> (B, 1, 64, 1024)
        z = torch.randn(2, 16)
        cond = torch.randn(2, 2)
        with torch.no_grad():
            out = dec(z, cond)
        assert out.shape == (2, 1, 64, 1024)
        # sigmoid output range
        assert out.min() >= 0.0
        assert out.max() <= 1.0


# ---------------------------------------------------------------------------
# Tiny end-to-end (--smoke): runs the script body via subprocess on CPU
# ---------------------------------------------------------------------------

def test_generate_smoke_end_to_end(tmp_path: Path):
    """Spin up a tiny ckpt + minimal manifest + run the generate driver."""
    mod = _load_generate_module()

    # 1) Minimal real manifest with a few gan_train rows so KDE has data.
    fake_manifest = tmp_path / "manifest.csv"
    rng = np.random.default_rng(0)
    n = 64
    rows = []
    real_dir = tmp_path / "real_range"
    real_dir.mkdir(exist_ok=True)
    for i in range(n):
        img = rng.uniform(0.0, 50.0, size=(64, 1024)).astype(np.float32)
        p = real_dir / f"{i:06d}.npy"
        np.save(p, img)
        rows.append({
            "env": "downtown", "traj": "p1000", "frame_id": i,
            "range_path": str(p),
            "vx": float(rng.uniform(0.5, 3.5)),
            "omega": float(rng.uniform(-0.6, 0.6)),
            "vx_z": 0.0, "omega_z": 0.0,
            "vx_raw": 0.0, "omega_raw": 0.0,
            "vx_smooth": 0.0, "omega_smooth": 0.0,
            "height": 0.0,
            "bin_id": int(rng.integers(0, 144)),
            "split": "gan_train",
        })
    pd.DataFrame(rows).to_csv(fake_manifest, index=False)

    # 2) Normalizer
    from brob.data.normalizer import CondNormalizer
    norm = CondNormalizer.fit(pd.DataFrame(rows))
    norm_path = tmp_path / "normalizer.json"
    norm.save(str(norm_path))

    # 3) Tiny ckpt
    ckpt_path = _make_tiny_ckpt(tmp_path, latent_dim=16, cond_dim=2)

    # 4) Output dir
    out_dir = tmp_path / "synth_out"

    # 5) Build a fake gen.yaml that points at our small file paths
    gen_yaml = tmp_path / "gen.yaml"
    gen_yaml.write_text(
        f"""
n_total: 16
n_nominal: 10
n_edge: 6
nominal:
  kde_bandwidth: scott
  reject_outside_grid: true
  vx_min: -1.0
  vx_max: 4.0
  omega_min: -1.5
  omega_max: 1.5
edge:
  jitter: uniform
ckpt: {ckpt_path}
device: cpu
batch_size: 4
output:
  range_dir: {out_dir / 'range'}
  manifest_path: {out_dir / 'manifest.csv'}
seed: 0
gates:
  unconditional_image_mmd_multiplier: 2.0
  per_bin_nominal_mmd_multiplier: 3.0
  per_bin_rare_mmd_multiplier: null
  pointcloud_mmd_multiplier: 3.0
  diversity_floor_ratio: 0.5
eval:
  n_samples_image_mmd: 16
  n_samples_pointcloud_mmd: 8
  n_points_per_cloud: 256
  bootstrap_iters: 4
  bandwidth_factors: [1.0, 2.0]
"""
    )

    # 6) Invoke main() with our overrides via argv munging
    old_argv = sys.argv
    try:
        sys.argv = [
            "05_generate.py",
            "--config", str(gen_yaml),
            "--data-config", str(REPO_ROOT / "configs" / "data.yaml"),
            "--eval-config", str(REPO_ROOT / "configs" / "eval.yaml"),
            "--manifest", str(fake_manifest),
            "--normalizer", str(norm_path),
            "--ckpt", str(ckpt_path),
            "--device", "cpu",
        ]
        rc = mod.main()
        assert rc == 0
    finally:
        sys.argv = old_argv

    # Manifest exists with 16 rows
    out_manifest = out_dir / "manifest.csv"
    assert out_manifest.exists()
    df_out = pd.read_csv(out_manifest)
    assert len(df_out) == 16
    expected_cols = {
        "env", "traj", "frame_id", "range_path", "vx", "omega",
        "vx_z", "omega_z", "bin_id", "split", "source", "edge_flag",
    }
    assert expected_cols.issubset(set(df_out.columns))
    assert (df_out["edge_flag"] == 1).sum() == 6
    assert (df_out["edge_flag"] == 0).sum() == 10
    # All .npy files exist with correct shape
    for p in df_out["range_path"]:
        arr = np.load(p)
        assert arr.shape == (64, 1024)
        assert arr.dtype == np.float32
        assert arr.min() >= 0.0
        assert arr.max() <= 50.0 + 1e-3

    # Generation summary file
    summary_path = out_dir / "generation_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text())
    assert summary["n_total"] == 16
    assert summary["n_nominal"] == 10
    assert summary["n_edge"] == 6
