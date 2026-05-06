"""Phase-4 unit tests for the MMD eval gate (scripts/06_eval_synthetic.py).

Tests cover:
    * real_vs_real_baseline returns finite stats and a list of N samples
    * gate_pass: passes when ratio <= multiplier, fails otherwise
    * evaluate_gates: nominal + rare gating logic, diversity floor
    * Tiny end-to-end: build fake real/synth manifests + run main on CPU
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

from brob.eval.mmd import gate_pass, real_vs_real_baseline


def _load_eval_module():
    spec = importlib.util.spec_from_file_location(
        "phase4_eval_synthetic", str(SCRIPTS / "06_eval_synthetic.py"),
    )
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["phase4_eval_synthetic"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _load_generate_module():
    spec = importlib.util.spec_from_file_location(
        "phase4_generate", str(SCRIPTS / "05_generate.py"),
    )
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["phase4_generate"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


# ---------------------------------------------------------------------------
# real_vs_real_baseline
# ---------------------------------------------------------------------------

def test_real_vs_real_baseline_finite_and_low():
    torch.manual_seed(0)
    real = torch.rand(64, 1, 8, 16)
    out = real_vs_real_baseline(real, n_iters=20, seed=0)
    assert out["n_iters"] == 20
    assert np.isfinite(out["mean"])
    assert np.isfinite(out["p95"])
    # Same-source bootstrap MMDs cluster near 0 (well below 0.5).
    assert out["mean"] < 0.5
    assert out["p95"] >= out["mean"] - 1e-9


def test_real_vs_real_baseline_handles_tiny():
    real = torch.rand(4, 1, 4, 8)
    out = real_vs_real_baseline(real, n_iters=10)
    # Tiny reals -> nan, n_iters=0
    assert out["n_iters"] == 0
    assert np.isnan(out["mean"]) or out["mean"] == 0.0
    assert np.isnan(out["p95"]) or out["p95"] == 0.0


# ---------------------------------------------------------------------------
# gate_pass
# ---------------------------------------------------------------------------

def test_gate_pass_below_cap():
    passed, ratio = gate_pass(measured=0.10, baseline_p95=0.05, multiplier=3.0)
    assert ratio == pytest.approx(2.0)
    assert passed is True


def test_gate_pass_above_cap():
    passed, ratio = gate_pass(measured=0.50, baseline_p95=0.05, multiplier=3.0)
    assert ratio == pytest.approx(10.0)
    assert passed is False


def test_gate_pass_handles_invalid_baseline():
    passed, ratio = gate_pass(measured=0.10, baseline_p95=0.0, multiplier=3.0)
    assert passed is True  # non-finite or zero -> treat as N/A pass
    assert np.isnan(ratio)


def test_gate_pass_handles_nan_measured():
    passed, ratio = gate_pass(measured=float("nan"), baseline_p95=0.05, multiplier=3.0)
    assert passed is True
    assert np.isnan(ratio)


# ---------------------------------------------------------------------------
# evaluate_gates structure
# ---------------------------------------------------------------------------

def test_evaluate_gates_structure_passes_for_perfect_synth():
    mod = _load_eval_module()
    res = mod.SuiteResult(
        image_mmd=0.05,
        image_mmd_baseline_mean=0.05,
        image_mmd_baseline_p95=0.10,
        pointcloud_mmd=0.10,
        pointcloud_mmd_baseline_mean=0.05,
        pointcloud_mmd_baseline_p95=0.10,
        per_bin_mmd_nominal=[(1, 0.10), (2, 0.15)],
        per_bin_mmd_rare=[(101, 0.30)],
        per_bin_mmd_baseline_mean=0.05,
        per_bin_mmd_baseline_p95=0.10,
        diversity_ratio=0.8,
        real_pixel_variance=0.05,
        synth_diversity_variance=0.04,
    )
    cfg = {
        "gates": {
            "unconditional_image_mmd_multiplier": 2.0,
            "per_bin_nominal_mmd_multiplier": 3.0,
            "per_bin_rare_mmd_multiplier": None,
            "pointcloud_mmd_multiplier": 3.0,
            "diversity_floor_ratio": 0.5,
        }
    }
    g = mod.evaluate_gates(res, cfg)
    assert g.unconditional_mmd["passed"] is True
    assert g.per_bin_nominal_mmd["passed"] is True
    assert g.per_bin_rare_mmd["gated"] is False  # reported only
    assert g.pointcloud_mmd["passed"] is True
    assert g.diversity["passed"] is True
    assert g.all_gates_passed is True


def test_evaluate_gates_fails_when_diversity_too_low():
    mod = _load_eval_module()
    res = mod.SuiteResult(
        image_mmd=0.05, image_mmd_baseline_p95=0.10,
        pointcloud_mmd=0.10, pointcloud_mmd_baseline_p95=0.10,
        per_bin_mmd_nominal=[], per_bin_mmd_rare=[],
        per_bin_mmd_baseline_p95=0.10,
        diversity_ratio=0.05, real_pixel_variance=0.05,
        synth_diversity_variance=0.0025,
    )
    cfg = {"gates": {"unconditional_image_mmd_multiplier": 2.0,
                     "per_bin_nominal_mmd_multiplier": 3.0,
                     "per_bin_rare_mmd_multiplier": None,
                     "pointcloud_mmd_multiplier": 3.0,
                     "diversity_floor_ratio": 0.5}}
    g = mod.evaluate_gates(res, cfg)
    assert g.diversity["passed"] is False
    assert g.all_gates_passed is False


def test_evaluate_gates_fails_when_image_mmd_too_high():
    mod = _load_eval_module()
    res = mod.SuiteResult(
        image_mmd=0.50, image_mmd_baseline_p95=0.10,
        pointcloud_mmd=0.10, pointcloud_mmd_baseline_p95=0.10,
        per_bin_mmd_nominal=[], per_bin_mmd_rare=[],
        per_bin_mmd_baseline_p95=0.10,
        diversity_ratio=0.8, real_pixel_variance=0.05,
        synth_diversity_variance=0.04,
    )
    cfg = {"gates": {"unconditional_image_mmd_multiplier": 2.0,
                     "per_bin_nominal_mmd_multiplier": 3.0,
                     "per_bin_rare_mmd_multiplier": None,
                     "pointcloud_mmd_multiplier": 3.0,
                     "diversity_floor_ratio": 0.5}}
    g = mod.evaluate_gates(res, cfg)
    assert g.unconditional_mmd["passed"] is False
    assert g.all_gates_passed is False


# ---------------------------------------------------------------------------
# Tiny end-to-end: real + synth manifests, eval driver runs to PASS/FAIL
# ---------------------------------------------------------------------------

def _write_real_manifest(tmp_path: Path, n: int = 64, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = []
    rdir = tmp_path / "real_range"
    rdir.mkdir(exist_ok=True)
    for i in range(n):
        img = rng.uniform(0.0, 50.0, size=(64, 1024)).astype(np.float32)
        p = rdir / f"{i:06d}.npy"
        np.save(p, img)
        rows.append({
            "env": "downtown", "traj": "p1000", "frame_id": i,
            "range_path": str(p),
            "vx": float(rng.uniform(0.5, 3.5)),
            "omega": float(rng.uniform(-0.6, 0.6)),
            "vx_z": 0.0, "omega_z": 0.0,
            "bin_id": int(rng.integers(0, 144)),
            "split": "gan_train",
        })
    df = pd.DataFrame(rows)
    p = tmp_path / "manifest.csv"
    df.to_csv(p, index=False)
    return df, p


def _write_synth_manifest(tmp_path: Path, df_real: pd.DataFrame, seed: int = 1, n: int = 32):
    rng = np.random.default_rng(seed)
    rows = []
    sdir = tmp_path / "synth_range"
    sdir.mkdir(exist_ok=True)
    # Match the bins of the real manifest so per-bin overlap is non-empty.
    bins_pool = df_real["bin_id"].tolist()
    for i in range(n):
        img = rng.uniform(0.0, 50.0, size=(64, 1024)).astype(np.float32)
        p = sdir / f"{i:06d}.npy"
        np.save(p, img)
        rows.append({
            "env": "synth", "traj": "synth_seed0", "frame_id": i,
            "range_path": str(p),
            "vx": float(rng.uniform(0.5, 3.5)),
            "omega": float(rng.uniform(-0.6, 0.6)),
            "vx_z": 0.0, "omega_z": 0.0,
            "bin_id": int(bins_pool[i % len(bins_pool)]),
            "split": "synth_train", "source": "synth",
            "edge_flag": int(i % 5 == 0),
            "kde_density": 0.0,
        })
    df = pd.DataFrame(rows)
    p = tmp_path / "synth_manifest.csv"
    df.to_csv(p, index=False)
    return df, p


def test_eval_synthetic_smoke_end_to_end(tmp_path: Path):
    eval_mod = _load_eval_module()
    gen_mod = _load_generate_module()

    df_real, real_manifest_path = _write_real_manifest(tmp_path, n=80)
    df_synth, synth_manifest_path = _write_synth_manifest(tmp_path, df_real, n=40)

    # Normalizer
    from brob.data.normalizer import CondNormalizer
    norm = CondNormalizer.fit(df_real)
    norm_path = tmp_path / "normalizer.json"
    norm.save(str(norm_path))

    # Tiny ckpt + tiny gen.yaml
    from brob.models.critic import Critic
    from brob.models.decoder import Decoder
    from brob.models.encoder import Encoder
    enc = Encoder(latent=16); dec = Decoder(latent=16, cond_dim=2); crit = Critic(cond_dim=2)
    ckpt_path = tmp_path / "tiny.pth"
    torch.save({
        "encoder": enc.state_dict(),
        "decoder": dec.state_dict(),
        "critic": crit.state_dict(),
        "config": {"latent_dim": 16, "cond_dim": 2},
    }, ckpt_path)

    gen_yaml = tmp_path / "gen.yaml"
    gen_yaml.write_text(
        f"""
n_total: 32
n_nominal: 20
n_edge: 12
nominal: {{kde_bandwidth: scott, reject_outside_grid: true,
           vx_min: -1.0, vx_max: 4.0, omega_min: -1.5, omega_max: 1.5}}
edge: {{jitter: uniform}}
ckpt: {ckpt_path}
device: cpu
batch_size: 4
output: {{range_dir: {tmp_path / 'r'}, manifest_path: {tmp_path / 'r.csv'}}}
seed: 0
gates:
  unconditional_image_mmd_multiplier: 50.0
  per_bin_nominal_mmd_multiplier: 50.0
  per_bin_rare_mmd_multiplier: null
  pointcloud_mmd_multiplier: 50.0
  diversity_floor_ratio: 0.0
eval:
  n_samples_image_mmd: 32
  n_samples_pointcloud_mmd: 16
  n_points_per_cloud: 256
  bootstrap_iters: 8
  bandwidth_factors: [1.0, 2.0]
"""
    )

    out_dir = tmp_path / "results"
    out_dir.mkdir()
    old_argv = sys.argv
    try:
        sys.argv = [
            "06_eval_synthetic.py",
            "--gen-config", str(gen_yaml),
            "--data-config", str(REPO_ROOT / "configs" / "data.yaml"),
            "--eval-config", str(REPO_ROOT / "configs" / "eval.yaml"),
            "--manifest", str(real_manifest_path),
            "--synth-manifest", str(synth_manifest_path),
            "--normalizer", str(norm_path),
            "--ckpt", str(ckpt_path),
            "--output-dir", str(out_dir),
            "--device", "cpu",
            "--n-image-samples", "32",
            "--n-pointcloud-samples", "16",
            "--bootstrap-iters", "8",
        ]
        rc = eval_mod.main()
        # rc is 0 if all gates pass; with the very loose multipliers above the
        # smoke test should pass.  We still accept rc == 1 as long as the
        # outputs exist (a smoke test on random images can't be guaranteed to
        # pass at any multiplier).
        assert rc in (0, 1)
    finally:
        sys.argv = old_argv

    assert (out_dir / "mmd_suite.csv").exists()
    assert (out_dir / "phase4_perbin_mmd.csv").exists()
    assert (out_dir / "phase4_gates.json").exists()

    summary = json.loads((out_dir / "phase4_gates.json").read_text())
    assert "metrics" in summary and "gates" in summary
    assert np.isfinite(summary["metrics"]["image_mmd"])
    assert np.isfinite(summary["metrics"]["pointcloud_mmd"])
