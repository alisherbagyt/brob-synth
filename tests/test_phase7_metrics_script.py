"""Smoke test for scripts/14_phase7_metrics.py.

We don't need a real Gazebo run -- a hand-written CSV is enough to verify
that the metrics script runs end-to-end, writes every expected artefact,
and exits 0 when `--allow-partial` is passed.

This test is the gate that catches regressions in:
  * CSV schema drift between the writer (scripts/13_eval_gazebo.py) and the
    reader (scripts/14_phase7_metrics.py),
  * figure-generation crashes on small / empty / NaN inputs,
  * acceptance JSON shape.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from brob.eval.tier3 import EpisodePlan, SpawnPose, tier3_row


REPO_ROOT = Path(__file__).resolve().parent.parent


def _fake_csv(path: Path, n_per_policy: int = 5) -> None:
    """Write a synthetic tier3_episodes.csv with the schema the driver emits."""
    rows = []
    for policy in ("real", "synth", "real_plus_synth"):
        for seed in (0, 1, 2):
            for k in range(n_per_policy):
                ep = EpisodePlan(
                    policy=policy, seed=seed, episode_idx=k,
                    spawn=SpawnPose(name=f"pose_{k:02d}", x=0.0, y=0.0, yaw=0.0),
                    obstacles=tuple(),
                )
                rows.append(tier3_row(ep, summary={
                    "collision":    (k == 0),
                    "terminated_by": "collision" if k == 0 else "timeout",
                    "time_alive_s": 5.0 if k == 0 else 45.0,
                    "distance_m":   1.5 if k == 0 else 15.0 + 0.1 * k,
                    "mean_vx":      1.2,
                    "mean_abs_omega": 0.3,
                    "mean_abs_omega_edge": 0.6,
                    "n_odom": 100, "n_scan": 100,
                    "min_range_ever": 0.4,
                    "mean_abs_pitch": float("nan"),
                    "max_abs_pitch":  float("nan"),
                    "success":        (k > 0),
                }, ckpt_path=f"runs/policy_{policy}_seed{seed}/best.pth"))
    pd.DataFrame(rows).to_csv(path, index=False)


def test_metrics_script_end_to_end(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    figures_dir = results_dir / "figures"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "tier3_episodes.csv"
    _fake_csv(csv_path, n_per_policy=5)

    script = REPO_ROOT / "scripts" / "14_phase7_metrics.py"
    cmd = [
        sys.executable, str(script),
        "--csv", str(csv_path),
        "--results-dir", str(results_dir),
        "--figures-dir", str(figures_dir),
        "--bootstrap-iters", "100",
        "--allow-partial",
        "--eval-config", str(REPO_ROOT / "configs" / "eval.yaml"),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode == 0, (
        f"metrics script failed (rc={out.returncode})\n"
        f"STDOUT:\n{out.stdout}\nSTDERR:\n{out.stderr}"
    )
    # Artefacts present
    for fname in ("tier3_summary.csv", "tier3_per_seed.csv",
                  "tier3_diff.json", "phase7_acceptance.json"):
        assert (results_dir / fname).exists(), f"missing {fname}"
    for fname in ("phase7_success_bars.png", "phase7_distance_hist.png",
                  "phase7_edge_omega_bars.png", "phase7_termination_pies.png",
                  "phase7_trajectory_table.csv"):
        assert (figures_dir / fname).exists(), f"missing figure {fname}"

    # Summary has CI columns and the diff_blob is well-formed.
    summary = pd.read_csv(results_dir / "tier3_summary.csv")
    for col in ("success_rate", "success_rate_lo", "success_rate_hi",
                "mean_distance", "mean_distance_lo", "mean_distance_hi"):
        assert col in summary.columns
    assert sorted(summary["policy"].unique()) == ["real", "real_plus_synth", "synth"]

    diff = json.loads((results_dir / "tier3_diff.json").read_text())
    # diff(real_plus_synth - real) -- structure is the stats.bootstrap_ci_diff blob.
    assert "diff" in diff and "lo" in diff and "hi" in diff


def test_metrics_script_rejects_missing_csv(tmp_path: Path) -> None:
    script = REPO_ROOT / "scripts" / "14_phase7_metrics.py"
    cmd = [sys.executable, str(script),
           "--csv", str(tmp_path / "does_not_exist.csv"),
           "--results-dir", str(tmp_path),
           "--figures-dir", str(tmp_path / "fig")]
    out = subprocess.run(cmd, capture_output=True, text=True)
    assert out.returncode != 0
    assert "not found" in (out.stderr.lower() + out.stdout.lower())
