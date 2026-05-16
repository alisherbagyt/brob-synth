"""Tests for the Tier-3 plan / randomizer / metrics helpers.

No ROS / Gazebo. Drives `brob.eval.tier3` directly. Covers:
    * deterministic spawn-pose selection
    * deterministic obstacle randomization (same seed -> same poses)
    * Tier3Plan iteration order
    * headline_metrics + per_seed_metrics on a synthetic dataframe
    * filter_pending (resume support)
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from brob.eval.tier3 import (
    EpisodePlan,
    ObstaclePose,
    ObstacleRandomizer,
    SpawnPose,
    filter_pending,
    headline_metrics,
    make_plan,
    per_seed_metrics,
    spawn_pose_for_episode,
    tier3_row,
    tier3_row_keys,
)


# Helpers ---------------------------------------------------------------------
def _sample_poses(n: int = 4) -> list[SpawnPose]:
    return [SpawnPose(name=f"pose_{i:02d}", x=float(i), y=0.0, yaw=0.0)
            for i in range(n)]


# spawn_pose_for_episode ------------------------------------------------------
def test_spawn_pose_deterministic_same_inputs():
    poses = _sample_poses(6)
    a = spawn_pose_for_episode(poses, "real", 0, 3)
    b = spawn_pose_for_episode(poses, "real", 0, 3)
    assert a == b


def test_spawn_pose_changes_with_seed():
    poses = _sample_poses(6)
    names_per_seed = {
        s: tuple(spawn_pose_for_episode(poses, "real", s, k).name for k in range(6))
        for s in (0, 1, 2)
    }
    # Permutations should not all be identical for distinct seeds.
    assert len(set(names_per_seed.values())) > 1


def test_spawn_pose_order_override_used_verbatim():
    poses = _sample_poses(4)
    order = [3, 0, 1, 2]
    picks = [spawn_pose_for_episode(poses, "real", 0, k, pose_order=order).name
             for k in range(8)]
    # Pattern repeats modulo the order length.
    assert picks[:4] == ["pose_03", "pose_00", "pose_01", "pose_02"]
    assert picks[4:8] == picks[:4]


def test_spawn_pose_raises_on_empty_list():
    with pytest.raises(ValueError):
        spawn_pose_for_episode([], "real", 0, 0)


# ObstacleRandomizer ----------------------------------------------------------
def test_randomizer_deterministic_for_same_seed():
    r = ObstacleRandomizer(max_xy_jitter_m=0.5, keep_clear_radius_m=0.0)
    a = r.sample("real", 0, 7)
    b = r.sample("real", 0, 7)
    assert tuple((o.name, round(o.x, 8), round(o.y, 8), round(o.yaw, 8)) for o in a) == \
           tuple((o.name, round(o.x, 8), round(o.y, 8), round(o.yaw, 8)) for o in b)


def test_randomizer_changes_between_seeds():
    r = ObstacleRandomizer(max_xy_jitter_m=0.5, keep_clear_radius_m=0.0)
    a = r.sample("real", 0, 7)
    b = r.sample("real", 1, 7)
    assert any((ao.x, ao.y) != (bo.x, bo.y) for ao, bo in zip(a, b))


def test_randomizer_respects_keep_clear_radius():
    """Posts must stay outside the keep-clear disk around the spawn."""
    spawn = (0.0, 0.0)
    r = ObstacleRandomizer(
        max_xy_jitter_m=10.0,           # huge jitter
        keep_clear_radius_m=1.0,
        defaults=[
            # Centred on the spawn so the keep-clear rule has work to do.
            ObstaclePose(name="post_1", x=0.0, y=0.0, yaw=0.0),
        ],
        n_targets=1,
    )
    for k in range(20):
        out = r.sample("real", 0, k, spawn_xy=spawn)
        assert math.hypot(out[0].x, out[0].y) >= 1.0 - 1e-9


def test_randomizer_disabled_returns_defaults():
    r = ObstacleRandomizer(enabled=False)
    out = r.sample("real", 0, 0)
    assert tuple((o.name, o.x, o.y) for o in out) == \
           tuple((o.name, o.x, o.y) for o in r.defaults)


# Tier3Plan -------------------------------------------------------------------
def test_make_plan_total_count_matches_master_plan():
    poses = _sample_poses(5)
    rnd = ObstacleRandomizer(enabled=False, n_targets=6)
    plan = make_plan(
        policies=["real", "synth", "real_plus_synth"],
        seeds=[0, 1, 2],
        episodes_per_seed=30,
        spawn_poses=poses,
        randomizer=rnd,
    )
    assert len(plan) == 3 * 3 * 30 == 270


def test_make_plan_iteration_order():
    poses = _sample_poses(5)
    rnd = ObstacleRandomizer(enabled=False, n_targets=6)
    plan = make_plan(
        policies=["a", "b"],
        seeds=[10, 20],
        episodes_per_seed=2,
        spawn_poses=poses,
        randomizer=rnd,
    )
    keys = [e.key for e in plan]
    assert keys == [
        ("a", 10, 0), ("a", 10, 1),
        ("a", 20, 0), ("a", 20, 1),
        ("b", 10, 0), ("b", 10, 1),
        ("b", 20, 0), ("b", 20, 1),
    ]


# filter_pending --------------------------------------------------------------
def test_filter_pending_drops_completed_keys():
    poses = _sample_poses(3)
    rnd = ObstacleRandomizer(enabled=False, n_targets=6)
    plan = make_plan(policies=["x"], seeds=[0],
                      episodes_per_seed=4, spawn_poses=poses, randomizer=rnd)
    done = [("x", 0, 0), ("x", 0, 2)]
    pending = filter_pending(plan, done)
    pending_keys = [p.key for p in pending]
    assert pending_keys == [("x", 0, 1), ("x", 0, 3)]


# tier3_row + headline_metrics + per_seed_metrics -----------------------------
def _fake_summary(success: bool, dist: float, edge_omega: float | None = 0.5,
                  collision: bool = False, alive: float = 45.0) -> dict:
    return {
        "collision": collision,
        "terminated_by": "collision" if collision else "timeout",
        "time_alive_s": alive,
        "distance_m": dist,
        "mean_vx": 1.0,
        "mean_abs_omega": 0.3,
        "mean_abs_omega_edge": float("nan") if edge_omega is None else edge_omega,
        "n_odom": 100, "n_scan": 100,
        "min_range_ever": 0.5,
        "mean_abs_pitch": float("nan"), "max_abs_pitch": float("nan"),
        "success": success,
    }


def _fake_plan(policy: str, seed: int, k: int) -> EpisodePlan:
    return EpisodePlan(
        policy=policy, seed=seed, episode_idx=k,
        spawn=SpawnPose(name="pose_00", x=0.0, y=0.0, yaw=0.0),
        obstacles=tuple(),
    )


def test_tier3_row_keys_stable_schema():
    keys = tier3_row_keys()
    expected = {"policy", "seed", "episode_idx", "success", "collision",
                "distance_m", "time_alive_s", "min_range_ever",
                "mean_vx", "mean_abs_omega", "mean_abs_omega_edge",
                "spawn_name", "spawn_x", "spawn_y", "spawn_yaw",
                "n_odom", "n_scan", "terminated_by",
                "mean_abs_pitch", "max_abs_pitch", "ckpt_path"}
    assert set(keys) == expected


def test_tier3_row_round_trip():
    ep = _fake_plan("real", 0, 7)
    row = tier3_row(ep, _fake_summary(True, 12.5), ckpt_path="runs/X/best.pth")
    df = pd.DataFrame([row])
    # All declared keys are present.
    assert set(tier3_row_keys()).issubset(set(df.columns))
    assert df.loc[0, "policy"] == "real"
    assert df.loc[0, "ckpt_path"] == "runs/X/best.pth"
    assert df.loc[0, "success"] is True or df.loc[0, "success"] == 1


def _make_synthetic_tier3(rng_seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(rng_seed)
    rows = []
    # 3 policies x 3 seeds x 10 episodes for fast tests
    rates = {"real": 0.55, "synth": 0.45, "real_plus_synth": 0.75}
    for pol in ("real", "synth", "real_plus_synth"):
        for seed in (0, 1, 2):
            for k in range(10):
                succ = bool(rng.random() < rates[pol])
                rows.append(tier3_row(
                    _fake_plan(pol, seed, k),
                    _fake_summary(success=succ,
                                   dist=float(10.0 + 5.0 * rng.random()),
                                   edge_omega=float(0.3 + 0.5 * rng.random()),
                                   collision=not succ and rng.random() < 0.5),
                ))
    return pd.DataFrame(rows)


def test_headline_metrics_returns_one_row_per_policy_with_cis():
    df = _make_synthetic_tier3(rng_seed=42)
    summary = headline_metrics(df, n_iters=300, seed_base=7)
    assert set(summary["policy"]) == {"real", "synth", "real_plus_synth"}
    assert len(summary) == 3
    for _, row in summary.iterrows():
        assert row["n_episodes"] == 30
        assert 0.0 <= row["success_rate"] <= 1.0
        assert row["success_rate_lo"] <= row["success_rate"] <= row["success_rate_hi"]
        assert row["mean_distance_lo"] <= row["mean_distance"] <= row["mean_distance_hi"]


def test_headline_metrics_handles_empty():
    out = headline_metrics(pd.DataFrame(), n_iters=10)
    assert out.empty
    # Schema preserved
    for col in ("policy", "success_rate", "mean_distance", "collision_rate"):
        assert col in out.columns


def test_per_seed_metrics_groups_by_policy_and_seed():
    df = _make_synthetic_tier3(rng_seed=11)
    per_seed = per_seed_metrics(df)
    assert len(per_seed) == 3 * 3
    for _, r in per_seed.iterrows():
        assert r["n_episodes"] == 10


def test_headline_metrics_edge_omega_nan_skip():
    """If every episode of a policy has NaN edge omega (no episodes hit the
    vx threshold), edge_omega columns should be NaN but the function must not
    crash.
    """
    rows = []
    for pol in ("real", "synth"):
        for k in range(8):
            rows.append(tier3_row(
                _fake_plan(pol, 0, k),
                _fake_summary(True, 3.0, edge_omega=None),
            ))
    df = pd.DataFrame(rows)
    out = headline_metrics(df, n_iters=100, seed_base=1)
    for _, r in out.iterrows():
        assert math.isnan(r["edge_omega_mean"])
        assert math.isnan(r["edge_omega_lo"])
        assert math.isnan(r["edge_omega_hi"])
