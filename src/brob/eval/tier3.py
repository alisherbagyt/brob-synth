"""Tier-3 (Gazebo) orchestration helpers for Phase-7.

MASTER_PLAN reference: section 13. This module is pure Python -- it knows
the *plan* (which policies, which seeds, which spawn poses, which obstacle
positions) and the *headline metrics* (success rate, mean distance, edge-case
|omega| with 95 % bootstrap CIs). The ROS supervisor in
`scripts/13_eval_gazebo.py` consumes a `Tier3Plan` and feeds its episode
results back here for aggregation.

Public API
----------
`Tier3Plan`               - list of (policy, seed, episode_idx, spawn, obstacles)
                            tuples; deterministic from a top-level seed.
`make_plan(...)`          - build a Tier3Plan from configs/eval.yaml + spawn_poses.
`ObstacleRandomizer`      - per-(policy, seed, episode) deterministic XY jitter
                            of the 6 cylinder posts in urban_arena.world.
`spawn_pose_for_episode(...)`
                          - deterministic spawn-pose pick from a permutation of
                            the 30 poses, seeded by (policy, seed, episode_idx).
`tier3_row_keys()`        - the canonical CSV column order.
`headline_metrics(df)`    - per-(policy, seed) and aggregated headline.

Determinism
-----------
A given (top-level seed, policy, seed, episode_idx) tuple ALWAYS produces
the same spawn pose and obstacle layout. Re-running the driver to replace
a crashed episode therefore reproduces the exact world the policy saw.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from .stats import bootstrap_ci_mean


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SpawnPose:
    name: str
    x: float
    y: float
    yaw: float

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SpawnPose":
        return cls(name=str(d["name"]),
                   x=float(d["x"]), y=float(d["y"]),
                   yaw=float(d["yaw"]))


@dataclass(frozen=True)
class ObstaclePose:
    """Pose for one cylinder post (z is fixed in the world file)."""
    name: str
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class EpisodePlan:
    policy: str          # "real" | "synth" | "real_plus_synth"
    seed: int            # outer training seed of the policy ckpt
    episode_idx: int     # 0..N-1 within the seed
    spawn: SpawnPose
    obstacles: tuple[ObstaclePose, ...]

    @property
    def key(self) -> tuple[str, int, int]:
        return (str(self.policy), int(self.seed), int(self.episode_idx))


@dataclass
class Tier3Plan:
    """Ordered list of episode plans.

    `episodes` is iterated in declared order; the driver can skip plans whose
    `key` is already in `results/tier3_episodes.csv` to enable resume.
    """
    policies: list[str]
    seeds: list[int]
    episodes_per_seed: int
    spawn_poses: list[SpawnPose]
    n_obstacles: int
    episodes: list[EpisodePlan] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.episodes)

    def __iter__(self):
        return iter(self.episodes)

    def keys(self) -> list[tuple[str, int, int]]:
        return [p.key for p in self.episodes]


# ---------------------------------------------------------------------------
# Default cylinder-post positions in urban_arena.world (must match the world
# file). The driver passes these in but we hard-code them here so unit tests
# don't need to parse SDF.
# ---------------------------------------------------------------------------
DEFAULT_OBSTACLE_POSITIONS: tuple[ObstaclePose, ...] = (
    ObstaclePose("post_1", -5.0,  0.0, 0.0),
    ObstaclePose("post_2",  5.0,  0.0, 0.0),
    ObstaclePose("post_3",  0.0, -3.0, 0.0),
    ObstaclePose("post_4",  0.0,  3.0, 0.0),
    ObstaclePose("post_5", -2.5, -1.5, 0.0),
    ObstaclePose("post_6",  2.5,  1.5, 0.0),
)


# ---------------------------------------------------------------------------
# Determinism helpers
# ---------------------------------------------------------------------------
def _seeded_rng(*tags: int | str) -> np.random.Generator:
    """Build a numpy Generator deterministic in the tag tuple.

    We hash the tag tuple to a 64-bit seed via numpy.random.SeedSequence,
    which is stable across platforms.
    """
    # SeedSequence accepts any list of ints; cast strings to their stable
    # ASCII byte-sum for reproducibility.
    encoded: list[int] = []
    for t in tags:
        if isinstance(t, str):
            encoded.append(sum(ord(c) for c in t))
            encoded.append(len(t))
        else:
            encoded.append(int(t))
    return np.random.default_rng(np.random.SeedSequence(encoded))


# ---------------------------------------------------------------------------
# Spawn-pose selection
# ---------------------------------------------------------------------------
def spawn_pose_for_episode(
    poses: Sequence[SpawnPose],
    policy: str,
    seed: int,
    episode_idx: int,
    pose_order: Sequence[int] | None = None,
) -> SpawnPose:
    """Pick a spawn pose deterministically.

    Behaviour:
      - If `pose_order` is given (config override), index it modulo length.
      - Else build a per-(policy, seed) permutation of `0..len(poses)-1`
        and index it by `episode_idx % len(poses)`.
    """
    if not poses:
        raise ValueError("no spawn poses available")
    if pose_order is not None and len(pose_order) > 0:
        return poses[int(pose_order[episode_idx % len(pose_order)])]
    rng = _seeded_rng("spawn", policy, seed)
    perm = rng.permutation(len(poses)).tolist()
    return poses[int(perm[episode_idx % len(perm)])]


# ---------------------------------------------------------------------------
# Obstacle randomization
# ---------------------------------------------------------------------------
class ObstacleRandomizer:
    """Per-episode XY-jitter of named obstacle models.

    Walls + buildings are not touched -- only the 6 cylinder posts
    (configurable via `target_model_prefix`). Each post's new pose is
    uniformly distributed inside a disk of radius `max_xy_jitter_m` around
    its default position; the yaw is uniform in `[-max_yaw_jitter_rad,
    +max_yaw_jitter_rad]`. Any draw within `keep_clear_radius_m` of the
    spawn pose is rejection-sampled away.
    """
    def __init__(
        self,
        *,
        enabled: bool = True,
        target_model_prefix: str = "post_",
        n_targets: int = 6,
        max_xy_jitter_m: float = 0.6,
        max_yaw_jitter_rad: float = math.pi,
        keep_clear_radius_m: float = 0.8,
        defaults: Sequence[ObstaclePose] = DEFAULT_OBSTACLE_POSITIONS,
    ):
        self.enabled            = bool(enabled)
        self.target_prefix      = str(target_model_prefix)
        self.n_targets          = int(n_targets)
        self.max_xy             = float(max_xy_jitter_m)
        self.max_yaw            = float(max_yaw_jitter_rad)
        self.keep_clear         = float(keep_clear_radius_m)
        # Filter `defaults` to those matching the prefix and clip to n_targets.
        kept = [p for p in defaults if p.name.startswith(self.target_prefix)]
        if not kept:
            kept = list(defaults)
        self.defaults: list[ObstaclePose] = list(kept[: self.n_targets])

    def sample(
        self,
        policy: str,
        seed: int,
        episode_idx: int,
        spawn_xy: tuple[float, float] | None = None,
    ) -> tuple[ObstaclePose, ...]:
        if not self.enabled:
            return tuple(self.defaults)
        rng = _seeded_rng("obstacles", policy, seed, episode_idx)
        out: list[ObstaclePose] = []
        for base in self.defaults:
            # Rejection-sample so we don't drop a post on top of the spawn.
            for _attempt in range(20):
                # uniform in a disk: r = R * sqrt(u), theta uniform
                r = float(self.max_xy * math.sqrt(rng.random()))
                th = float(2.0 * math.pi * rng.random())
                x = float(base.x + r * math.cos(th))
                y = float(base.y + r * math.sin(th))
                yaw = float(rng.uniform(-self.max_yaw, self.max_yaw))
                if spawn_xy is None or self.keep_clear <= 0.0:
                    break
                if math.hypot(x - float(spawn_xy[0]), y - float(spawn_xy[1])) >= self.keep_clear:
                    break
            else:
                # Fallback: shrink jitter to half until safe.
                x = float(base.x); y = float(base.y); yaw = float(base.yaw)
            out.append(ObstaclePose(name=base.name, x=x, y=y, yaw=yaw))
        return tuple(out)


# ---------------------------------------------------------------------------
# Plan construction
# ---------------------------------------------------------------------------
def make_plan(
    *,
    policies: Sequence[str],
    seeds: Sequence[int],
    episodes_per_seed: int,
    spawn_poses: Sequence[SpawnPose],
    randomizer: ObstacleRandomizer,
    pose_order: Sequence[int] | None = None,
) -> Tier3Plan:
    """Build a deterministic Tier3Plan.

    Order: for policy in policies, for seed in seeds, for episode in 0..N-1.
    The driver should iterate plans in this order so a SIGINT during episode
    K of (real, seed=1) can resume by skipping the first M plans.
    """
    episodes: list[EpisodePlan] = []
    for pol in policies:
        for s in seeds:
            for k in range(int(episodes_per_seed)):
                sp = spawn_pose_for_episode(spawn_poses, pol, int(s), k,
                                            pose_order=pose_order)
                obs = randomizer.sample(pol, int(s), k, spawn_xy=(sp.x, sp.y))
                episodes.append(EpisodePlan(
                    policy=str(pol), seed=int(s), episode_idx=int(k),
                    spawn=sp, obstacles=obs,
                ))
    return Tier3Plan(
        policies=list(policies),
        seeds=[int(s) for s in seeds],
        episodes_per_seed=int(episodes_per_seed),
        spawn_poses=list(spawn_poses),
        n_obstacles=int(randomizer.n_targets),
        episodes=episodes,
    )


# ---------------------------------------------------------------------------
# CSV schema + row composition
# ---------------------------------------------------------------------------
def tier3_row_keys() -> list[str]:
    return [
        "policy", "seed", "episode_idx",
        "spawn_name", "spawn_x", "spawn_y", "spawn_yaw",
        "collision", "terminated_by",
        "time_alive_s", "distance_m",
        "mean_vx", "mean_abs_omega", "mean_abs_omega_edge",
        "min_range_ever", "n_odom", "n_scan",
        "mean_abs_pitch", "max_abs_pitch",
        "success",
        "ckpt_path",
    ]


def tier3_row(
    plan: EpisodePlan,
    summary: dict[str, Any],
    ckpt_path: str = "",
) -> dict[str, Any]:
    return {
        "policy": str(plan.policy),
        "seed":   int(plan.seed),
        "episode_idx": int(plan.episode_idx),
        "spawn_name": str(plan.spawn.name),
        "spawn_x":    float(plan.spawn.x),
        "spawn_y":    float(plan.spawn.y),
        "spawn_yaw":  float(plan.spawn.yaw),
        "collision":  bool(summary["collision"]),
        "terminated_by": str(summary["terminated_by"]),
        "time_alive_s": float(summary["time_alive_s"]),
        "distance_m":   float(summary["distance_m"]),
        "mean_vx":      float(summary["mean_vx"]),
        "mean_abs_omega":      float(summary["mean_abs_omega"]),
        "mean_abs_omega_edge": float(summary["mean_abs_omega_edge"]),
        "min_range_ever":      float(summary["min_range_ever"]),
        "n_odom":              int(summary["n_odom"]),
        "n_scan":              int(summary["n_scan"]),
        "mean_abs_pitch":      float(summary["mean_abs_pitch"]),
        "max_abs_pitch":       float(summary["max_abs_pitch"]),
        "success":             bool(summary["success"]),
        "ckpt_path":           str(ckpt_path or ""),
    }


# ---------------------------------------------------------------------------
# Headline metrics with bootstrap CIs (MASTER_PLAN section 13.2)
# ---------------------------------------------------------------------------
def headline_metrics(
    df: pd.DataFrame,
    *,
    n_iters: int = 2000,
    seed_base: int = 17,
) -> pd.DataFrame:
    """Aggregate per-policy headline numbers + 95 % bootstrap CIs.

    Returns one row per policy with columns:
        policy, n_episodes,
        success_rate, success_rate_lo, success_rate_hi,
        mean_distance, mean_distance_lo, mean_distance_hi,
        edge_omega_mean, edge_omega_lo, edge_omega_hi,
        collision_rate,
    Aggregates 90 episodes per policy (3 seeds x 30) when the full Phase-7
    sweep is present. Empty / partial inputs degrade gracefully.
    """
    if df.empty:
        return pd.DataFrame(columns=[
            "policy", "n_episodes",
            "success_rate", "success_rate_lo", "success_rate_hi",
            "mean_distance", "mean_distance_lo", "mean_distance_hi",
            "edge_omega_mean", "edge_omega_lo", "edge_omega_hi",
            "collision_rate",
        ])
    rows: list[dict[str, Any]] = []
    for i, pol in enumerate(sorted(df["policy"].unique())):
        sub = df[df["policy"] == pol]
        succ = sub["success"].astype(int).to_numpy()
        dist = sub["distance_m"].to_numpy(dtype=float)
        edge = sub["mean_abs_omega_edge"].to_numpy(dtype=float)
        edge = edge[np.isfinite(edge)]
        coll = sub["collision"].astype(int).to_numpy()

        ci_succ = bootstrap_ci_mean(succ.tolist(), n_iters=n_iters,
                                    seed=seed_base + 3 * i + 0)
        ci_dist = bootstrap_ci_mean(dist.tolist(), n_iters=n_iters,
                                    seed=seed_base + 3 * i + 1)
        if edge.size > 0:
            ci_edge = bootstrap_ci_mean(edge.tolist(), n_iters=n_iters,
                                        seed=seed_base + 3 * i + 2)
        else:
            ci_edge = {"mean": float("nan"), "lo": float("nan"),
                       "hi": float("nan"), "n": 0}

        rows.append({
            "policy":        str(pol),
            "n_episodes":    int(succ.size),
            "success_rate":  float(ci_succ["mean"]),
            "success_rate_lo": float(ci_succ["lo"]),
            "success_rate_hi": float(ci_succ["hi"]),
            "mean_distance": float(ci_dist["mean"]),
            "mean_distance_lo": float(ci_dist["lo"]),
            "mean_distance_hi": float(ci_dist["hi"]),
            "edge_omega_mean": float(ci_edge["mean"]),
            "edge_omega_lo":   float(ci_edge["lo"]),
            "edge_omega_hi":   float(ci_edge["hi"]),
            "collision_rate":  float(coll.mean()) if coll.size else float("nan"),
        })
    return pd.DataFrame(rows)


def per_seed_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Per (policy, seed) breakdown.

    Useful as a sanity-check before the headline aggregate: the three seeds
    of one policy should be in the same ballpark. Used by
    scripts/14_phase7_metrics.py.
    """
    if df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for (pol, s), sub in df.groupby(["policy", "seed"]):
        succ = sub["success"].astype(int).to_numpy()
        edge = sub["mean_abs_omega_edge"].to_numpy(dtype=float)
        edge = edge[np.isfinite(edge)]
        rows.append({
            "policy": str(pol),
            "seed":   int(s),
            "n_episodes": int(len(sub)),
            "success_rate": float(succ.mean()) if succ.size else 0.0,
            "mean_distance": float(sub["distance_m"].mean()),
            "mean_vx":       float(sub["mean_vx"].mean()),
            "edge_omega":    float(edge.mean()) if edge.size else float("nan"),
            "collision_rate": float(sub["collision"].astype(int).mean()),
        })
    return pd.DataFrame(rows)


def filter_pending(plan: Tier3Plan, done_keys: Iterable[tuple[str, int, int]]) -> list[EpisodePlan]:
    """Return the subset of `plan.episodes` whose key is NOT in `done_keys`.

    Used by the driver's --resume support.
    """
    done = set((str(p), int(s), int(k)) for (p, s, k) in done_keys)
    return [e for e in plan.episodes if e.key not in done]
