"""Unit tests for the pure-Python Phase-7 episode-state machine.

No ROS / Gazebo dependency. We drive `EpisodeState` directly with synthetic
odometry / scan / IMU samples and check every termination rule and metric
aggregation.

MASTER_PLAN references: section 13.1 (episode protocol), section 13.2
(headline metrics). These tests are the only thing protecting us from a
silent regression in collision detection or the success criterion.
"""

from __future__ import annotations

import math

import pytest

from brob.eval.episode_runner import (
    EpisodeConfig,
    EpisodeState,
    TerminationReason,
)


# ---------------------------------------------------------------------------
# EpisodeConfig
# ---------------------------------------------------------------------------
def test_episode_config_defaults_match_master_plan():
    c = EpisodeConfig()
    assert c.episode_max_seconds == 60.0
    assert c.success_min_alive_seconds == 30.0
    assert c.collision_min_consec_frames >= 1


def test_episode_config_from_yaml_dict_overrides():
    d = {
        "episode_max_seconds": 45.0,
        "success_min_alive_seconds": 20.0,
        "collision_min_range_m": 0.25,
        "collision_min_consec_frames": 2,
        "edge_case_vx_min": 1.0,
    }
    c = EpisodeConfig.from_yaml_dict(d)
    assert c.episode_max_seconds == 45.0
    assert c.success_min_alive_seconds == 20.0
    assert c.collision_min_range_m == 0.25
    assert c.collision_min_consec_frames == 2
    assert c.edge_case_vx_min == 1.0


def test_episode_config_from_yaml_dict_handles_none():
    assert isinstance(EpisodeConfig.from_yaml_dict(None), EpisodeConfig)
    assert isinstance(EpisodeConfig.from_yaml_dict({}), EpisodeConfig)


# ---------------------------------------------------------------------------
# Basic odom accumulation
# ---------------------------------------------------------------------------
def test_initial_state_not_terminated():
    s = EpisodeState()
    assert s.terminated is False
    do_term, why = s.should_terminate()
    assert do_term is False
    assert why == TerminationReason.NOT_TERMINATED
    summary = s.summary()
    assert summary["n_odom"] == 0
    assert summary["distance_m"] == 0.0
    assert summary["success"] is False


def test_odom_accumulates_distance_and_vx():
    cfg = EpisodeConfig(edge_case_vx_min=10.0)  # no edge samples
    s = EpisodeState(config=cfg)
    # Two samples 1 m apart over 1 s at vx=1.0
    s.record_odom(0.0, 0.0, 0.0, 1.0, 0.2)
    s.record_odom(1.0, 1.0, 0.0, 1.0, 0.2)
    summary = s.summary()
    assert summary["n_odom"] == 2
    assert summary["distance_m"] == pytest.approx(1.0)
    assert summary["mean_vx"] == pytest.approx(1.0)
    assert summary["mean_abs_omega"] == pytest.approx(0.2)


def test_edge_omega_computed_only_above_threshold():
    cfg = EpisodeConfig(edge_case_vx_min=1.5)
    s = EpisodeState(config=cfg)
    # Below threshold -- ignored in edge metric
    s.record_odom(0.0, 0.0, 0.0, 0.5, 0.4)
    s.record_odom(0.1, 0.0, 0.0, 1.0, 0.3)
    # Above threshold
    s.record_odom(0.2, 0.0, 0.0, 2.0, 1.0)
    s.record_odom(0.3, 0.0, 0.0, 2.5, 0.8)
    summary = s.summary()
    assert summary["mean_abs_omega_edge"] == pytest.approx((1.0 + 0.8) / 2.0)


def test_edge_omega_nan_when_no_edge_samples():
    cfg = EpisodeConfig(edge_case_vx_min=10.0)
    s = EpisodeState(config=cfg)
    s.record_odom(0.0, 0.0, 0.0, 1.0, 0.5)
    s.record_odom(1.0, 1.0, 0.0, 1.0, 0.5)
    summary = s.summary()
    assert math.isnan(summary["mean_abs_omega_edge"])


# ---------------------------------------------------------------------------
# Termination: collision
# ---------------------------------------------------------------------------
def test_scan_collision_requires_consecutive_close_frames():
    cfg = EpisodeConfig(collision_min_range_m=0.2, collision_min_consec_frames=3)
    s = EpisodeState(config=cfg)
    s.record_odom(0.0, 0.0, 0.0, 1.0, 0.0)
    # One transient near-reading is debounced
    s.record_scan(0.1, 0.15)
    assert not s.terminated
    # A non-close reading resets the counter
    s.record_scan(0.2, 0.30)
    s.record_scan(0.3, 0.15)
    s.record_scan(0.4, 0.15)
    assert not s.terminated  # only 2 in a row
    s.record_scan(0.5, 0.15)
    assert s.terminated
    assert s.terminated_by == TerminationReason.COLLISION


def test_scan_far_reading_does_not_terminate():
    cfg = EpisodeConfig(collision_min_range_m=0.2, collision_min_consec_frames=1)
    s = EpisodeState(config=cfg)
    s.record_odom(0.0, 0.0, 0.0, 1.0, 0.0)
    s.record_scan(0.1, 5.0)
    s.record_scan(0.2, 3.0)
    s.record_scan(0.3, 1.0)
    assert not s.terminated


def test_scan_nan_ignored():
    cfg = EpisodeConfig(collision_min_range_m=0.2, collision_min_consec_frames=1)
    s = EpisodeState(config=cfg)
    s.record_odom(0.0, 0.0, 0.0, 1.0, 0.0)
    s.record_scan(0.1, float("nan"))
    s.record_scan(0.2, float("inf"))
    assert s.n_scan == 0
    assert not s.terminated


# ---------------------------------------------------------------------------
# Termination: timeout
# ---------------------------------------------------------------------------
def test_timeout_via_tick_clock_without_odom():
    cfg = EpisodeConfig(episode_max_seconds=2.0,
                        success_min_alive_seconds=1.0)
    s = EpisodeState(config=cfg)
    s.record_odom(0.0, 0.0, 0.0, 1.0, 0.0)
    s.tick_clock(0.5)
    assert not s.terminated
    s.tick_clock(2.1)
    # tick_clock should mark termination directly via the should_terminate path.
    do_term, why = s.should_terminate()
    assert do_term
    assert why == TerminationReason.TIMEOUT


def test_should_terminate_idempotent_on_terminated_state():
    cfg = EpisodeConfig(collision_min_range_m=0.2, collision_min_consec_frames=1)
    s = EpisodeState(config=cfg)
    s.record_odom(0.0, 0.0, 0.0, 1.0, 0.0)
    s.record_scan(0.1, 0.05)
    assert s.terminated
    # Subsequent should_terminate keeps the original reason.
    for _ in range(5):
        do_term, why = s.should_terminate()
        assert do_term is True
        assert why == TerminationReason.COLLISION


# ---------------------------------------------------------------------------
# Termination: pitch fall (only relevant if record_pitch is called)
# ---------------------------------------------------------------------------
def test_pitch_fall_triggers_when_threshold_exceeded():
    cfg = EpisodeConfig(pitch_fall_rad=0.4)
    s = EpisodeState(config=cfg)
    s.record_odom(0.0, 0.0, 0.0, 1.0, 0.0)
    s.record_pitch(0.1, 0.2)
    assert not s.terminated
    s.record_pitch(0.2, -0.5)
    assert s.terminated
    assert s.terminated_by == TerminationReason.PITCH_FALL


def test_pitch_metric_aggregates_even_without_termination():
    cfg = EpisodeConfig(pitch_fall_rad=10.0)  # never triggers
    s = EpisodeState(config=cfg)
    s.record_odom(0.0, 0.0, 0.0, 1.0, 0.0)
    s.record_pitch(0.1, 0.1)
    s.record_pitch(0.2, -0.3)
    summary = s.summary()
    assert summary["max_abs_pitch"] == pytest.approx(0.3)
    assert summary["mean_abs_pitch"] == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# Success criterion
# ---------------------------------------------------------------------------
def test_success_requires_alive_threshold_and_no_collision():
    cfg = EpisodeConfig(episode_max_seconds=60.0,
                        success_min_alive_seconds=30.0)
    s = EpisodeState(config=cfg)
    s.record_odom(0.0, 0.0, 0.0, 1.0, 0.0)
    s.record_odom(31.0, 1.0, 0.0, 1.0, 0.0)
    s.maybe_finalize_timeout()
    # Not yet at 60 s -- should_terminate False, summary still mid-episode.
    summary = s.summary()
    assert summary["time_alive_s"] == pytest.approx(31.0)
    assert summary["success"] is True


def test_collision_episode_is_never_success():
    cfg = EpisodeConfig(success_min_alive_seconds=1.0,
                        collision_min_range_m=0.2, collision_min_consec_frames=1)
    s = EpisodeState(config=cfg)
    s.record_odom(0.0, 0.0, 0.0, 1.0, 0.0)
    s.record_odom(50.0, 50.0, 0.0, 1.0, 0.0)  # well past the threshold
    s.record_scan(50.0, 0.05)
    summary = s.summary()
    assert summary["collision"] is True
    assert summary["success"] is False


def test_short_episode_with_no_collision_is_not_success():
    cfg = EpisodeConfig(success_min_alive_seconds=30.0)
    s = EpisodeState(config=cfg)
    s.record_odom(0.0, 0.0, 0.0, 1.0, 0.0)
    s.record_odom(5.0, 5.0, 0.0, 1.0, 0.0)
    summary = s.summary()
    assert summary["success"] is False
    assert summary["collision"] is False
