"""Pure-Python episode-state machine for Phase-7 Tier-3 evaluation.

MASTER_PLAN reference: section 13.1 (episode protocol) and section 13.2
(headline metrics). This module contains NO ROS imports -- the ROS-aware
supervisor in `scripts/13_eval_gazebo.py` feeds it odom / scan / imu samples,
and the state machine decides when an episode terminates and what its
summary metrics are.

Why a pure-Python core?
-----------------------
The 270-episode driver is hard to unit-test under CI because rclpy + Gazebo
are heavy. Splitting it into (1) a pure-Python state machine and (2) a thin
ROS wrapper means every termination rule, every metric aggregation, and
every CSV row can be exercised in `tests/test_tier3_runner.py` with plain
numpy arrays. The integration tests live in `scripts/15_phase7_smoketest.sh`.

Public API
----------

`EpisodeConfig`       - dataclass of thresholds (mirrors configs/eval.yaml
                         tier3 block; loaders convert YAML -> this).
`EpisodeState`        - per-episode state machine. Methods:
                            record_odom(t, x, y, vx, omega)
                            record_scan(t, min_range)
                            record_pitch(t, pitch_rad)
                            should_terminate() -> (bool, reason)
                            summary() -> dict
`TerminationReason`   - string constants for `should_terminate()`'s reason.

A new EpisodeState is constructed at the start of each episode. The
caller is responsible for resetting between episodes -- the state machine
itself is single-shot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Termination reason tags. Used in the CSV `terminated_by` column.
# ---------------------------------------------------------------------------
class TerminationReason:
    NOT_TERMINATED = "running"
    TIMEOUT        = "timeout"
    COLLISION      = "collision"
    PITCH_FALL     = "pitch_fall"   # only used when the full-physics twip
                                    # robot is used (non-default).


@dataclass
class EpisodeConfig:
    """Per-episode thresholds.

    All fields default to the MASTER_PLAN section 13.1 + section 12.6 values,
    so callers that only know about a subset can construct the dataclass
    without keyword args. Production callers pull from configs/eval.yaml
    via `from_yaml_dict()`.
    """
    episode_max_seconds: float       = 60.0
    success_min_alive_seconds: float = 30.0
    # LiDAR proximity threshold for collision detection. The stabilized
    # robot can't fall, so we proxy contact with min-range over /scan.
    collision_min_range_m: float     = 0.15
    collision_min_consec_frames: int = 3
    # Speed threshold for the "edge-case behaviour" metric
    # (mean |omega| conditional on vx > edge_case_vx_min).
    edge_case_vx_min: float          = 1.5
    # Optional pitch-fall threshold; only applied if record_pitch() is fed.
    pitch_fall_rad: float            = 0.5    # ~28 deg, well past balance recovery

    @classmethod
    def from_yaml_dict(cls, d: dict | None) -> "EpisodeConfig":
        if not d:
            return cls()
        f = lambda k, default: float(d.get(k, default))
        i = lambda k, default: int(d.get(k, default))
        return cls(
            episode_max_seconds       = f("episode_max_seconds", 60.0),
            success_min_alive_seconds = f("success_min_alive_seconds", 30.0),
            collision_min_range_m     = f("collision_min_range_m", 0.15),
            collision_min_consec_frames = i("collision_min_consec_frames", 3),
            edge_case_vx_min          = f("edge_case_vx_min", 1.5),
            pitch_fall_rad            = f("pitch_fall_rad", 0.5),
        )


@dataclass
class EpisodeState:
    """Per-episode metric accumulator + termination judge.

    Time is in seconds. The first `record_odom()` call defines t0 (if t is
    not provided as an absolute clock value, callers should pass a relative
    one and we'll subtract t0 internally). All odom records are appended;
    summary() computes the headline metrics off the appended buffers.
    """
    config: EpisodeConfig = field(default_factory=EpisodeConfig)

    t0: Optional[float]   = None
    t_last: Optional[float] = None

    # Trajectory accumulators
    _x_last: Optional[float] = None
    _y_last: Optional[float] = None
    _x0: Optional[float] = None
    _y0: Optional[float] = None
    distance_m: float       = 0.0
    n_odom: int             = 0
    sum_vx: float           = 0.0
    sum_abs_omega: float    = 0.0
    n_edge: int             = 0
    sum_abs_omega_edge: float = 0.0

    # Scan-based collision tracking
    n_scan: int             = 0
    min_range_ever: float   = float("inf")
    _consec_close: int      = 0

    # IMU pitch tracking (optional; only used for full-physics twip variant)
    n_pitch: int            = 0
    sum_abs_pitch: float    = 0.0
    max_abs_pitch: float    = 0.0

    # Termination
    terminated: bool        = False
    terminated_by: str      = TerminationReason.NOT_TERMINATED
    terminated_at: Optional[float] = None

    # -----------------------------------------------------------------------
    # Recording
    # -----------------------------------------------------------------------
    def record_odom(self, t: float, x: float, y: float,
                    vx: float, omega: float) -> None:
        """Append one odometry sample.

        `t` is a monotonic float (seconds). `vx` is the robot's forward
        velocity in m/s, `omega` is yaw rate in rad/s (NOT a wheel speed).
        """
        t = float(t); x = float(x); y = float(y)
        vx = float(vx); omega = float(omega)
        if self.t0 is None:
            self.t0 = t
            self._x0 = x
            self._y0 = y
            self._x_last = x
            self._y_last = y
        else:
            # Path-length accumulator
            assert self._x_last is not None and self._y_last is not None
            dx = x - self._x_last
            dy = y - self._y_last
            self.distance_m += math.hypot(dx, dy)
            self._x_last = x
            self._y_last = y
        self.t_last = t
        self.n_odom += 1
        self.sum_vx += vx
        self.sum_abs_omega += abs(omega)
        if vx > float(self.config.edge_case_vx_min):
            self.n_edge += 1
            self.sum_abs_omega_edge += abs(omega)

    def record_scan(self, t: float, min_range: float) -> None:
        """Append one LiDAR-min-range sample (used for collision detection).

        `min_range` is the minimum distance observed in the current /scan
        frame, in meters. A NaN / inf value is ignored.
        """
        if not math.isfinite(min_range):
            return
        self.n_scan += 1
        if min_range < self.min_range_ever:
            self.min_range_ever = float(min_range)
        if min_range < float(self.config.collision_min_range_m):
            self._consec_close += 1
            if (not self.terminated
                    and self._consec_close >= int(self.config.collision_min_consec_frames)):
                self._terminate(float(t), TerminationReason.COLLISION)
        else:
            self._consec_close = 0

    def record_pitch(self, t: float, pitch_rad: float) -> None:
        """Append one IMU pitch sample (twip-only). Triggers PITCH_FALL when
        |pitch| > config.pitch_fall_rad.
        """
        if not math.isfinite(pitch_rad):
            return
        p = abs(float(pitch_rad))
        self.n_pitch += 1
        self.sum_abs_pitch += p
        if p > self.max_abs_pitch:
            self.max_abs_pitch = p
        if not self.terminated and p > float(self.config.pitch_fall_rad):
            self._terminate(float(t), TerminationReason.PITCH_FALL)

    def tick_clock(self, t: float) -> None:
        """Optional: feed the current clock so timeout can trigger even with
        no further odom updates (e.g. if the robot stopped publishing /odom).
        """
        if self.t0 is None:
            return
        elapsed = float(t) - self.t0
        if not self.terminated and elapsed >= float(self.config.episode_max_seconds):
            self._terminate(float(t), TerminationReason.TIMEOUT)

    # -----------------------------------------------------------------------
    # Queries
    # -----------------------------------------------------------------------
    def elapsed(self) -> float:
        """Wall-clock since first odom sample, in seconds; 0 before t0."""
        if self.t0 is None or self.t_last is None:
            return 0.0
        return max(0.0, float(self.t_last) - float(self.t0))

    def should_terminate(self) -> tuple[bool, str]:
        """Return (terminate?, reason). Does NOT mutate state.

        Callers should invoke this after every record_* call. Timeouts are
        decided here (not in record_odom) so the supervisor loop can drive
        the clock even without odom samples.
        """
        if self.terminated:
            return True, self.terminated_by
        if self.t0 is None or self.t_last is None:
            return False, TerminationReason.NOT_TERMINATED
        if (self.t_last - self.t0) >= float(self.config.episode_max_seconds):
            return True, TerminationReason.TIMEOUT
        return False, TerminationReason.NOT_TERMINATED

    def maybe_finalize_timeout(self) -> None:
        """If the clock has passed the timeout, commit the termination."""
        do_term, why = self.should_terminate()
        if do_term and not self.terminated:
            assert self.t_last is not None
            self._terminate(float(self.t_last), why)

    # -----------------------------------------------------------------------
    # Internal
    # -----------------------------------------------------------------------
    def _terminate(self, t: float, reason: str) -> None:
        self.terminated     = True
        self.terminated_by  = str(reason)
        self.terminated_at  = float(t)

    # -----------------------------------------------------------------------
    # Output
    # -----------------------------------------------------------------------
    def summary(self) -> dict:
        """Episode summary -- one row in tier3_episodes.csv.

        Fields:
            collision            : bool, terminated_by == COLLISION
            terminated_by        : str  termination reason
            time_alive_s         : float, elapsed time
            distance_m           : float, integrated path length
            mean_vx              : float, mean forward velocity over odom
            mean_abs_omega       : float, mean |omega| over odom
            mean_abs_omega_edge  : float, mean |omega| over odom with vx>thr
            n_odom               : int
            n_scan               : int
            min_range_ever       : float, smallest LiDAR return in episode
            success              : bool, alive>=min AND not collided
            mean_abs_pitch       : float, only filled if record_pitch() used
            max_abs_pitch        : float, only filled if record_pitch() used
        """
        time_alive = self.elapsed()
        mean_vx     = self.sum_vx        / self.n_odom if self.n_odom else 0.0
        mean_aw     = self.sum_abs_omega / self.n_odom if self.n_odom else 0.0
        mean_aw_e   = (self.sum_abs_omega_edge / self.n_edge) if self.n_edge else float("nan")
        mean_p      = (self.sum_abs_pitch      / self.n_pitch) if self.n_pitch else float("nan")
        max_p       = self.max_abs_pitch  if self.n_pitch else float("nan")
        min_range   = self.min_range_ever if math.isfinite(self.min_range_ever) else float("nan")
        collided    = (self.terminated_by == TerminationReason.COLLISION)
        success = bool(
            (not collided)
            and (time_alive >= float(self.config.success_min_alive_seconds))
        )
        return {
            "collision":            bool(collided),
            "terminated_by":        str(self.terminated_by),
            "time_alive_s":         float(time_alive),
            "distance_m":           float(self.distance_m),
            "mean_vx":              float(mean_vx),
            "mean_abs_omega":       float(mean_aw),
            "mean_abs_omega_edge":  float(mean_aw_e),
            "n_odom":               int(self.n_odom),
            "n_scan":               int(self.n_scan),
            "min_range_ever":       float(min_range),
            "mean_abs_pitch":       float(mean_p),
            "max_abs_pitch":        float(max_p),
            "success":              bool(success),
        }
