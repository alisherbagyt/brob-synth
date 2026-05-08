"""Pure-Python PID + cascaded TWIP balance controller (Phase-6 section 12.3).

This module is intentionally ROS-free so the math is unit-testable from plain
pytest. Two classes:

    PID                          -- single-loop PID with anti-windup + output clamp.
    CascadedTWIPBalanceController-- TWIP outer/inner cascade + yaw loop on top.

Sign conventions (also documented in config/balance_pid.yaml):

    pitch positive     -> body tilting forward (rotation about +Y, top falls in +X)
    To accelerate forward (vx_target > vx_meas) you must FIRST lean forward
    (pitch > 0) and then the wheels chase that lean.

    positive vx_err     -> pitch_setpoint positive   (lean forward to accelerate)
    positive (pitch - setpoint) -> wheel_torque positive
                                   (drive wheels forward to catch the body)
    positive omega_err  -> robot turning too slowly counter-clockwise
        -> torque_diff positive     (left wheel slower, right wheel faster)

Per-call IO (`update`):

    inputs : pitch (rad), pitch_rate (rad/s), vx_meas (m/s),
             yaw_rate_meas (rad/s), vx_target (m/s), omega_target (rad/s),
             dt (s)
    output : (left_torque_nm, right_torque_nm)
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PID:
    """Classical PID with derivative-on-measurement and anti-windup.

    `i_clamp` bounds the integrator (units of error * time).
    `out_clamp` bounds the final output (same units as the gain product).
    Set either to a very large number to effectively disable.
    """

    kp: float
    ki: float = 0.0
    kd: float = 0.0
    i_clamp: float = 1e9
    out_clamp: float = 1e9
    _i: float = field(default=0.0, init=False)
    _prev_meas: float | None = field(default=None, init=False)

    def reset(self) -> None:
        self._i = 0.0
        self._prev_meas = None

    def step(self, error: float, dt: float, measurement: float | None = None) -> float:
        """Advance the loop by `dt` and return the controller output.

        If `measurement` is supplied we compute the derivative on the
        measurement (more robust to setpoint steps); otherwise we fall back to
        derivative-on-error using `error` itself.
        """
        if dt <= 0.0:
            return self._clamp(self.kp * error + self._i)
        # Integral (with anti-windup clamp).
        self._i = max(-self.i_clamp, min(self.i_clamp, self._i + self.ki * error * dt))
        # Derivative.
        if measurement is None:
            d = 0.0  # we have no previous error to compare against without a buffer
            if self._prev_meas is not None:
                # When measurement isn't passed in, treat error itself as "x"
                d = -(error - (-self._prev_meas)) / dt  # cancellation (kept for clarity)
            self._prev_meas = -error  # store ~"-error" so the next call's diff is consistent
        else:
            if self._prev_meas is None:
                d = 0.0
            else:
                # derivative on measurement -> sign flipped so it opposes change
                d = -(measurement - self._prev_meas) / dt
            self._prev_meas = measurement
        out = self.kp * error + self._i + self.kd * d
        return self._clamp(out)

    def _clamp(self, x: float) -> float:
        return max(-self.out_clamp, min(self.out_clamp, x))


# ---------------------------------------------------------------------------
# Cascaded TWIP balance
# ---------------------------------------------------------------------------

@dataclass
class CascadedTWIPBalanceController:
    """Cascaded PID for a TWIP: vx -> pitch -> wheel_torque, plus yaw loop.

    Per the diploma plan the headline experiments use the planar-move
    (stabilized) URDF, so this controller is a stretch goal. It exists because
    MASTER_PLAN section 12.3 commits to it, and the unit tests below (in
    tests/test_balance_pid.py) are part of Phase-6 acceptance.
    """

    outer: PID                        # vx_err -> pitch_setpoint
    inner: PID                        # pitch_err -> base_torque
    yaw:   PID                        # omega_err -> torque_diff
    pitch_offset_rad: float = 0.0
    pitch_safety_limit_rad: float = 0.5
    max_wheel_torque_nm: float = 5.0

    def reset(self) -> None:
        self.outer.reset()
        self.inner.reset()
        self.yaw.reset()

    def update(
        self,
        pitch: float,
        pitch_rate: float,
        vx_meas: float,
        yaw_rate_meas: float,
        vx_target: float,
        omega_target: float,
        dt: float,
    ) -> tuple[float, float]:
        """Advance one tick. Returns (left_torque, right_torque) in N·m.

        If |pitch - pitch_offset| exceeds the safety limit we shut off motor
        torque (returns (0, 0)) -- the robot has fallen, no point fighting.
        """
        pitch_corr = pitch - self.pitch_offset_rad
        if abs(pitch_corr) > self.pitch_safety_limit_rad:
            self.reset()
            return 0.0, 0.0

        # Outer: velocity error -> desired pitch.  Positive vx_err (going too
        # slowly forward) -> positive pitch_setpoint (lean forward).
        vx_err = vx_target - vx_meas
        pitch_setpoint = self.outer.step(vx_err, dt, measurement=vx_meas)

        # Inner: positive pitch BEYOND the desired lean -> positive torque
        # (drive wheels forward to catch the falling body).  Note the sign:
        # the error fed to the PID is (measured - setpoint), opposite of the
        # convention used for the outer loop, so the inner output has the
        # correct physical sign for a TWIP.
        pitch_err_for_torque = pitch_corr - pitch_setpoint
        base_torque = self.inner.step(pitch_err_for_torque, dt, measurement=pitch_corr)

        # Yaw: omega error -> torque differential (left = base - dt, right = base + dt).
        omega_err = omega_target - yaw_rate_meas
        torque_diff = self.yaw.step(omega_err, dt, measurement=yaw_rate_meas)

        left = base_torque - torque_diff
        right = base_torque + torque_diff
        cap = float(self.max_wheel_torque_nm)
        left = max(-cap, min(cap, left))
        right = max(-cap, min(cap, right))
        return left, right


# ---------------------------------------------------------------------------
# Convenience factory used by the ROS node
# ---------------------------------------------------------------------------

def build_default_controller(params: dict) -> CascadedTWIPBalanceController:
    """Build a controller from a flat dict matching balance_pid.yaml schema."""
    def _pid_from(d: dict) -> PID:
        return PID(
            kp=float(d.get("kp", 0.0)),
            ki=float(d.get("ki", 0.0)),
            kd=float(d.get("kd", 0.0)),
            i_clamp=float(d.get("i_clamp", 1e9)),
            out_clamp=float(d.get("out_clamp", 1e9)),
        )
    return CascadedTWIPBalanceController(
        outer=_pid_from(params.get("outer", {})),
        inner=_pid_from(params.get("inner", {})),
        yaw=_pid_from(params.get("yaw", {})),
        pitch_offset_rad=float(params.get("pitch_offset_rad", 0.0)),
        pitch_safety_limit_rad=float(params.get("pitch_safety_limit_rad", 0.5)),
        max_wheel_torque_nm=float(params.get("max_wheel_torque_nm", 5.0)),
    )


# ---------------------------------------------------------------------------
# Smoke entry-point (`pid_smoke` console script)
# ---------------------------------------------------------------------------

def _smoke_main() -> None:  # pragma: no cover - operator helper
    """Run a 200-tick smoke loop with default gains and print final state."""
    ctrl = build_default_controller({
        "outer": {"kp": 0.2, "ki": 0.05, "kd": 0.0, "out_clamp": 0.3},
        "inner": {"kp": 12.0, "ki": 0.1, "kd": 1.5, "out_clamp": 5.0},
        "yaw":   {"kp": 0.5, "ki": 0.05, "kd": 0.0, "out_clamp": 2.5},
    })
    pitch = 0.05  # start tilted 3 deg forward
    vx = 0.0
    yaw_rate = 0.0
    dt = 0.01
    target_vx = 0.5
    target_om = 0.0
    for k in range(200):
        l, r = ctrl.update(pitch, 0.0, vx, yaw_rate, target_vx, target_om, dt)
        # Trivial dynamics for smoke: pitch -> falls; torque pushes vx and
        # rights pitch (very crude — not a real sim).
        vx += 0.5 * (l + r) * dt
        pitch += (0.05 - 0.4 * (l + r)) * dt
        yaw_rate += 0.2 * (r - l) * dt
    print(f"smoke: vx={vx:+.3f}  pitch={pitch:+.3f}  yaw_rate={yaw_rate:+.3f}  L={l:+.3f}  R={r:+.3f}")
