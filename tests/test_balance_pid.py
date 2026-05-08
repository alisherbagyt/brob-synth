"""Phase-6 (MASTER_PLAN section 12.3) tests for the cascaded-PID controller.

These tests live in the diploma `tests/` so they run in the same `pytest`
sweep as the rest of the project. They exercise the *math* layer directly --
the ROS wrapper (`balance_node.py`) is never imported here, so these run on
Windows without ROS installed.

Coverage:
    - PID convergence on a constant setpoint
    - PID anti-windup (i_clamp + out_clamp respected)
    - Cascaded controller goes to (0, 0) outside the pitch safety limit
    - Yaw differential: positive omega target -> right > left torque
    - reset() clears integrators
"""

from __future__ import annotations

import os
import sys

import pytest

# The brob_control package lives under ros_ws/src/brob_control. Add it to
# sys.path so a plain pytest run finds it without colcon being involved.
HERE = os.path.dirname(os.path.abspath(__file__))
ROS_PKG = os.path.abspath(os.path.join(HERE, "..", "ros_ws", "src", "brob_control"))
if ROS_PKG not in sys.path:
    sys.path.insert(0, ROS_PKG)

from brob_control.pid import PID, CascadedTWIPBalanceController, build_default_controller  # noqa: E402


# ---------------------------------------------------------------------------
# Single-loop PID
# ---------------------------------------------------------------------------
def test_pid_converges_on_constant_setpoint():
    """A PI controller acting on a first-order plant should drive the
    measurement towards the setpoint with zero steady-state error."""
    pid = PID(kp=2.0, ki=1.0, kd=0.0, i_clamp=10.0, out_clamp=10.0)
    measurement = 0.0
    setpoint = 1.0
    dt = 0.05
    for _ in range(400):
        u = pid.step(setpoint - measurement, dt, measurement=measurement)
        # plant: dx/dt = -x + u
        measurement += dt * (-measurement + u)
    assert abs(measurement - setpoint) < 0.05, f"final meas={measurement}"


def test_pid_anti_windup_i_clamp():
    """With ki>0 and a constant nonzero error, the integrator must NOT exceed
    the clamp."""
    pid = PID(kp=0.0, ki=10.0, kd=0.0, i_clamp=2.0, out_clamp=1e9)
    for _ in range(1000):
        out = pid.step(error=1.0, dt=0.1)
    # internal _i is bounded by i_clamp (the contract); output equals _i here.
    assert abs(out) <= 2.0 + 1e-9


def test_pid_out_clamp():
    pid = PID(kp=1000.0, ki=0.0, kd=0.0, out_clamp=3.0)
    out = pid.step(error=10.0, dt=0.01)
    assert abs(out) <= 3.0 + 1e-9


def test_pid_reset_clears_integrator():
    pid = PID(kp=0.0, ki=1.0, kd=0.0, i_clamp=10.0)
    for _ in range(50):
        pid.step(error=1.0, dt=0.1)
    pid.reset()
    out = pid.step(error=0.0, dt=0.1)
    assert abs(out) < 1e-9


def test_pid_zero_dt_is_safe():
    pid = PID(kp=1.0, ki=1.0, kd=1.0)
    out = pid.step(error=0.5, dt=0.0)
    # No NaNs or divisions by zero; output equals kp * error + 0 (no I/D update).
    assert out == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Cascaded controller
# ---------------------------------------------------------------------------
def _default_ctrl() -> CascadedTWIPBalanceController:
    return build_default_controller({
        "outer": {"kp": 0.2, "ki": 0.05, "kd": 0.0, "i_clamp": 1.0, "out_clamp": 0.3},
        "inner": {"kp": 12.0, "ki": 0.10, "kd": 1.5, "i_clamp": 1.0, "out_clamp": 5.0},
        "yaw":   {"kp": 0.5, "ki": 0.05, "kd": 0.0, "i_clamp": 0.5, "out_clamp": 2.5},
        "pitch_offset_rad": 0.0,
        "pitch_safety_limit_rad": 0.5,
        "max_wheel_torque_nm": 5.0,
    })


def test_cascaded_outputs_zero_outside_safety_limit():
    ctrl = _default_ctrl()
    l, r = ctrl.update(pitch=0.6,        # > safety_limit (0.5 rad ~ 28 deg)
                       pitch_rate=0.0,
                       vx_meas=0.0, yaw_rate_meas=0.0,
                       vx_target=0.5, omega_target=0.0,
                       dt=0.01)
    assert l == 0.0 and r == 0.0


def test_cascaded_yaw_differential_sign():
    """Positive omega_target with zero measured yaw_rate -> right > left."""
    ctrl = _default_ctrl()
    # one tick to seed derivatives; subsequent tick should already show the diff
    ctrl.update(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.01)
    l, r = ctrl.update(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.01)
    assert r > l, f"expected right ({r}) > left ({l}) for positive omega target"


def test_cascaded_inner_loop_corrects_forward_tilt():
    """With the body tilted forward (pitch > 0) and zero target velocity, the
    inner loop should command a POSITIVE base torque to drive the wheels
    forward and catch the falling body (standard TWIP balance)."""
    ctrl = _default_ctrl()
    # zero pitch_setpoint (vx_target = vx_meas = 0); pitch tilted forward.
    ctrl.update(0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01)
    l, r = ctrl.update(0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01)
    base = 0.5 * (l + r)
    assert base > 0.0, f"forward tilt should produce positive base torque; got {base}"


def test_cascaded_inner_loop_corrects_backward_tilt():
    """Symmetric to the previous test: pitch < 0 -> base torque < 0."""
    ctrl = _default_ctrl()
    ctrl.update(-0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01)
    l, r = ctrl.update(-0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01)
    base = 0.5 * (l + r)
    assert base < 0.0, f"backward tilt should produce negative base torque; got {base}"


def test_cascaded_steady_state_zero_output():
    """At pitch=0, vx_meas=vx_target, omega_meas=omega_target the controller
    should produce ~zero torque (no integrator wind-up either)."""
    ctrl = _default_ctrl()
    for _ in range(20):
        l, r = ctrl.update(0.0, 0.0, 1.0, 0.5, 1.0, 0.5, 0.01)
    assert abs(l) < 0.05 and abs(r) < 0.05, f"steady state torques L={l} R={r} not near zero"


def test_cascaded_torque_clamp():
    """Output must respect max_wheel_torque_nm."""
    ctrl = _default_ctrl()
    # Hammer it with a huge error (vx_target very high).
    for _ in range(50):
        l, r = ctrl.update(0.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.01)
    assert abs(l) <= 5.0 + 1e-9
    assert abs(r) <= 5.0 + 1e-9


def test_build_default_controller_uses_safe_defaults():
    """Empty params dict still constructs a usable controller."""
    ctrl = build_default_controller({})
    l, r = ctrl.update(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01)
    assert l == 0.0 and r == 0.0
