"""ROS 2 wrapper for the cascaded-PID TWIP balance controller (Phase-6 12.3).

Subscriptions:
    /imu              sensor_msgs/Imu        (pitch + pitch_rate)
    /odom             nav_msgs/Odometry      (vx_meas + yaw_rate_meas)
    /cmd_vel          geometry_msgs/Twist    (target_vx + target_omega)

Publications:
    /balance/wheel_torques  std_msgs/Float64MultiArray   [left, right]

Parameters (read from balance_pid.yaml -- see brob_robot/config/):
    rate_hz                       int
    pitch_offset_rad              float
    pitch_safety_limit_rad        float
    max_wheel_torque_nm           float
    outer.{kp,ki,kd,i_clamp,out_clamp}
    inner.{kp,ki,kd,i_clamp,out_clamp}
    yaw.{kp,ki,kd,i_clamp,out_clamp}

This node is intentionally small and orthogonal to the policy node: balance
is a model-based controller (MASTER_PLAN section 1.4 -- the perception module
is what the diploma is about, balance is solved by classical control here).
"""

from __future__ import annotations

import math


def _quat_to_pitch(qx: float, qy: float, qz: float, qw: float) -> float:
    """Extract pitch (rotation about Y) from a unit quaternion (XYZW)."""
    sinp = 2.0 * (qw * qy - qz * qx)
    sinp = max(-1.0, min(1.0, sinp))
    return math.asin(sinp)


def main(args=None):  # pragma: no cover - exercised by `ros2 run`
    """Entry point used by `ros2 run brob_control balance_node`."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile
    from sensor_msgs.msg import Imu
    from nav_msgs.msg import Odometry
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Float64MultiArray

    from .pid import build_default_controller

    class BalanceNode(Node):
        def __init__(self):
            super().__init__("balance_node")

            # Parameters with sane defaults so the node works without a yaml.
            self.declare_parameter("rate_hz", 100.0)
            self.declare_parameter("pitch_offset_rad", 0.0)
            self.declare_parameter("pitch_safety_limit_rad", 0.50)
            self.declare_parameter("max_wheel_torque_nm", 5.0)
            for loop in ("outer", "inner", "yaw"):
                for key, default in (("kp", 0.0), ("ki", 0.0), ("kd", 0.0),
                                     ("i_clamp", 1.0), ("out_clamp", 5.0)):
                    self.declare_parameter(f"{loop}.{key}", default)

            self.rate_hz = float(self.get_parameter("rate_hz").value)
            params = {
                "pitch_offset_rad": float(self.get_parameter("pitch_offset_rad").value),
                "pitch_safety_limit_rad": float(self.get_parameter("pitch_safety_limit_rad").value),
                "max_wheel_torque_nm": float(self.get_parameter("max_wheel_torque_nm").value),
            }
            for loop in ("outer", "inner", "yaw"):
                params[loop] = {
                    k: float(self.get_parameter(f"{loop}.{k}").value)
                    for k in ("kp", "ki", "kd", "i_clamp", "out_clamp")
                }
            self.ctrl = build_default_controller(params)

            self._pitch = 0.0
            self._pitch_rate = 0.0
            self._vx = 0.0
            self._yaw_rate = 0.0
            self._target_vx = 0.0
            self._target_omega = 0.0
            self._last_t = self.get_clock().now()

            qos = QoSProfile(depth=10)
            self.create_subscription(Imu, "imu", self._on_imu, qos)
            self.create_subscription(Odometry, "odom", self._on_odom, qos)
            self.create_subscription(Twist, "cmd_vel", self._on_cmd_vel, qos)

            self.pub_torque = self.create_publisher(
                Float64MultiArray, "balance/wheel_torques", qos)

            period = 1.0 / max(self.rate_hz, 1.0)
            self.timer = self.create_timer(period, self._tick)
            self.get_logger().info(
                f"balance_node up: rate={self.rate_hz} Hz  safety_limit={params['pitch_safety_limit_rad']:.3f} rad"
            )

        def _on_imu(self, msg: "Imu") -> None:
            q = msg.orientation
            self._pitch = _quat_to_pitch(q.x, q.y, q.z, q.w)
            self._pitch_rate = float(msg.angular_velocity.y)

        def _on_odom(self, msg: "Odometry") -> None:
            self._vx = float(msg.twist.twist.linear.x)
            self._yaw_rate = float(msg.twist.twist.angular.z)

        def _on_cmd_vel(self, msg: "Twist") -> None:
            self._target_vx = float(msg.linear.x)
            self._target_omega = float(msg.angular.z)

        def _tick(self) -> None:
            now = self.get_clock().now()
            dt = (now - self._last_t).nanoseconds * 1e-9
            self._last_t = now
            if dt <= 0.0 or dt > 0.1:
                # First tick or stalled clock — skip to avoid huge integrator kicks.
                return
            left, right = self.ctrl.update(
                self._pitch, self._pitch_rate, self._vx, self._yaw_rate,
                self._target_vx, self._target_omega, dt,
            )
            msg = Float64MultiArray()
            msg.data = [float(left), float(right)]
            self.pub_torque.publish(msg)

    rclpy.init(args=args)
    node = BalanceNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
