"""brob.ros — ROS 2 deployment helpers (Phase-6 section 12.5).

Importing this sub-package never imports rclpy or any sensor_msgs/* binding;
ROS is only touched inside `policy_node.main()`. That keeps the inference
helpers (`points_to_range_image_tensor`, `load_policy_for_inference`,
`run_policy_step`) reachable from plain pytest -- which is how
tests/test_policy_node.py exercises the deployment preprocessing.
"""

from .policy_node import (  # noqa: F401  (re-export for tests)
    load_policy_for_inference,
    points_to_range_image_tensor,
    run_policy_step,
)

__all__ = [
    "load_policy_for_inference",
    "points_to_range_image_tensor",
    "run_policy_step",
]
