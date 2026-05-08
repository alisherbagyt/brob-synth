"""brob_policy — ROS 2 wrapper for the Phase-5 steering policy.

The numeric implementation lives in `src/brob/ros/policy_node.py` (the diploma's
main brob package, installed editable in the brob venv) so that the deployment
preprocessing matches training byte-for-byte. This package only ships the rclpy
boot-strap entry point and the launch files.
"""

__version__ = "0.1.0"
