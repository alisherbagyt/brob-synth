"""Console-script entry point for the steering-policy ROS node.

Thin re-export of `brob.ros.policy_node:main` so that
    `ros2 run brob_policy policy_node`
boots the inference loop. Keeping the implementation in `brob.ros` lets pure
Python tests (under `tests/`) exercise it without ament_python install.
"""

from __future__ import annotations


def main(args=None):  # pragma: no cover - thin wrapper, exercised in tests
    from brob.ros.policy_node import main as _impl_main
    _impl_main(args)


if __name__ == "__main__":  # pragma: no cover
    main()
