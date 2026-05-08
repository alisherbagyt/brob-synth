"""brob_control — cascaded-PID balance controller for the full-physics TWIP.

Importing this package never imports ROS, so the controller math is
unit-testable from plain pytest. The ROS wrapper lives in `balance_node.py`.
"""

__version__ = "0.1.0"

from .pid import CascadedTWIPBalanceController, PID  # re-exports for convenience

__all__ = ["PID", "CascadedTWIPBalanceController"]
