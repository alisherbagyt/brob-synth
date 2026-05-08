"""Phase-6 policy.launch.py — start the steering-policy node alone.

Useful when Gazebo is already running (e.g. brought up by sim.launch.py without
a ckpt) and you want to swap policies between Tier-3 episodes without
restarting the simulator.

Usage:
    ros2 launch brob_policy policy.launch.py ckpt:=runs/policy_real_seed0/best.pth
    ros2 launch brob_policy policy.launch.py ckpt:=... arch:=small_cnn device:=cuda
"""

from __future__ import annotations

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("ckpt", description="Path to best.pth from Phase 5"),
        DeclareLaunchArgument("arch", default_value="small_cnn"),
        DeclareLaunchArgument("device", default_value="auto"),
        DeclareLaunchArgument("scan_topic", default_value="scan"),
        DeclareLaunchArgument("cmd_vel_topic", default_value="cmd_vel"),
        DeclareLaunchArgument("max_vx", default_value="3.0"),
        DeclareLaunchArgument("max_omega", default_value="1.5"),
        Node(
            package="brob_policy",
            executable="policy_node",
            name="policy_node",
            output="screen",
            parameters=[{
                "ckpt_path": LaunchConfiguration("ckpt"),
                "arch": LaunchConfiguration("arch"),
                "device": LaunchConfiguration("device"),
                "scan_topic": LaunchConfiguration("scan_topic"),
                "cmd_vel_topic": LaunchConfiguration("cmd_vel_topic"),
                "max_vx": LaunchConfiguration("max_vx"),
                "max_omega": LaunchConfiguration("max_omega"),
                "use_sim_time": True,
            }],
        ),
    ])
