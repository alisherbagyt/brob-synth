"""Phase-6 sim.launch.py (MASTER_PLAN section 12).

Brings up:
    1. Gazebo Classic with worlds/urban_arena.world
    2. robot_state_publisher with the chosen URDF (twip OR twip_stabilized)
    3. spawn_entity that places the robot at a chosen pose
    4. (optional) the brob_policy/policy_node, fed by a checkpoint argument
    5. (optional) the brob_control/balance_node when robot=twip (full physics)

The LiDAR FOV in the URDF is filled in from configs/data.yaml at launch time.
This guarantees the deployed Gazebo LiDAR matches the trained range-image
projection (MASTER_PLAN section 12.1, R-D4 mitigation).

Usage:
    ros2 launch brob_robot sim.launch.py                            # stabilized + no policy
    ros2 launch brob_robot sim.launch.py robot:=twip_stabilized     # explicit
    ros2 launch brob_robot sim.launch.py policy_ckpt:=runs/policy_real_plus_synth_seed0/best.pth
    ros2 launch brob_robot sim.launch.py robot:=twip headless:=true
"""

from __future__ import annotations

import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch_ros.parameter_descriptions import ParameterValue
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (
    Command,
    LaunchConfiguration,
    PathJoinSubstitution,
    TextSubstitution,
)
from launch_ros.actions import Node


# ---------------------------------------------------------------------------
# FOV resolution from configs/data.yaml -> launch-time xacro arg
# ---------------------------------------------------------------------------
def _project_root() -> str:
    """Best-effort lookup of the diploma repo root from a few common locations."""
    env = os.environ.get("BROB_REPO_ROOT")
    if env and os.path.isdir(env):
        return env
    # When running from a typical WSL workflow the repo lives at /mnt/c/dev/brob-synth.
    cwd = os.getcwd()
    for cand in (cwd, os.path.dirname(cwd), "/mnt/c/dev/brob-synth"):
        if os.path.isfile(os.path.join(cand, "configs", "data.yaml")):
            return cand
    # Fallback: walk up from this file (.../share/brob_robot/launch/sim.launch.py)
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "..", "..", "..", "..", "..", ".."))


def _read_fov(repo_root: str) -> dict[str, float]:
    cfg_path = os.path.join(repo_root, "configs", "data.yaml")
    defaults = {"fov_up_deg": 16.0, "fov_down_deg": -16.0,
                "lidar_h": 64, "lidar_w": 1024,
                "lidar_min_range": 0.1, "lidar_max_range": 50.0}
    if not os.path.isfile(cfg_path):
        return defaults
    with open(cfg_path, "r") as f:
        raw = yaml.safe_load(f) or {}
    return {
        "fov_up_deg":      float(raw.get("fov_up_deg",  defaults["fov_up_deg"])),
        "fov_down_deg":    float(raw.get("fov_down_deg", defaults["fov_down_deg"])),
        "lidar_h":         int(raw.get("H", defaults["lidar_h"])),
        "lidar_w":         int(raw.get("W", defaults["lidar_w"])),
        "lidar_min_range": float(raw.get("min_range", defaults["lidar_min_range"])),
        "lidar_max_range": float(raw.get("max_range", defaults["lidar_max_range"])),
    }


# ---------------------------------------------------------------------------
# Launch description
# ---------------------------------------------------------------------------
def _launch_setup(context, *args, **kwargs):
    pkg_share = get_package_share_directory("brob_robot")
    gazebo_share = get_package_share_directory("gazebo_ros")

    robot       = LaunchConfiguration("robot").perform(context)
    policy_ckpt = LaunchConfiguration("policy_ckpt").perform(context)
    headless    = LaunchConfiguration("headless").perform(context).lower() in ("true", "1", "yes")
    spawn_x     = LaunchConfiguration("spawn_x").perform(context)
    spawn_y     = LaunchConfiguration("spawn_y").perform(context)
    spawn_yaw   = LaunchConfiguration("spawn_yaw").perform(context)
    use_balance = LaunchConfiguration("use_balance").perform(context).lower() in ("true", "1", "yes")
    rate_hz        = LaunchConfiguration("policy_rate_hz").perform(context)
    sim_lidar_h    = int(LaunchConfiguration("sim_lidar_h").perform(context))
    sim_lidar_w    = int(LaunchConfiguration("sim_lidar_w").perform(context))

    if robot not in ("twip", "twip_stabilized"):
        raise RuntimeError(f"unknown robot variant {robot!r}; expected twip|twip_stabilized")

    repo_root = _project_root()
    fov = _read_fov(repo_root)

    urdf_xacro = os.path.join(pkg_share, "urdf", f"{robot}.xacro")
    if not os.path.isfile(urdf_xacro):
        raise FileNotFoundError(f"urdf xacro missing: {urdf_xacro}")

    xacro_args = [
        "xacro",
        urdf_xacro,
        f"fov_up_deg:={fov['fov_up_deg']}",
        f"fov_down_deg:={fov['fov_down_deg']}",
        f"lidar_h:={sim_lidar_h}",
        f"lidar_w:={sim_lidar_w}",
        f"lidar_min_range:={fov['lidar_min_range']}",
        f"lidar_max_range:={fov['lidar_max_range']}",
    ]

    # Use join() to ensure spaces are placed between every argument
    robot_description = Command(" ".join(xacro_args))

    world_path = os.path.join(pkg_share, "worlds", "urban_arena.world")

    # Gazebo Classic gzserver/gzclient via the gazebo_ros launch wrapper.
    gz_server = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_share, "launch", "gzserver.launch.py")
        ),
        launch_arguments={"world": world_path, "verbose": "true"}.items(),
    )
    gz_client = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_share, "launch", "gzclient.launch.py")
        ),
        condition=IfCondition(TextSubstitution(text=str(not headless).lower())),
    )

    rsp_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[{
            "robot_description": ParameterValue(robot_description, value_type=str),
            "use_sim_time": True,
        }],
    )

    spawn_node = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        name="spawn_entity",
        output="screen",
        arguments=[
            "-topic", "robot_description",
            "-entity", "brob_twip",
            "-x", str(spawn_x), "-y", str(spawn_y), "-Y", str(spawn_yaw),
            "-z", "0.001",
            "-timeout", "120",
        ],
    )

    # Optional balance node: ONLY used with the full-physics robot.
    balance_yaml = os.path.join(pkg_share, "config", "balance_pid.yaml")
    balance_node = Node(
        package="brob_control",
        executable="balance_node",
        name="balance_node",
        output="screen",
        parameters=[balance_yaml, {"use_sim_time": True}],
        condition=IfCondition(
            TextSubstitution(text=str(use_balance and robot == "twip").lower())
        ),
    )

    # Optional policy node: only if a ckpt was provided.
    policy_node = Node(
        package="brob_policy",
        executable="policy_node",
        name="policy_node",
        output="screen",
        parameters=[{
            "ckpt_path": policy_ckpt,
            "arch": LaunchConfiguration("arch"),
            "device": LaunchConfiguration("policy_device"),
            "max_vx": LaunchConfiguration("max_vx"),
            "max_omega": LaunchConfiguration("max_omega"),
            "use_sim_time": True,
            "scan_topic": "scan",
            "cmd_vel_topic": LaunchConfiguration("policy_cmd_vel_topic"),
        }],
        condition=IfCondition(
            TextSubstitution(text=str(bool(policy_ckpt)).lower())
        ),
    )

    return [gz_server, gz_client, rsp_node, spawn_node, balance_node, policy_node]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot",            default_value="twip_stabilized",
                              description="twip | twip_stabilized"),
        DeclareLaunchArgument("policy_ckpt",      default_value="",
                              description="Phase-5 best.pth path; empty -> no policy node"),
        DeclareLaunchArgument("arch",             default_value="small_cnn",
                              description="Policy architecture name for ckpt load"),
        DeclareLaunchArgument("policy_device",    default_value="auto"),
        DeclareLaunchArgument("policy_rate_hz",   default_value="10.0"),
        DeclareLaunchArgument("policy_cmd_vel_topic", default_value="cmd_vel",
                              description="Twist topic the policy publishes; default 'cmd_vel' so the diff-drive plugin moves the robot"),
        DeclareLaunchArgument("max_vx",           default_value="3.0"),
        DeclareLaunchArgument("max_omega",        default_value="1.5"),
        DeclareLaunchArgument("headless",         default_value="false"),
        DeclareLaunchArgument("spawn_x",          default_value="0.0"),
        DeclareLaunchArgument("spawn_y",          default_value="0.0"),
        DeclareLaunchArgument("spawn_yaw",        default_value="0.0"),
        DeclareLaunchArgument("use_balance",      default_value="false",
                              description="If robot=twip, also start brob_control/balance_node"),
        DeclareLaunchArgument("sim_lidar_h",     default_value="16",
                              description="Vertical ray count for Gazebo sim (CPU casting; independent of policy projection H=64)"),
        DeclareLaunchArgument("sim_lidar_w",     default_value="512",
                              description="Horizontal ray count for Gazebo sim (CPU casting; independent of policy projection W=1024)"),
        OpaqueFunction(function=_launch_setup),
    ])
