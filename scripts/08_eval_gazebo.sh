#!/usr/bin/env bash
# Phase-7 Tier-3 driver wrapper (MASTER_PLAN section 13 / cheat-sheet section 17).
#
# Sources ROS 2 Humble + the colcon workspace, then invokes the Python driver
# scripts/13_eval_gazebo.py with arguments forwarded verbatim. Run inside WSL.
#
# Usage:
#     bash scripts/08_eval_gazebo.sh                  # full 270-episode sweep
#     bash scripts/08_eval_gazebo.sh --resume         # skip rows already in CSV
#     bash scripts/08_eval_gazebo.sh --policies real --seeds 0 --max-episodes 3
#     bash scripts/08_eval_gazebo.sh --dry-run        # build plan + exit
#
# Notes:
#   - Sourcing /opt/ros/humble/setup.bash is idempotent.
#   - The colcon install (ros_ws/install/setup.bash) is required so that
#     `ros2 launch brob_robot sim.launch.py` resolves. Run `colcon build` in
#     ros_ws/ once after every URDF/launch change (see Phase-6 smoketest).
#   - The script does NOT activate the brob venv; it expects the WSL .bashrc
#     conda/venv activation has already done that. If torch isn't on PATH,
#     activate the env manually first.
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WS="$REPO_ROOT/ros_ws"

echo "=== Phase-7 Tier-3 driver (MASTER_PLAN section 13) ==="
echo "REPO_ROOT=$REPO_ROOT"

# 1. ROS 2 environment
if [ -z "${ROS_DISTRO:-}" ]; then
    if [ -f /opt/ros/humble/setup.bash ]; then
        # shellcheck disable=SC1091
        source /opt/ros/humble/setup.bash
    else
        echo "FATAL: /opt/ros/humble/setup.bash not found." >&2
        echo "       Phase-7 must run inside WSL with ROS 2 Humble installed." >&2
        exit 1
    fi
fi

# 2. Colcon workspace overlay
if [ -f "$WS/install/setup.bash" ]; then
    # shellcheck disable=SC1091
    source "$WS/install/setup.bash"
else
    echo "FATAL: $WS/install/setup.bash not found. Build the workspace first:" >&2
    echo "       cd ros_ws && colcon build --symlink-install" >&2
    exit 1
fi

# 3. Sanity-check the Python imports BEFORE launching gzserver -- bailing out
#    here is much cheaper than crashing after a 15 s Gazebo bring-up.
echo "[chk] sanity-check imports ..."
python - <<'PY'
import importlib, sys
mods = ["brob.eval.episode_runner", "brob.eval.tier3", "brob.ros.policy_node",
        "rclpy", "gazebo_msgs.srv"]
bad = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append((m, repr(e)))
if bad:
    for m, e in bad:
        print(f"  FAIL {m}: {e}", file=sys.stderr)
    sys.exit(1)
print("  OK", " ".join(mods))
PY

# 4. Forward all CLI args to the Python driver.
echo "[run] python scripts/13_eval_gazebo.py $*"
exec python "$REPO_ROOT/scripts/13_eval_gazebo.py" "$@"
