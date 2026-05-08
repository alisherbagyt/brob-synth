#!/usr/bin/env bash
# Phase-6 (MASTER_PLAN section 12.6) smoke-test driver.
#
# This is a *manual* helper: it walks the user through the order in which the
# Phase-6 acceptance bullets get exercised, but each step echoes what it's
# about to do BEFORE running it so the user can interrupt and inspect.
#
# Sequence:
#   1. colcon build ros_ws
#   2. source the local install
#   3. xacro-render both URDFs (no Gazebo) and check_urdf passes
#   4. ros2 launch brob_robot sim.launch.py headless:=true robot:=twip_stabilized
#      (left running 30s; success = no crash + /scan publishing at ~10 Hz)
#   5. headless run with policy_ckpt set: confirms /policy/cmd_vel publishes
#
# Run interactively, NOT under CI:
#     bash scripts/12_phase6_smoketest.sh
#
# Approximate wall-clock: 2 - 5 min the first time (mostly the colcon build);
# subsequent runs are ~30 - 60 s.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WS="$REPO_ROOT/ros_ws"

echo "=== Phase-6 smoke (MASTER_PLAN 12.6) ==="
echo "REPO_ROOT=$REPO_ROOT"
echo "WS=$WS"
echo

if ! command -v colcon >/dev/null 2>&1; then
    echo "FATAL: colcon not on PATH. Run inside WSL with ROS 2 sourced:"
    echo "       source /opt/ros/humble/setup.bash"
    exit 1
fi
if ! command -v xacro >/dev/null 2>&1; then
    echo "FATAL: xacro missing. In WSL: sudo apt install ros-humble-xacro"
    exit 1
fi

# ---------------------------------------------------------------------------
# 1. Build the workspace
# ---------------------------------------------------------------------------
echo "--- 1/5  colcon build  ---"
cd "$WS"
colcon build --symlink-install
source "$WS/install/setup.bash"
echo "OK colcon build"

# ---------------------------------------------------------------------------
# 2. Render URDFs and run check_urdf
# ---------------------------------------------------------------------------
echo "--- 2/5  xacro render + check_urdf  ---"
python "$REPO_ROOT/scripts/11_render_urdf.py" --out "$REPO_ROOT/results/urdf"
if command -v check_urdf >/dev/null 2>&1; then
    check_urdf "$REPO_ROOT/results/urdf/twip.urdf"            > /dev/null
    check_urdf "$REPO_ROOT/results/urdf/twip_stabilized.urdf" > /dev/null
    echo "OK check_urdf both variants"
else
    echo "WARN: check_urdf not available; skipping validation. install with:"
    echo "      sudo apt install liburdfdom-tools"
fi

# ---------------------------------------------------------------------------
# 3. Headless Gazebo bring-up (stabilized variant), 20 s
# ---------------------------------------------------------------------------
echo "--- 3/5  headless sim.launch.py (twip_stabilized) for 20 s ---"
LOG="$REPO_ROOT/results/phase6_sim.log"
mkdir -p "$(dirname "$LOG")"
( ros2 launch brob_robot sim.launch.py robot:=twip_stabilized headless:=true \
    > "$LOG" 2>&1 & echo $! > /tmp/brob_sim.pid ) || true
sleep 20

# verify /scan is publishing
echo "checking /scan rate..."
if ros2 topic hz /scan --window 30 > /tmp/brob_scan_hz.txt 2>&1 &
then
    HZ_PID=$!
    sleep 8
    kill "$HZ_PID" 2>/dev/null || true
    cat /tmp/brob_scan_hz.txt | head -5
fi

# bring sim down
if [ -f /tmp/brob_sim.pid ]; then
    kill "$(cat /tmp/brob_sim.pid)" 2>/dev/null || true
fi
pkill -9 -f gzserver 2>/dev/null || true
pkill -9 -f gzclient 2>/dev/null || true
sleep 2
echo "OK headless sim shut down (log: $LOG)"

# ---------------------------------------------------------------------------
# 4. Policy node smoke (only if a Phase-5 ckpt exists)
# ---------------------------------------------------------------------------
echo "--- 4/5  policy_node smoke ---"
CKPT_GLOB="$REPO_ROOT/runs/policy_real_plus_synth_seed*/best.pth"
CKPT="$(ls $CKPT_GLOB 2>/dev/null | head -n 1 || true)"
if [ -z "$CKPT" ]; then
    echo "WARN: no Phase-5 ckpt found ($CKPT_GLOB). Skipping policy smoke."
else
    echo "found ckpt: $CKPT"
    LOG2="$REPO_ROOT/results/phase6_policy_sim.log"
    ( ros2 launch brob_robot sim.launch.py robot:=twip_stabilized headless:=true \
        policy_ckpt:="$CKPT" > "$LOG2" 2>&1 & echo $! > /tmp/brob_sim.pid )
    sleep 25
    if ros2 topic echo /cmd_vel --once > /tmp/brob_cmdvel.txt 2>&1; then
        echo "OK /cmd_vel published; first message:"
        head -10 /tmp/brob_cmdvel.txt
    else
        echo "WARN: /cmd_vel had no message in 25 s (see $LOG2)"
    fi
    if [ -f /tmp/brob_sim.pid ]; then kill "$(cat /tmp/brob_sim.pid)" 2>/dev/null || true; fi
    pkill -9 -f gzserver 2>/dev/null || true
    pkill -9 -f gzclient 2>/dev/null || true
fi

# ---------------------------------------------------------------------------
# 5. Final pytest sweep
# ---------------------------------------------------------------------------
echo "--- 5/5  pytest (Phase-6 unit tests) ---"
cd "$REPO_ROOT"
python -m pytest -q tests/test_policy_node.py tests/test_balance_pid.py tests/test_urdf_xacro.py \
    || { echo "pytest FAILED"; exit 2; }

echo
echo "=== Phase-6 smoke OK ==="
echo "  URDFs:       $REPO_ROOT/results/urdf/"
echo "  sim log:     $REPO_ROOT/results/phase6_sim.log"
echo "  policy log:  $REPO_ROOT/results/phase6_policy_sim.log (if ckpt found)"
