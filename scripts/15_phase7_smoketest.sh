#!/usr/bin/env bash
# Phase-7 smoke-test (MASTER_PLAN section 13).
#
# Verifies that the Tier-3 driver pipeline runs end-to-end on a small subset
# (1 policy x 1 seed x 2 episodes) before launching the full 270-episode
# sweep. This catches integration failures (ROS topics, Gazebo bring-up,
# /set_entity_state, ckpt loading) without burning the ~3 hr full-sweep
# wall-clock.
#
# Sequence:
#   1. pytest the pure-Python core (Phase-7 tests, fast)
#   2. dry-run the driver to validate plan generation + ckpt discovery
#   3. real run: 1 policy x 1 seed x 2 episodes (~2.5 min wall-clock)
#   4. metrics script: render the figures + summary CSVs
#
# Approximate wall-clock: 3 - 6 min.
#
# Usage:
#     bash scripts/15_phase7_smoketest.sh
#     bash scripts/15_phase7_smoketest.sh --policy real_plus_synth --seed 0
set -eo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WS="$REPO_ROOT/ros_ws"

POLICY="${POLICY:-real_plus_synth}"
SEED="${SEED:-0}"
N_EP="${N_EP:-2}"
SMOKE_CSV="${SMOKE_CSV:-$REPO_ROOT/results/tier3_smoketest.csv}"

# Parse optional --policy / --seed / --n-ep overrides.
while [ $# -gt 0 ]; do
    case "$1" in
        --policy) POLICY="$2"; shift 2;;
        --seed)   SEED="$2";   shift 2;;
        --n-ep)   N_EP="$2";   shift 2;;
        --csv)    SMOKE_CSV="$2"; shift 2;;
        -h|--help)
            grep -E '^# ' "$0" | sed -E 's/^# ?//'; exit 0;;
        *)
            echo "unknown arg: $1" >&2; exit 2;;
    esac
done

echo "=== Phase-7 smoke (MASTER_PLAN section 13) ==="
echo "REPO_ROOT=$REPO_ROOT"
echo "policy=$POLICY  seed=$SEED  n_ep=$N_EP  csv=$SMOKE_CSV"
echo

# ---------------------------------------------------------------------------
# 1. Pure-Python unit tests (catches regressions early; ~10 s)
# ---------------------------------------------------------------------------
echo "--- 1/4  pytest Phase-7 unit tests  ---"
cd "$REPO_ROOT"
python -m pytest -q \
    tests/test_tier3_runner.py \
    tests/test_tier3_metrics.py \
    tests/test_phase7_metrics_script.py
echo "OK pytest"
echo

# ---------------------------------------------------------------------------
# 2. ROS environment + colcon overlay
# ---------------------------------------------------------------------------
if [ -z "${ROS_DISTRO:-}" ]; then
    if [ -f /opt/ros/humble/setup.bash ]; then
        # shellcheck disable=SC1091
        source /opt/ros/humble/setup.bash
    else
        echo "WARN: /opt/ros/humble/setup.bash not found. Skipping ROS smoke." >&2
        echo "       The pure-Python tests above already passed -- you can run"
        echo "       Phase-7 in WSL with ROS installed when ready."
        exit 0
    fi
fi
if [ -f "$WS/install/setup.bash" ]; then
    # shellcheck disable=SC1091
    source "$WS/install/setup.bash"
else
    echo "WARN: $WS/install/setup.bash not found. Run:" >&2
    echo "       cd ros_ws && colcon build --symlink-install" >&2
    exit 0
fi

# ---------------------------------------------------------------------------
# 3. Driver dry-run (no Gazebo)
# ---------------------------------------------------------------------------
echo "--- 2/4  driver dry-run ---"
python "$REPO_ROOT/scripts/13_eval_gazebo.py" --dry-run \
    --policies "$POLICY" --seeds "$SEED" --episodes-per-seed "$N_EP" \
    | tee /tmp/brob_phase7_dryrun.log
grep -q "total=$N_EP" /tmp/brob_phase7_dryrun.log || {
    echo "FAIL: dry-run plan size mismatch" >&2; exit 2;
}
echo "OK dry-run"
echo

# ---------------------------------------------------------------------------
# 4. Real Gazebo run (small)
# ---------------------------------------------------------------------------
echo "--- 3/4  Gazebo smoke ($N_EP episodes) ---"
# Wipe any previous smoke CSV so we can verify all rows are fresh.
rm -f "$SMOKE_CSV"
python "$REPO_ROOT/scripts/13_eval_gazebo.py" \
    --policies "$POLICY" --seeds "$SEED" \
    --episodes-per-seed "$N_EP" \
    --max-episodes "$N_EP" \
    --csv "$SMOKE_CSV" \
    --launch-wait-seconds 15 \
    --settle-seconds 1.5 \
    --inter-episode-seconds 0.5

# Verify CSV has the expected number of rows.
if [ ! -f "$SMOKE_CSV" ]; then
    echo "FAIL: $SMOKE_CSV not written" >&2; exit 2
fi
ROWS="$(($(wc -l < "$SMOKE_CSV") - 1))"
if [ "$ROWS" -lt "$N_EP" ]; then
    echo "FAIL: $SMOKE_CSV has $ROWS rows, expected >= $N_EP" >&2
    echo "----- CSV head -----"
    head -20 "$SMOKE_CSV"
    exit 2
fi
echo "OK $ROWS episode rows written"
echo

# ---------------------------------------------------------------------------
# 5. Metrics rendering
# ---------------------------------------------------------------------------
echo "--- 4/4  metrics + figures (allow-partial) ---"
python "$REPO_ROOT/scripts/14_phase7_metrics.py" \
    --csv "$SMOKE_CSV" \
    --results-dir "$REPO_ROOT/results" \
    --figures-dir "$REPO_ROOT/results/figures" \
    --bootstrap-iters 200 \
    --allow-partial

echo
echo "=== Phase-7 smoke OK ==="
echo "  CSV:       $SMOKE_CSV"
echo "  Summary:   $REPO_ROOT/results/tier3_summary.csv"
echo "  Figures:   $REPO_ROOT/results/figures/phase7_*.png"
echo
echo "To launch the full 270-episode sweep:"
echo "  bash $REPO_ROOT/scripts/08_eval_gazebo.sh"
echo "Resumable; rerun with --resume to skip rows already in the CSV."
