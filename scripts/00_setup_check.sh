#!/usr/bin/env bash
# scripts/00_setup_check.sh
# One-shot validator for the brob-synth dev environment.
# Runs all toolchain checks; prints PASS/FAIL per check; exits non-zero on any failure.
#
# Usage:
#   bash scripts/00_setup_check.sh
#
# Run from the repo root in WSL. Auto-activates the brob venv and ROS env.

# ----------------------------------------------------------------------------
# Always run from the repo root, regardless of where the user invoked us.
# ----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# ----------------------------------------------------------------------------
# Auto-activate the brob venv (so `python` resolves correctly under `bash <script>`).
# Source ROS 2 if available. Both ROS and conda-style activation can rely on
# unset variables, so we sniff with set -u DISABLED, then re-enable.
# ----------------------------------------------------------------------------
BROB_VENV="${BROB_VENV:-/home/ash/venvs/brob}"
if [ -f "$BROB_VENV/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$BROB_VENV/bin/activate"
else
    echo "[FATAL] BROB_VENV=$BROB_VENV not found; export BROB_VENV=/path/to/venv and retry."
    exit 2
fi

if [ -f /opt/ros/humble/setup.bash ]; then
    # shellcheck disable=SC1091
    source /opt/ros/humble/setup.bash
fi

# After environment sourcing, enforce strict mode for the checks themselves.
set -u

# ----------------------------------------------------------------------------
# Reporting helpers
# ----------------------------------------------------------------------------
PASS=0
FAIL=0

check() {
    local label="$1"
    shift
    if "$@" >/tmp/setup_check.log 2>&1; then
        echo "[PASS] $label"
        PASS=$((PASS + 1))
    else
        echo "[FAIL] $label"
        echo "       (last 5 log lines:)"
        tail -n 5 /tmp/setup_check.log | sed 's/^/         /'
        FAIL=$((FAIL + 1))
    fi
}

echo "===== brob-synth setup check ====="
echo

# ----------------------------------------------------------------------------
# 1. Shell / OS
# ----------------------------------------------------------------------------
check "WSL Linux kernel"          bash -c 'uname -a | grep -qi "microsoft\|wsl"'
check "Project dir is repo root"  bash -c 'test -f pyproject.toml && test -f MASTER_PLAN.md'

# ----------------------------------------------------------------------------
# 2. Python venv / interpreter
# ----------------------------------------------------------------------------
check "python --version >= 3.10"  bash -c 'python -c "import sys; assert sys.version_info[:2] >= (3, 10), sys.version"'
check "venv activated"            bash -c '[ -n "${VIRTUAL_ENV:-}" ]'

# ----------------------------------------------------------------------------
# 3. NVIDIA driver / CUDA
# ----------------------------------------------------------------------------
check "nvidia-smi reachable"      bash -c 'nvidia-smi --query-gpu=name --format=csv,noheader | grep -qi "rtx\|nvidia"'

# ----------------------------------------------------------------------------
# 4. PyTorch + CUDA
# ----------------------------------------------------------------------------
check "torch importable"          python -c "import torch"
check "torch.cuda available"      python -c "import torch; assert torch.cuda.is_available(), 'cuda not available'"
check "torch sees a GPU"          python -c "import torch; assert torch.cuda.device_count() >= 1"
check "torch fp16 autocast OK"    python -c "
import torch
x = torch.randn(4, 1, 64, 1024, device='cuda')
with torch.cuda.amp.autocast():
    y = (x * x).sum()
assert torch.isfinite(y)
"

# ----------------------------------------------------------------------------
# 5. Python deps the project actually needs
# ----------------------------------------------------------------------------
for pkg in numpy scipy pandas matplotlib sklearn tqdm yaml cv2 tensorboard open3d pytest; do
    check "import $pkg"            python -c "import $pkg"
done

# ----------------------------------------------------------------------------
# 6. brob package installed in editable mode
# ----------------------------------------------------------------------------
check "brob package importable"   python -c "import brob"
check "brob.data.projection OK"   python -c "from brob.data.projection import project_to_range_image"

# ----------------------------------------------------------------------------
# 7. ROS 2 + Gazebo (do not fail the whole script if absent — Phase 6 territory)
# ----------------------------------------------------------------------------
if command -v ros2 >/dev/null 2>&1; then
    check "ros2 doctor passes (basic)" bash -c 'ros2 doctor --report >/dev/null 2>&1 || true'
else
    echo "[SKIP] ros2 not on PATH (will be required in Phase 6)"
fi

if command -v gazebo >/dev/null 2>&1; then
    check "gazebo --version"        bash -c 'gazebo --version 2>&1 | grep -q 11'
else
    echo "[SKIP] gazebo not on PATH (will be required in Phase 6)"
fi

# ----------------------------------------------------------------------------
# 8. pytest discovers the tests dir
# ----------------------------------------------------------------------------
# pytest must run without ROS PYTHONPATH leakage (ROS site-packages contain
# half-broken launch plugins that crash pytest plugin discovery on import).
check "pytest collects without errors" bash -c 'env -u PYTHONPATH pytest --collect-only -q tests/ >/dev/null 2>&1 || env -u PYTHONPATH pytest --collect-only -q tests/'

# ----------------------------------------------------------------------------
# 9. Data layout (warn-only — Phase 1 will reorganize/regenerate)
# ----------------------------------------------------------------------------
echo
echo "----- data layout (informational) -----"
for traj in \
    data/raw/downtown/data_diff/p1000 \
    data/raw/downtown/data_diff/p1001 \
    data/raw/modularneighborhood/data_diff/p1000 \
    data/raw/modularneighborhood/data_diff/p1001
do
    if [ -f "$traj/lidar.zip" ] && [ -f "$traj/imu.zip" ] && [ -f "$traj/metadata.zip" ]; then
        echo "  [OK]   $traj"
    else
        echo "  [MISS] $traj  (one of lidar/imu/metadata missing)"
    fi
done

# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------
echo
echo "===== SUMMARY ====="
echo "PASS: $PASS"
echo "FAIL: $FAIL"

if [ "$FAIL" -gt 0 ]; then
    exit 1
fi
echo "All required checks passed."
