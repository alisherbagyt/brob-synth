# Phase 6 — TWIP robot, virtual stabilizer, Gazebo arena: build / run / validate guide

> Phase-6 deliverable for `brob-synth`. Operator's manual for the code in
> `ros_ws/src/{brob_robot, brob_control, brob_policy}`,
> `src/brob/ros/policy_node.py`, and the helper scripts
> `scripts/11_render_urdf.py` + `scripts/12_phase6_smoketest.sh`.
>
> Read MASTER_PLAN section 12 first. This document tells you *how* to run
> what that section *specifies*. PHASE5_GUIDE.md is the prerequisite —
> Phase 6 consumes the `runs/policy_*_seed*/best.pth` checkpoints written
> there.

---

## 1. What was built (this PR)

| Area | File | What it does |
|---|---|---|
| ROS workspace | `ros_ws/src/brob_robot/` | TWIP description (URDF/xacro), urban arena world, sim launch — ament_python. |
| ROS workspace | `ros_ws/src/brob_control/` | Cascaded-PID balance node + offline-testable PID library. |
| ROS workspace | `ros_ws/src/brob_policy/` | rclpy entry point that boots the steering-policy node implemented in `brob.ros.policy_node`. |
| TWIP description | `ros_ws/src/brob_robot/urdf/common.xacro` | Body 0.30×0.10×0.05 m / 1.5 kg, two wheels r=0.05 / 0.2 kg, IMU above axle, LiDAR mast at 0.30 m. LiDAR is 64×1024 ray sensor publishing **PointCloud2** on `/scan`; vertical FOV is xacro args `fov_up_deg` / `fov_down_deg`. |
| TWIP description | `urdf/twip.xacro` | Full-physics variant + `libgazebo_ros_diff_drive.so` plugin. Falls over without the balance node. |
| TWIP description | `urdf/twip_stabilized.xacro` | Virtual-stabilizer variant + `libgazebo_ros_planar_move.so`. **Primary robot for the headline diploma episodes (D5=B).** |
| Arena | `worlds/urban_arena.world` | 20×20 m floor, perimeter walls, 8 box buildings (1×2×3 m), 6 cylinder posts (r=0.3, h=2). |
| Spawn poses | `config/spawn_poses.yaml` | 30 deterministic poses for the 270-episode driver in Phase 7. |
| Balance | `brob_control/pid.py` | `PID` + `CascadedTWIPBalanceController` — pure Python, ROS-free. |
| Balance | `brob_control/balance_node.py` | rclpy wrapper; reads gains from `config/balance_pid.yaml`. |
| Balance | `config/balance_pid.yaml` | Cascaded gains (outer P+I, inner PID, yaw P+I). |
| Policy node | `src/brob/ros/policy_node.py` | Subscribes `/scan` (PointCloud2), projects to (1,64,1024) via `brob.data.projection`, runs Phase-5 ckpt, publishes `/cmd_vel` (default) or `/policy/cmd_vel`. Numeric helpers are ROS-free for testing. |
| Launch | `brob_robot/launch/sim.launch.py` | One-shot: Gazebo + urdf + spawn + (optional) policy + (optional) balance. Reads FOV from `configs/data.yaml`. |
| Launch | `brob_policy/launch/policy.launch.py` | Standalone policy node, useful when swapping ckpts mid-evaluation. |
| Helper | `scripts/11_render_urdf.py` | Renders both xacros to flat URDFs for inspection / `check_urdf`. |
| Smoke | `scripts/12_phase6_smoketest.sh` | End-to-end smoke on WSL: build, render, headless sim, ckpt load, pytest. |
| Tests | `tests/test_policy_node.py` | 11 tests: cloud→tensor parity vs `RangeImageDataset`, ckpt loaders, end-to-end inference on synthetic clouds. |
| Tests | `tests/test_balance_pid.py` | 11 tests: PID convergence + anti-windup + clamps + cascaded sign correctness. |
| Tests | `tests/test_urdf_xacro.py` | 8 parametrized tests: xacro parses, FOV matches `configs/data.yaml`, link names, plugin choice per variant, PointCloud2 output. SKIP when xacro is unavailable (Windows-only). |

The Phase-6 components are **strictly orthogonal to Phases 0–5**. The diploma
package's eval / train code didn't change; this phase only adds:

```
src/brob/ros/                         (new sub-package; ROS-free helpers)
ros_ws/src/{brob_robot,brob_control,brob_policy}/   (new ROS workspace)
scripts/11_render_urdf.py             (new helper)
scripts/12_phase6_smoketest.sh        (new helper)
tests/test_policy_node.py             (new, 11 tests)
tests/test_balance_pid.py             (new, 11 tests)
tests/test_urdf_xacro.py              (new, 8 tests; skipped if no xacro)
```

`pytest` count: **90 (Phase-5) + 30 = 120 passing**. None of the existing
Phase-1/2/3/4/5 tests changed.

---

## 2. Pre-flight checks (in WSL Ubuntu 22.04)

You need ROS 2 Humble + Gazebo Classic 11 + xacro + the brob venv. The
`scripts/00_setup_check.sh` from Phase 0 already validates the ROS stack;
re-run it if anything has changed.

```bash
# 1. Open WSL, source ROS, activate brob venv.
source /opt/ros/humble/setup.bash
source /home/ash/venvs/brob/bin/activate
cd /mnt/c/dev/brob-synth

# 2. ROS 2 + xacro must be on PATH.
which xacro                                 # /opt/ros/humble/bin/xacro
ros2 doctor --report | head -5

# 3. Phase-5 best.pth checkpoints exist (consumed in step 6 below).
ls runs/policy_real_plus_synth_seed*/best.pth
ls runs/policy_real_seed*/best.pth
ls runs/policy_synth_seed*/best.pth

# 4. Pytest still green: 120 passed (90 from earlier phases + 30 new).
python -m pytest -q
```

If any of those four fails, fix it first — Phase 6 stands on top of Phases
0–5.

---

## 3. Build the ROS workspace

```bash
cd /mnt/c/dev/brob-synth/ros_ws
colcon build --symlink-install
source install/setup.bash
```

What you should see:

```
Starting >>> brob_control
Starting >>> brob_policy
Starting >>> brob_robot
Finished <<< brob_control [3.1s]
Finished <<< brob_policy  [3.2s]
Finished <<< brob_robot   [3.4s]

Summary: 3 packages finished [...]
```

`--symlink-install` means the launch files / URDFs / configs are symlinked
back to the source tree, so editing a file in PyCharm takes effect on the
next `ros2 launch` without re-building.

`source install/setup.bash` makes `ros2 run brob_control balance_node`,
`ros2 run brob_policy policy_node`, and `ros2 launch brob_robot
sim.launch.py` available. It also resolves `$(find brob_robot)` queries
inside any future xacro that imports the package by name (currently the
URDFs use a relative `<xacro:include filename="common.xacro"/>` so building
isn't strictly required for `xacro` to render them — but it IS required for
launch).

Tip: append the two `source` lines to your `~/.bashrc` (Phase 0 §6.1.7
already added the ROS one) so a fresh terminal is ready to go.

---

## 4. Render and inspect the URDFs (no Gazebo yet)

```bash
python scripts/11_render_urdf.py --out results/urdf
ls results/urdf/                               # twip.urdf, twip_stabilized.urdf
check_urdf results/urdf/twip.urdf              # liburdfdom-tools; should print a pretty tree
check_urdf results/urdf/twip_stabilized.urdf
```

The script reads `configs/data.yaml` and substitutes `fov_up_deg`,
`fov_down_deg`, `H`, `W`, `min_range`, `max_range` into the xacro. The two
`.urdf` files are NOT committed — they're regenerated on demand.

Headline assertion (enforced in `tests/test_urdf_xacro.py`): the rendered
LiDAR `<vertical>` `<min_angle>` and `<max_angle>` match
`fov_down_deg / fov_up_deg` from `configs/data.yaml`, and
`<horizontal><samples>` / `<vertical><samples>` match `W` / `H`. **This is
how Phase 6 eliminates the train/deploy preprocessing mismatch by
construction** (MASTER_PLAN R-D4).

---

## 5. Bring up Gazebo with the stabilized TWIP

The default `sim.launch.py` brings up the **virtual-stabilizer** variant —
the result-bearing robot for the diploma's Tier-3 episodes (MASTER_PLAN D5=B).

```bash
ros2 launch brob_robot sim.launch.py
# Equivalent to:
# ros2 launch brob_robot sim.launch.py robot:=twip_stabilized headless:=false
```

Expected: Gazebo client opens with the urban arena, the TWIP spawned at the
origin facing +X. From a second terminal (with the same env sourced):

```bash
ros2 topic list                            # /scan, /imu, /odom, /clock, /tf, ...
ros2 topic hz /scan                        # ~10 Hz
ros2 topic hz /odom                        # ~50 Hz
```

Manual teleop test (publish a single Twist):

```bash
ros2 topic pub --once /cmd_vel geometry_msgs/Twist '{linear: {x: 0.5}, angular: {z: 0.3}}'
```

The robot should arc forward-left and you should see `/odom.twist.linear.x`
match. With the stabilized URDF the robot will NEVER fall, regardless of
acceleration.

To run **headless** (no GUI, e.g. for the Phase-7 episode driver):

```bash
ros2 launch brob_robot sim.launch.py headless:=true
```

To run **the full-physics TWIP** with the cascaded-PID balance node:

```bash
ros2 launch brob_robot sim.launch.py robot:=twip use_balance:=true
```

The balance node will start under `/balance_node` reading
`brob_robot/config/balance_pid.yaml`. Because we're operating on
torque-style wheel commands and Gazebo's diff-drive plugin actually wants a
Twist on `/cmd_vel`, the headline experiments stay on
`twip_stabilized` — this mode is the diploma's **stretch goal**
(MASTER_PLAN section 12.3, fallback ladder step 3).

---

## 6. Drive the robot with a Phase-5 policy

Pick a checkpoint (lowest Tier-1 B_rare loss is the canonical one — see
`results/phase5_acceptance.json`). For the smoke test below we pick seed 0
of `real_plus_synth`.

```bash
CKPT=$(ls runs/policy_real_plus_synth_seed*/best.pth | head -1)
echo "$CKPT"

ros2 launch brob_robot sim.launch.py \
    robot:=twip_stabilized \
    headless:=true \
    policy_ckpt:="$CKPT"
```

In a second terminal:

```bash
ros2 topic echo /cmd_vel --once             # geometry_msgs/Twist published by policy_node
ros2 topic hz   /cmd_vel                     # ~10 Hz (one Twist per /scan)
```

By default the policy publishes its Twist on `/cmd_vel` so the diff-drive /
planar-move plugin moves the robot. To watch the policy's raw output without
moving the robot, set `policy_cmd_vel_topic:=policy/cmd_vel` and bridge
manually:

```bash
ros2 launch brob_robot sim.launch.py \
    policy_ckpt:="$CKPT" policy_cmd_vel_topic:=policy/cmd_vel
ros2 topic echo /policy/cmd_vel --once
```

Acceptance for "manual test drive runs without crash for ≥ 30 s"
(MASTER_PLAN section 12.6) is satisfied if the robot drives for half a
minute in the urban arena without Gazebo throwing exceptions and without
`/cmd_vel` going silent.

Swap policies live (with Gazebo already running and started without a ckpt):

```bash
ros2 launch brob_policy policy.launch.py ckpt:=runs/policy_real_seed0/best.pth
```

The standalone launch publishes `/cmd_vel` by default; use
`cmd_vel_topic:=policy/cmd_vel` to keep it isolated from the actual drive
plugin.

---

## 7. Run the smoke test (one-shot validation)

`scripts/12_phase6_smoketest.sh` runs every step above end-to-end and writes
logs to `results/`. It expects WSL + ROS 2 + xacro + colcon. **Approximate
wall-clock: 2–5 minutes the first time (mostly the colcon build), 30–60 s
afterwards.**

```bash
bash scripts/12_phase6_smoketest.sh
```

What it does:

1. `colcon build --symlink-install` the workspace.
2. Render both URDFs and `check_urdf` them (skips check if liburdfdom-tools
   is missing).
3. `ros2 launch brob_robot sim.launch.py headless:=true` for 20 s; verify
   `/scan` is publishing.
4. If a `runs/policy_real_plus_synth_seed*/best.pth` exists, repeat with
   `policy_ckpt:=...` and verify `/cmd_vel` publishes a Twist within 25 s.
5. Run the Phase-6 unit tests:
   `pytest tests/test_policy_node.py tests/test_balance_pid.py tests/test_urdf_xacro.py`.

It writes:

```
results/urdf/twip.urdf
results/urdf/twip_stabilized.urdf
results/phase6_sim.log
results/phase6_policy_sim.log         (only if a ckpt was found)
```

The script always tries to clean Gazebo on exit (`pkill -9 gzserver
gzclient`); if it leaks a process you can clean manually:

```bash
pkill -9 -f gzserver; pkill -9 -f gzclient; pkill -9 -f ros2
```

---

## 8. Acceptance status (MASTER_PLAN section 12.6)

| Acceptance bullet | How it's satisfied |
|---|---|
| `colcon build --symlink-install` clean | step 3 of this guide / step 1 of the smoke test |
| `ros2 launch brob_robot sim.launch.py` opens Gazebo with TWIP-stabilized | step 5 of this guide |
| Robot teleop driving works | `ros2 topic pub /cmd_vel ...`, see step 5 |
| `/scan` publishes `PointCloud2` at 10 Hz with 64 × 1024 fields | LiDAR `<output_type>sensor_msgs/PointCloud2</output_type>` enforced by `tests/test_urdf_xacro.py::test_lidar_plugin_publishes_pointcloud2`; rate is set by `<update_rate>$(arg lidar_update_rate)</update_rate>`, default 10 Hz; field count by horizontal/vertical samples (1024 / 64) — also tested |
| LiDAR FOV in URDF matches `configs/data.yaml` | tested by `test_urdf_xacro.py::test_lidar_fov_matches_configs_data_yaml` |
| Policy node loads a checkpoint and publishes `/policy/cmd_vel` (or `/cmd_vel`) | step 6 of this guide; numerics tested by `test_policy_node.py::test_load_policy_for_inference_*` and `test_end_to_end_inference_on_synthetic_cloud` |
| Manual test drive with `policy_real` runs without crash for ≥ 30 s | smoke test (step 7) launches the sim with a ckpt; in step 6 you do the human visual confirm |

The numeric layer of the acceptance is fully under unit-test coverage (30
new tests, all passing). The Gazebo-runtime acceptance is the part you, the
operator, complete — the smoke script checks that the sim came up and
`/cmd_vel` is publishing, but eyeballing "drive doesn't crash for 30 s"
needs you in front of the GUI.

---

## 9. Troubleshooting

**`PackageNotFoundError: brob_robot`** during `xacro <path>` — you forgot to
`source ros_ws/install/setup.bash`. The URDFs use a relative
`<xacro:include filename="common.xacro"/>`, so xacro can render them WITHOUT
the package being installed; but `ros2 launch` resolves `$(find brob_robot)`
internally for the world path, which requires the install.

**Gazebo client (gzclient) hangs at black window** in WSLg — try
`headless:=true` first to confirm the server is fine, then set `LIBGL_ALWAYS_SOFTWARE=1`
before `gzclient`. If WSLg is the bottleneck, `vglrun` over X-forwarding is
the documented fallback in MASTER_PLAN R1.

**`ros2 topic hz /scan` stays silent** — usually the LiDAR plugin failed to
load. Check `gzserver` stderr for "library not found" and confirm
`gazebo-plugins` is installed:

```bash
sudo apt install -y ros-humble-gazebo-ros-pkgs ros-humble-gazebo-plugins
```

**`/cmd_vel` published by `policy_node` but the robot doesn't move** — the
diff-drive / planar-move plugin's `command_topic` defaults to `cmd_vel`
without a leading slash. Confirm the launch policy's `cmd_vel_topic`
parameter equals the plugin's `command_topic`. The default `sim.launch.py`
already aligns them.

**`policy_node` reports `load_state_dict notes: missing=[...]`** — Phase-5
saved a `model.state_dict()` whose keys were prefixed (e.g. `policy.stem...`).
The loader is `strict=False`; missing keys should be empty for a freshly
built `small_cnn`. If you see real misses, you probably loaded a `resnet18`
ckpt with `arch:=small_cnn`.

**Falling robot under `twip:=` (full physics)** — expected. Use
`twip_stabilized` (default) for the diploma's headline result. The full
TWIP is a stretch goal (MASTER_PLAN section 12.3, fallback step 3).

**`xacro` rejects the relative include** in some old releases — those treat
the include path as relative to CWD instead of the parent file. Workaround:
`cd ros_ws/src/brob_robot/urdf && xacro twip.xacro …`. The smoke script
runs `xacro` from the repo root, which works on Humble.

---

## 10. What Phase 7 will consume from Phase 6

Phase 7 (MASTER_PLAN section 13) is the 270-episode Tier-3 evaluation. It
will reuse, unchanged:

- `ros_ws/src/brob_robot/urdf/twip_stabilized.xacro` — primary robot.
- `ros_ws/src/brob_robot/worlds/urban_arena.world` — the fixed arena.
- `ros_ws/src/brob_robot/config/spawn_poses.yaml` — 30 deterministic poses
  per (seed, episode_idx).
- `ros_ws/src/brob_robot/launch/sim.launch.py` — invoked headlessly with
  one of the 9 ckpts and one of the 30 spawn poses.
- `src/brob/ros/policy_node.py` — drives the robot, no changes expected.

The only Phase-7 *additions* will be `scripts/13_eval_gazebo.sh` (or
`13_eval_gazebo.py` — the driver loop) and a per-episode CSV writer. None
of the Phase-6 code paths need to change.

---

## 11. Cheat-sheet (the operational sequence)

```bash
# end-to-end Phase 6 from a clean WSL session (assumes Phases 0-5 complete):
source /opt/ros/humble/setup.bash
source /home/ash/venvs/brob/bin/activate
cd /mnt/c/dev/brob-synth

# 1. build
cd ros_ws && colcon build --symlink-install && source install/setup.bash
cd ..

# 2. unit tests (90 + 30 = 120 passing)
python -m pytest -q

# 3. inspect URDFs
python scripts/11_render_urdf.py --out results/urdf
check_urdf results/urdf/twip_stabilized.urdf

# 4. interactive teleop drive
ros2 launch brob_robot sim.launch.py
# (in a second terminal)
ros2 topic pub --once /cmd_vel geometry_msgs/Twist '{linear: {x: 0.5}, angular: {z: 0.3}}'

# 5. headless drive with a Phase-5 policy
CKPT=$(ls runs/policy_real_plus_synth_seed*/best.pth | head -1)
ros2 launch brob_robot sim.launch.py headless:=true policy_ckpt:="$CKPT"
# (in a second terminal)
ros2 topic hz /cmd_vel

# 6. one-shot validation (the smoke script does 1+2+3+5 in one go)
bash scripts/12_phase6_smoketest.sh

# clean up Gazebo if anything leaked
pkill -9 gzserver gzclient ros2 2>/dev/null
```

---

## 12. Files added / changed in this PR

```
ros_ws/src/brob_robot/                                  (new package)
    package.xml, setup.py, setup.cfg, resource/brob_robot
    brob_robot/__init__.py
    urdf/{common,twip,twip_stabilized}.xacro
    worlds/urban_arena.world
    launch/sim.launch.py
    config/{spawn_poses,balance_pid}.yaml

ros_ws/src/brob_control/                                (new package)
    package.xml, setup.py, setup.cfg, resource/brob_control
    brob_control/__init__.py
    brob_control/pid.py                                  (PID + cascaded TWIP, ROS-free)
    brob_control/balance_node.py                         (rclpy wrapper)

ros_ws/src/brob_policy/                                 (new package)
    package.xml, setup.py, setup.cfg, resource/brob_policy
    brob_policy/__init__.py
    brob_policy/policy_node_entry.py                     (rclpy entry; defers to brob.ros)
    launch/policy.launch.py
    config/policy.yaml

src/brob/ros/                                           (new sub-package)
    __init__.py
    policy_node.py                                       (numeric helpers + main())

scripts/11_render_urdf.py                               (new)
scripts/12_phase6_smoketest.sh                          (new)

tests/test_policy_node.py                               (new, 11 tests)
tests/test_balance_pid.py                               (new, 11 tests)
tests/test_urdf_xacro.py                                (new, 8 tests; SKIP w/o xacro)

PHASE6_GUIDE.md                                         (this document)
```

Phase 7 (TWIP episode eval) consumes:
- `runs/policy_*_seed*/best.pth`         (Phase-5 product)
- `ros_ws/src/brob_robot/launch/sim.launch.py`
- `ros_ws/src/brob_robot/config/spawn_poses.yaml`
- `src/brob/ros/policy_node.py`
- `configs/data.yaml`                    (FOV + grid; same since Phase 1)
