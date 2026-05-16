"""Phase-7 Tier-3 driver — 270 Gazebo episodes (MASTER_PLAN section 13).

Design
------
Spawning a fresh Gazebo every episode is slow and crash-prone, so this driver
takes a different approach:

    1. Boot ONE Gazebo + URDF + world via `ros2 launch brob_robot sim.launch.py
       robot:=twip_stabilized headless:=true` in a subprocess. This launches
       the planar_move plugin (publishes /odom, consumes /cmd_vel) and the
       LiDAR plugin (publishes /scan).

    2. Load the policy directly INSIDE this driver as a torch module --
       NOT via a separate brob_policy/policy_node, so the in-process
       supervisor can swap checkpoints between episodes for free. The
       supervisor subscribes to /scan, runs the policy on CPU/GPU, publishes
       /cmd_vel itself.

    3. For each (policy, seed, episode_idx) plan from `brob.eval.tier3`:
         - swap the policy ckpt
         - teleport the robot via /gazebo/set_entity_state
         - teleport the 6 cylinder posts to their per-episode random poses
         - run the episode state machine until termination
         - append one row to results/tier3_episodes.csv

    4. Tear Gazebo down at the end.

This keeps the 270-episode run under ~3 hr wall-clock.

CLI
---
    python scripts/13_eval_gazebo.py                # full sweep, configs/eval.yaml
    python scripts/13_eval_gazebo.py --policies real real_plus_synth
    python scripts/13_eval_gazebo.py --seeds 0 --max-episodes 5
    python scripts/13_eval_gazebo.py --dry-run      # build plan, no Gazebo
    python scripts/13_eval_gazebo.py --resume       # skip rows already in CSV

ROS dependency
--------------
This script imports rclpy lazily inside `_run()`, so `--dry-run` and `--help`
work even outside the WSL ROS 2 environment.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import signal
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from brob.eval.episode_runner import EpisodeConfig, EpisodeState
from brob.eval.tier3 import (
    DEFAULT_OBSTACLE_POSITIONS,
    EpisodePlan,
    ObstacleRandomizer,
    SpawnPose,
    Tier3Plan,
    filter_pending,
    make_plan,
    tier3_row,
    tier3_row_keys,
)
from brob.ros.policy_node import (
    load_policy_for_inference,
    points_to_range_image_tensor,
    run_policy_step,
)
from brob.data.projection import load_projection_config


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------
def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _load_spawn_poses(path: str) -> list[SpawnPose]:
    raw = _load_yaml(path)
    return [SpawnPose.from_dict(d) for d in raw.get("spawn_poses", [])]


def _discover_ckpts(runs_dir: str, policies: list[str], seeds: list[int]) -> dict[tuple[str, int], str]:
    out: dict[tuple[str, int], str] = {}
    for pol in policies:
        for s in seeds:
            p = os.path.join(runs_dir, f"policy_{pol}_seed{s}", "best.pth")
            if os.path.exists(p):
                out[(pol, int(s))] = p
            else:
                print(f"[WARN] missing ckpt for {pol} seed={s}: {p}")
    return out


# ---------------------------------------------------------------------------
# Resume support
# ---------------------------------------------------------------------------
def _read_done_keys(csv_path: str) -> list[tuple[str, int, int]]:
    if not os.path.exists(csv_path):
        return []
    out: list[tuple[str, int, int]] = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                out.append((str(row["policy"]),
                            int(row["seed"]),
                            int(row["episode_idx"])))
            except (KeyError, ValueError):
                continue
    return out


def _append_csv(csv_path: str, row: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    keys = tier3_row_keys()
    file_existed = os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        if not file_existed:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in keys})
        f.flush()


# ---------------------------------------------------------------------------
# Subprocess: ros2 launch the simulation
# ---------------------------------------------------------------------------
class GazeboHandle:
    """Manages the lifetime of `ros2 launch brob_robot sim.launch.py`.

    Headless server with planar_move; no policy node (we run the policy
    in-process). The handle just owns the subprocess + log file.
    """
    def __init__(self, *, robot: str, sim_lidar_h: int, sim_lidar_w: int,
                 log_path: str):
        self.robot = robot
        self.sim_lidar_h = int(sim_lidar_h)
        self.sim_lidar_w = int(sim_lidar_w)
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        cmd = [
            "ros2", "launch", "brob_robot", "sim.launch.py",
            f"robot:={self.robot}",
            "headless:=true",
            f"sim_lidar_h:={self.sim_lidar_h}",
            f"sim_lidar_w:={self.sim_lidar_w}",
        ]
        print(f"[gz] launching: {' '.join(cmd)}")
        log = open(self.log_path, "wb")
        self.proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT,
            preexec_fn=os.setsid if os.name != "nt" else None,
        )

    def stop(self) -> None:
        if self.proc is None:
            return
        print(f"[gz] stopping (pid={self.proc.pid})")
        try:
            if os.name == "nt":
                self.proc.terminate()
            else:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGINT)
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "nt":
                    self.proc.kill()
                else:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except Exception:
                pass
        # Belt + braces: in case stray gz processes survive
        if os.name != "nt":
            for n in ("gzserver", "gzclient"):
                subprocess.run(["pkill", "-9", "-f", n], stderr=subprocess.DEVNULL)
        self.proc = None


# ---------------------------------------------------------------------------
# rclpy episode supervisor (heavy imports go here, behind a lazy import).
# ---------------------------------------------------------------------------
def _run_with_rclpy(
    *,
    plan: Tier3Plan,
    pending: list[EpisodePlan],
    ckpts: dict[tuple[str, int], str],
    csv_path: str,
    tier3_cfg: dict[str, Any],
    proj_cfg: dict[str, Any],
    device_str: str,
    arch: str,
    max_vx: float,
    max_omega: float,
    settle_seconds: float,
    inter_episode_seconds: float,
    verbose: bool,
) -> int:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import PointCloud2, Imu
    from nav_msgs.msg import Odometry
    from geometry_msgs.msg import Twist
    from gazebo_msgs.srv import SetEntityState, GetEntityState
    from gazebo_msgs.msg import EntityState

    odom_topic    = str(tier3_cfg.get("odom_topic", "odom"))
    scan_topic    = str(tier3_cfg.get("scan_topic", "scan"))
    cmd_vel_topic = str(tier3_cfg.get("cmd_vel_topic", "cmd_vel"))
    imu_topic     = str(tier3_cfg.get("imu_topic", "imu"))
    rate_hz       = float(tier3_cfg.get("control_rate_hz", 10.0))
    rclpy.init()

    class Supervisor(Node):
        def __init__(self):
            super().__init__("tier3_supervisor")
            qos = QoSProfile(depth=5)
            qos.reliability = ReliabilityPolicy.BEST_EFFORT
            self._loaded_ckpt: str | None = None
            self.model: torch.nn.Module | None = None
            self.device: torch.device = torch.device("cpu")

            self.state: EpisodeState | None = None
            self.ep_config: EpisodeConfig = EpisodeConfig.from_yaml_dict(tier3_cfg)

            self.proj_cfg = proj_cfg
            self.max_vx    = float(max_vx)
            self.max_omega = float(max_omega)

            # Latest odom snapshot for control + termination clock.
            self._last_odom_t: float | None = None
            self._last_pose: tuple[float, float, float] | None = None  # (x, y, yaw)
            self._last_lin: float = 0.0
            self._last_omega: float = 0.0

            self.sub_scan = self.create_subscription(
                PointCloud2, scan_topic, self._on_scan, qos)
            self.sub_odom = self.create_subscription(
                Odometry, odom_topic, self._on_odom, qos)
            self.sub_imu = self.create_subscription(
                Imu, imu_topic, self._on_imu, qos)
            self.pub_cmd = self.create_publisher(Twist, cmd_vel_topic, 5)

            self.set_state = self.create_client(SetEntityState, "/set_entity_state")
            self.get_state_cli = self.create_client(GetEntityState, "/get_entity_state")
            # Wait up to 60 s for /set_entity_state to come up (gazebo_ros_state
            # plugin in urban_arena.world).
            t_end = time.time() + 60.0
            while not self.set_state.wait_for_service(timeout_sec=1.0):
                if time.time() > t_end:
                    raise RuntimeError("/set_entity_state never advertised; ensure "
                                       "libgazebo_ros_state.so is loaded in the world")
                self.get_logger().info("waiting for /set_entity_state ...")

        # ----- Subscriptions ------------------------------------------------
        def _now(self) -> float:
            s, ns = self.get_clock().now().seconds_nanoseconds()
            return float(s) + float(ns) * 1e-9

        def _on_scan(self, msg) -> None:
            if self.state is None or self.state.terminated or self.model is None:
                return
            # Parse cloud -> range image -> policy -> publish.
            from brob.ros.policy_node import _read_pointcloud2_xyz
            try:
                pts = _read_pointcloud2_xyz(msg)
            except Exception as e:
                self.get_logger().warn(f"scan parse fail: {e}")
                return
            if pts.size == 0:
                return

            # Min range for collision detection -- compute BEFORE projection.
            r = np.linalg.norm(pts, axis=1)
            r = r[r > 0.01]   # drop zeros / self-hits
            min_range = float(r.min()) if r.size else float("inf")
            self.state.record_scan(self._now(), min_range)
            if self.state.terminated:
                self._stop_robot()
                return

            x = points_to_range_image_tensor(pts, config=self.proj_cfg)
            try:
                vx, omega = run_policy_step(self.model, x, self.device)
            except Exception as e:
                self.get_logger().error(f"policy fwd fail: {e}")
                return
            vx    = max(-self.max_vx,    min(self.max_vx,    float(vx)))
            omega = max(-self.max_omega, min(self.max_omega, float(omega)))
            t = Twist()
            t.linear.x  = float(vx)
            t.angular.z = float(omega)
            self.pub_cmd.publish(t)

        def _on_odom(self, msg) -> None:
            if self.state is None or self.state.terminated:
                return
            t = self._now()
            p = msg.pose.pose
            # yaw from quaternion
            qx, qy, qz, qw = p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w
            siny = 2.0 * (qw * qz + qx * qy)
            cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
            yaw = math.atan2(siny, cosy)
            self._last_pose = (p.position.x, p.position.y, yaw)
            self._last_lin = float(msg.twist.twist.linear.x)
            self._last_omega = float(msg.twist.twist.angular.z)
            self.state.record_odom(t, p.position.x, p.position.y,
                                   self._last_lin, self._last_omega)
            self._last_odom_t = t

        def _on_imu(self, msg) -> None:
            if self.state is None or self.state.terminated:
                return
            t = self._now()
            qx, qy, qz, qw = (msg.orientation.x, msg.orientation.y,
                              msg.orientation.z, msg.orientation.w)
            # pitch (Y-axis rotation) from quaternion
            sinp = 2.0 * (qw * qy - qz * qx)
            if abs(sinp) >= 1.0:
                pitch = math.copysign(math.pi / 2, sinp)
            else:
                pitch = math.asin(sinp)
            self.state.record_pitch(t, pitch)

        # ----- Publish helpers ---------------------------------------------
        def _stop_robot(self) -> None:
            self.pub_cmd.publish(Twist())

        # ----- Gazebo entity-state helpers ---------------------------------
        def _set_entity(self, name: str, x: float, y: float, z: float, yaw: float) -> bool:
            req = SetEntityState.Request()
            es = EntityState()
            es.name = str(name)
            es.pose.position.x = float(x)
            es.pose.position.y = float(y)
            es.pose.position.z = float(z)
            half = float(yaw) / 2.0
            es.pose.orientation.x = 0.0
            es.pose.orientation.y = 0.0
            es.pose.orientation.z = math.sin(half)
            es.pose.orientation.w = math.cos(half)
            req.state = es
            fut = self.set_state.call_async(req)
            t_end = time.time() + 5.0
            while not fut.done() and time.time() < t_end:
                rclpy.spin_once(self, timeout_sec=0.05)
            if not fut.done():
                self.get_logger().warn(f"/set_entity_state timed out for {name}")
                return False
            try:
                return bool(fut.result().success)
            except Exception:
                return False

        # ----- Episode lifecycle -------------------------------------------
        def reset_for_episode(self, ep: EpisodePlan) -> None:
            # 1. Stop the robot before teleporting.
            self._stop_robot()
            # 2. Move obstacles first (they're static -- no physics fight).
            for o in ep.obstacles:
                self._set_entity(o.name, o.x, o.y, 1.0, o.yaw)
            # 3. Teleport the robot.
            self._set_entity("brob_twip", ep.spawn.x, ep.spawn.y, 0.05, ep.spawn.yaw)
            # 4. Let physics settle so /odom + /scan see the new pose
            t_end = time.time() + float(settle_seconds)
            while time.time() < t_end:
                rclpy.spin_once(self, timeout_sec=0.05)
            # 5. Fresh state machine.
            self.state = EpisodeState(config=self.ep_config)

        def ensure_ckpt(self, ckpt_path: str) -> None:
            if self._loaded_ckpt == ckpt_path and self.model is not None:
                return
            print(f"[sup] loading ckpt {ckpt_path}")
            self.model, self.device = load_policy_for_inference(
                ckpt_path, arch=str(arch), device=str(device_str),
            )
            self._loaded_ckpt = ckpt_path

        def run_episode(self, ep: EpisodePlan, ckpt_path: str) -> dict[str, Any]:
            self.ensure_ckpt(ckpt_path)
            self.reset_for_episode(ep)
            assert self.state is not None
            period = 1.0 / max(rate_hz, 1.0)
            t_max = float(self.ep_config.episode_max_seconds)
            t_start = self._now()
            while True:
                rclpy.spin_once(self, timeout_sec=period)
                # Drive the timeout even if odom stalls.
                self.state.tick_clock(self._now())
                if self.state.terminated:
                    break
                if (self._now() - t_start) >= (t_max + 5.0):
                    # Hard safety net 5 s past the soft timeout.
                    self.state.maybe_finalize_timeout()
                    break
            # Stop the robot before returning.
            self._stop_robot()
            return self.state.summary()

    sup = Supervisor()
    try:
        n_done = 0
        for ep in pending:
            key = (ep.policy, ep.seed, ep.episode_idx)
            ckpt = ckpts.get((ep.policy, ep.seed))
            if ckpt is None:
                print(f"[skip] no ckpt for {ep.policy} seed={ep.seed}")
                continue
            print(f"[ep ] {ep.policy:>16s}  seed={ep.seed}  idx={ep.episode_idx:>2d}  "
                  f"spawn={ep.spawn.name}")
            t0 = time.time()
            try:
                summary = sup.run_episode(ep, ckpt)
            except Exception as e:
                print(f"[ep ] FAIL ({e!r}) -- rerunning once")
                # One retry; if it fails again, record as error and move on.
                try:
                    summary = sup.run_episode(ep, ckpt)
                except Exception as e2:
                    print(f"[ep ] hard FAIL: {e2!r}")
                    summary = EpisodeState(
                        config=sup.ep_config,
                        terminated=True,
                        terminated_by="error",
                    ).summary()
            dt = time.time() - t0
            print(f"[ep ] -> {summary['terminated_by']}  alive={summary['time_alive_s']:.1f}s  "
                  f"dist={summary['distance_m']:.2f}m  succ={summary['success']}  "
                  f"({dt:.1f}s wall)")
            row = tier3_row(ep, summary, ckpt_path=ckpt)
            _append_csv(csv_path, row)
            n_done += 1
            time.sleep(float(inter_episode_seconds))
        print(f"[done] {n_done} episodes written to {csv_path}")
        return 0
    finally:
        sup.destroy_node()
        rclpy.shutdown()


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase-7 Tier-3 Gazebo episode driver")
    ap.add_argument("--eval-config", default=os.path.join(REPO_ROOT, "configs", "eval.yaml"))
    ap.add_argument("--runs-dir",    default=os.path.join(REPO_ROOT, "runs"))
    ap.add_argument("--csv",         default=None,
                    help="results CSV path; defaults to configs/eval.yaml tier3.results_csv")
    ap.add_argument("--policies",    nargs="*", default=None)
    ap.add_argument("--seeds",       nargs="*", type=int, default=None)
    ap.add_argument("--episodes-per-seed", type=int, default=None)
    ap.add_argument("--max-episodes", type=int, default=None,
                    help="Hard cap on episodes run this invocation (testing aid)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--arch", default="small_cnn")
    ap.add_argument("--settle-seconds",       type=float, default=1.0)
    ap.add_argument("--inter-episode-seconds", type=float, default=0.5)
    ap.add_argument("--sim-lidar-h", type=int, default=16)
    ap.add_argument("--sim-lidar-w", type=int, default=512)
    ap.add_argument("--gazebo-log",  default=os.path.join(REPO_ROOT, "results",
                                                          "phase7_sim.log"))
    ap.add_argument("--launch-wait-seconds", type=float, default=12.0)
    ap.add_argument("--no-launch", action="store_true",
                    help="Skip ros2 launch; assume the user already has gz running")
    ap.add_argument("--resume",    action="store_true",
                    help="Skip episodes whose key already exists in --csv")
    ap.add_argument("--dry-run",   action="store_true",
                    help="Build + print the plan; do not start Gazebo or run any episode")
    ap.add_argument("--verbose",   action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg     = _load_yaml(args.eval_config)
    tier3   = cfg.get("tier3", {})
    episodes = cfg.get("episodes", {})
    proj_cfg = load_projection_config()

    policies = args.policies or list(episodes.get("policies", ["real", "synth", "real_plus_synth"]))
    seeds    = args.seeds or [int(s) for s in episodes.get("seeds", [0, 1, 2])]
    eps_n    = int(args.episodes_per_seed or episodes.get("n_per_seed", 30))

    # Spawn poses come from the robot package's config dir.
    spawn_yaml = os.path.join(REPO_ROOT, "ros_ws", "src", "brob_robot",
                              "config", "spawn_poses.yaml")
    poses = _load_spawn_poses(spawn_yaml)
    if not poses:
        raise SystemExit(f"no spawn poses parsed from {spawn_yaml}")

    rnd_cfg = tier3.get("randomize", {}) or {}
    randomizer = ObstacleRandomizer(
        enabled                = bool(rnd_cfg.get("enabled", True)),
        target_model_prefix    = str(rnd_cfg.get("target_model_prefix", "post_")),
        n_targets              = int(rnd_cfg.get("n_targets", 6)),
        max_xy_jitter_m        = float(rnd_cfg.get("max_xy_jitter_m", 0.6)),
        max_yaw_jitter_rad     = float(rnd_cfg.get("max_yaw_jitter_rad", math.pi)),
        keep_clear_radius_m    = float(rnd_cfg.get("keep_clear_radius_m", 0.8)),
        defaults               = DEFAULT_OBSTACLE_POSITIONS,
    )
    plan: Tier3Plan = make_plan(
        policies=policies, seeds=seeds,
        episodes_per_seed=eps_n,
        spawn_poses=poses,
        randomizer=randomizer,
        pose_order=tier3.get("pose_order"),
    )
    print(f"[plan] policies={policies}  seeds={seeds}  "
          f"n_per_seed={eps_n}  total={len(plan)} episodes")

    csv_path = args.csv or os.path.join(REPO_ROOT, str(tier3.get("results_csv",
                                                                  "results/tier3_episodes.csv")))
    csv_path = csv_path if os.path.isabs(csv_path) else os.path.join(REPO_ROOT, csv_path)

    # Resume support.
    if args.resume:
        done = _read_done_keys(csv_path)
        pending = filter_pending(plan, done)
        print(f"[plan] resume: {len(done)} done, {len(pending)} pending")
    else:
        pending = list(plan.episodes)

    if args.max_episodes is not None:
        pending = pending[: int(args.max_episodes)]
        print(f"[plan] cap to first {len(pending)} (via --max-episodes)")

    # Ckpts.
    ckpts = _discover_ckpts(args.runs_dir, policies, seeds)

    if args.dry_run:
        # Print the first N plans so the user can sanity-check the plan
        # generation. ckpts are optional in dry-run.
        print(f"[plan] ckpts found: {len(ckpts)}/{len(policies) * len(seeds)}")
        for ep in pending[:20]:
            print(f"  {ep.policy:>16s} s{ep.seed} i{ep.episode_idx:>2d}  "
                  f"spawn={ep.spawn.name:>8s}  obstacles={len(ep.obstacles)}")
        if len(pending) > 20:
            print(f"  ... ({len(pending) - 20} more)")
        return 0

    if not ckpts:
        print("[FATAL] no policy checkpoints found", file=sys.stderr)
        return 2

    # Boot Gazebo (unless asked not to).
    gz: GazeboHandle | None = None
    if not args.no_launch:
        gz = GazeboHandle(
            robot=str(tier3.get("launch", {}).get("robot", "twip_stabilized")),
            sim_lidar_h=int(args.sim_lidar_h),
            sim_lidar_w=int(args.sim_lidar_w),
            log_path=args.gazebo_log,
        )
        gz.start()
        # Give gzserver time to load the world (gazebo_ros_state plugin) and
        # the planar_move plugin to advertise /odom + /cmd_vel.
        print(f"[gz] waiting {args.launch_wait_seconds:.1f}s for gzserver bring-up")
        time.sleep(float(args.launch_wait_seconds))

    rc = 0
    try:
        rc = _run_with_rclpy(
            plan=plan,
            pending=pending,
            ckpts=ckpts,
            csv_path=csv_path,
            tier3_cfg=tier3,
            proj_cfg=proj_cfg,
            device_str=str(args.device),
            arch=str(args.arch),
            max_vx=float(tier3.get("launch", {}).get("max_vx", 3.0)),
            max_omega=float(tier3.get("launch", {}).get("max_omega", 1.5)),
            settle_seconds=float(args.settle_seconds),
            inter_episode_seconds=float(args.inter_episode_seconds),
            verbose=bool(args.verbose),
        )
    finally:
        if gz is not None:
            gz.stop()
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
