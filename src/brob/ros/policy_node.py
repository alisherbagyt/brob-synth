"""Steering-policy ROS 2 node (Phase-6, MASTER_PLAN section 12.5).

This file is structured in two layers:

    1. NUMERIC HELPERS                (pure Python; no ROS imports)
       points_to_range_image_tensor(points, ...) -> (1, 1, 64, 1024) float32
       load_policy_for_inference(ckpt, arch, ...)  -> (model, device)
       run_policy_step(model, x, device)            -> (vx, omega) tuple

    2. ROS 2 NODE + main()            (rclpy + sensor_msgs imports inside main)

The numeric helpers are deliberately reachable without any ROS install so the
unit tests in tests/test_policy_node.py can exercise the pre-processing
contract end-to-end. The ROS layer is a thin glue: subscribe to /scan
(PointCloud2), call the helpers, publish geometry_msgs/Twist on /policy/cmd_vel.

Train-vs-deploy parity
----------------------
The same `project_to_range_image` from `brob.data.projection` is used here as
during dataset construction; FOV is read from configs/data.yaml; image
normalization is `clip(0, max_range) / max_range`, identical to
`RangeImageDataset.__getitem__`. This eliminates the train/deploy
preprocessing mismatch by construction (MASTER_PLAN R-D4 mitigation).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch

from brob.data.projection import load_projection_config, project_to_range_image
from brob.models.policy import build_policy


# ---------------------------------------------------------------------------
# 1. Numeric helpers (pure Python, no ROS)
# ---------------------------------------------------------------------------

def points_to_range_image_tensor(
    points: np.ndarray,
    config: dict[str, Any] | None = None,
) -> torch.Tensor:
    """(N, 3) float numpy cloud -> (1, 1, H, W) float32 torch tensor.

    Image is clipped to [0, max_range] and divided by max_range so pixels
    lie in [0, 1] -- IDENTICAL to RangeImageDataset.__getitem__'s
    `normalize_image=True` branch (Phase-2 contract).
    """
    if not isinstance(points, np.ndarray):
        points = np.asarray(points, dtype=np.float32)
    if points.dtype != np.float32:
        points = points.astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"expected (N, 3) cloud, got {points.shape}")

    cfg = config or load_projection_config()
    img = project_to_range_image(
        points,
        H=cfg["H"], W=cfg["W"],
        fov_up_deg=cfg["fov_up_deg"], fov_down_deg=cfg["fov_down_deg"],
        max_range=cfg["max_range"], min_range=cfg["min_range"],
    )
    img = np.clip(img, 0.0, cfg["max_range"]) / float(cfg["max_range"])
    return torch.from_numpy(img).unsqueeze(0).unsqueeze(0).contiguous()  # (1, 1, H, W)


def _select_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_policy_for_inference(
    ckpt_path: str,
    arch: str = "small_cnn",
    in_ch: int = 1,
    dropout: float = 0.0,
    device: str | torch.device = "auto",
) -> tuple[torch.nn.Module, torch.device]:
    """Load a Phase-5 checkpoint into eval mode on the chosen device.

    Phase-5 saves a dict with keys {'model': state_dict, 'arch': str, ...}.
    For robustness we accept either a dict containing such metadata or a raw
    state_dict.
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(ckpt_path)
    dev = _select_device(device)
    # weights_only=False keeps compatibility with Phase-5 ckpts that store the
    # full {'model': ..., 'arch': ..., 'epoch': ...} blob (Python ints + str
    # alongside tensors). `weights_only=True` rejects non-tensor metadata.
    # Silence the pytorch FutureWarning about the upcoming default flip; the
    # diploma's ckpts only ever come from our trainer, so the trust boundary
    # is fine.
    try:
        blob = torch.load(ckpt_path, map_location=dev, weights_only=False)
    except TypeError:
        blob = torch.load(ckpt_path, map_location=dev)  # older torch

    # Resolve the actual state dict regardless of how Phase-5 wrote it.
    if isinstance(blob, dict):
        if "model" in blob and isinstance(blob["model"], dict):
            state = blob["model"]
            arch = str(blob.get("arch", arch))
        elif "model_state_dict" in blob and isinstance(blob["model_state_dict"], dict):
            state = blob["model_state_dict"]
            arch = str(blob.get("arch", arch))
        elif "state_dict" in blob and isinstance(blob["state_dict"], dict):
            state = blob["state_dict"]
            arch = str(blob.get("arch", arch))
        elif "policy" in blob and isinstance(blob["policy"], dict):
            state = blob["policy"]
            arch = str(blob.get("arch", arch))
        elif all(isinstance(v, torch.Tensor) for v in blob.values()):
            state = blob
        else:
            raise ValueError(
                f"unrecognised ckpt structure at {ckpt_path}; keys={list(blob)[:8]}"
            )
    else:
        raise ValueError(f"ckpt file is not a dict: {type(blob).__name__}")

    model = build_policy(arch=arch, in_ch=in_ch, dropout=dropout)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        # Don't error — log via the print statement; the ROS node logs through self.get_logger().
        print(f"[policy_node] load_state_dict notes: missing={list(missing)[:4]} unexpected={list(unexpected)[:4]}")
    model.eval().to(dev)
    return model, dev


@torch.no_grad()
def run_policy_step(
    model: torch.nn.Module,
    x: torch.Tensor,
    device: torch.device,
) -> tuple[float, float]:
    """(1, 1, H, W) float tensor -> (vx, omega) physical-units tuple."""
    if x.dim() == 3:
        x = x.unsqueeze(0)
    if x.shape[0] != 1:
        raise ValueError(f"run_policy_step expects batch=1, got shape {tuple(x.shape)}")
    x = x.to(device, non_blocking=True)
    out = model(x).detach().to("cpu").numpy().reshape(-1)
    return float(out[0]), float(out[1])


def _read_pointcloud2_xyz(msg: Any) -> np.ndarray:
    """Convert a sensor_msgs/PointCloud2 message to an (N, 3) float32 cloud.

    Imported lazily so the helpers above can be unit-tested without rclpy.
    Falls back to a manual reader if `sensor_msgs_py` is unavailable.
    """
    try:
        from sensor_msgs_py import point_cloud2 as pc2  # type: ignore
        gen = pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
        arr = np.fromiter(((p[0], p[1], p[2]) for p in gen), dtype=[
            ("x", np.float32), ("y", np.float32), ("z", np.float32)
        ])
        return np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float32, copy=False)
    except Exception:
        # Manual struct-unpack fallback. Each point is `point_step` bytes.
        import struct
        # locate offsets of x/y/z float32 fields
        offsets = {f.name: (f.offset, f.datatype) for f in msg.fields}
        if not all(k in offsets for k in ("x", "y", "z")):
            raise RuntimeError("PointCloud2 missing x/y/z fields")
        xo = offsets["x"][0]; yo = offsets["y"][0]; zo = offsets["z"][0]
        ps = msg.point_step
        n = msg.width * msg.height
        data = bytes(msg.data)
        out = np.zeros((n, 3), dtype=np.float32)
        for i in range(n):
            base = i * ps
            out[i, 0] = struct.unpack_from("<f", data, base + xo)[0]
            out[i, 1] = struct.unpack_from("<f", data, base + yo)[0]
            out[i, 2] = struct.unpack_from("<f", data, base + zo)[0]
        return out


# ---------------------------------------------------------------------------
# 2. ROS 2 node + main (rclpy imports inside main only)
# ---------------------------------------------------------------------------

def main(args=None):  # pragma: no cover - exercised by `ros2 run`
    """Entry point for `ros2 run brob_policy policy_node`."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import PointCloud2
    from geometry_msgs.msg import Twist

    class PolicyNode(Node):
        def __init__(self):
            super().__init__("policy_node")
            self.declare_parameter("ckpt_path", "")
            self.declare_parameter("arch", "small_cnn")
            self.declare_parameter("device", "auto")    # auto|cpu|cuda
            self.declare_parameter("max_vx", 3.0)       # safety clamp on output
            self.declare_parameter("max_omega", 1.5)    # safety clamp on output
            self.declare_parameter("publish_zero_until_first_scan", True)
            self.declare_parameter("scan_topic", "scan")
            self.declare_parameter("cmd_vel_topic", "policy/cmd_vel")

            self.ckpt_path     = str(self.get_parameter("ckpt_path").value)
            self.arch          = str(self.get_parameter("arch").value)
            self.device_pref   = str(self.get_parameter("device").value)
            self.max_vx        = float(self.get_parameter("max_vx").value)
            self.max_omega     = float(self.get_parameter("max_omega").value)
            scan_topic         = str(self.get_parameter("scan_topic").value)
            cmd_vel_topic      = str(self.get_parameter("cmd_vel_topic").value)
            self.publish_zero  = bool(self.get_parameter("publish_zero_until_first_scan").value)

            if not self.ckpt_path:
                raise RuntimeError(
                    "policy_node requires the 'ckpt_path' parameter (e.g. "
                    "runs/policy_real_plus_synth_seed0/best.pth)"
                )
            self.get_logger().info(
                f"loading policy ckpt={self.ckpt_path} arch={self.arch} device={self.device_pref}"
            )
            self.model, self.device = load_policy_for_inference(
                self.ckpt_path, arch=self.arch, device=self.device_pref,
            )
            self.cfg = load_projection_config()
            self.get_logger().info(
                f"policy ready on {self.device}; "
                f"projection H={self.cfg['H']} W={self.cfg['W']} "
                f"fov=[{self.cfg['fov_down_deg']}, {self.cfg['fov_up_deg']}] deg"
            )

            qos_sensor = QoSProfile(depth=5)
            qos_sensor.reliability = ReliabilityPolicy.BEST_EFFORT  # match Gazebo LiDAR

            self.sub = self.create_subscription(
                PointCloud2, scan_topic, self._on_scan, qos_sensor,
            )
            self.pub = self.create_publisher(Twist, cmd_vel_topic, 5)
            self._first_scan_seen = False
            if self.publish_zero:
                # Publish a stationary command so downstream consumers don't time out.
                z = Twist()
                self.pub.publish(z)

        def _on_scan(self, msg) -> None:
            try:
                pts = _read_pointcloud2_xyz(msg)
            except Exception as e:
                self.get_logger().warn(f"failed to parse PointCloud2: {e}")
                return
            if pts.size == 0:
                return
            x = points_to_range_image_tensor(pts, config=self.cfg)
            try:
                vx, omega = run_policy_step(self.model, x, self.device)
            except Exception as e:
                self.get_logger().error(f"policy forward failed: {e}")
                return
            vx    = max(-self.max_vx,    min(self.max_vx,    vx))
            omega = max(-self.max_omega, min(self.max_omega, omega))
            t = Twist()
            t.linear.x  = float(vx)
            t.angular.z = float(omega)
            self.pub.publish(t)
            if not self._first_scan_seen:
                self._first_scan_seen = True
                self.get_logger().info(
                    f"first scan processed: pts={pts.shape[0]}  vx={vx:+.3f}  omega={omega:+.3f}"
                )

    rclpy.init(args=args)
    node = PolicyNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
