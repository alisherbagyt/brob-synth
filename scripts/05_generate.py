"""Phase-4 synthesis driver (MASTER_PLAN section 10).

Generates 10 000 synthetic range images from a trained CVAE-WGAN-GP decoder
with deliberate over-sampling of the rare-edge-case kinematic region (B_rare).

Run:
    python scripts/05_generate.py                       # uses configs/gen.yaml
    python scripts/05_generate.py --ckpt runs/gan_seed1/best.pth
    python scripts/05_generate.py --n-total 200 --output-dir data/synthetic_smoke

Outputs (per Phase-4 acceptance, MASTER_PLAN section 10.3):
    data/synthetic/range/{idx:06d}.npy     -- (64, 1024) float32 meters
    data/synthetic/manifest.csv            -- 10k rows, 4k in B_rare

Manifest columns (mirror data/processed/manifest.csv where applicable):
    env (= 'synth'), traj (= 'synth_seed{N}'), frame_id, range_path,
    vx, omega, vx_z, omega_z, bin_id, split (= 'synth_train'),
    source (= 'synth'), edge_flag (0 nominal, 1 edge), kde_density (informational)

The decoder outputs a sigmoid in [0, 1]; we un-normalize with max_range from
configs/data.yaml (50.0 m) so the on-disk synthetic frames live in the same
metric units as the real frames.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from brob.data.normalizer import CondNormalizer  # noqa: E402
from brob.data.splits import BinSpec, load_b_rare, load_bin_spec  # noqa: E402
from brob.models.decoder import Decoder  # noqa: E402


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase-4 synthetic frame generator")
    ap.add_argument("--config", default=os.path.join(REPO_ROOT, "configs", "gen.yaml"))
    ap.add_argument("--data-config", default=os.path.join(REPO_ROOT, "configs", "data.yaml"))
    ap.add_argument("--eval-config", default=os.path.join(REPO_ROOT, "configs", "eval.yaml"))
    ap.add_argument("--manifest", default=os.path.join(REPO_ROOT, "data", "processed", "manifest.csv"))
    ap.add_argument("--normalizer", default=os.path.join(REPO_ROOT, "data", "processed", "normalizer.json"))
    ap.add_argument("--ckpt", default=None,
                    help="Decoder checkpoint (best.pth). Defaults to gen.yaml.")
    ap.add_argument("--output-dir", default=None,
                    help="Override gen.yaml output.range_dir parent (e.g. data/synthetic_smoke).")
    ap.add_argument("--n-total", type=int, default=None)
    ap.add_argument("--n-nominal", type=int, default=None)
    ap.add_argument("--n-edge", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--device", default=None, choices=[None, "auto", "cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="Tiny end-to-end run (50 frames, CPU-friendly batch).")
    return ap.parse_args()


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _resolve_repo_path(p: str) -> str:
    """Make a config-relative path absolute against the repo root."""
    p = os.path.expanduser(p)
    return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)


# ---------------------------------------------------------------------------
# Sampling primitives
# ---------------------------------------------------------------------------

def _bin_bounds(bin_id: int, spec: BinSpec) -> tuple[float, float, float, float]:
    """Return (vx_lo, vx_hi, omega_lo, omega_hi) for a single bin."""
    iv = bin_id // spec.n_bins_omega
    io_ = bin_id % spec.n_bins_omega
    vx_e = spec.vx_edges
    om_e = spec.omega_edges
    return float(vx_e[iv]), float(vx_e[iv + 1]), float(om_e[io_]), float(om_e[io_ + 1])


def sample_nominal_kde(
    real_vx: np.ndarray,
    real_om: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    bandwidth: float | str = "scott",
    vx_min: float = -1.0, vx_max: float = 4.0,
    omega_min: float = -1.5, omega_max: float = 1.5,
    reject_outside_grid: bool = True,
    max_oversample: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw `n_samples` (vx, omega) pairs from a KDE fit on (real_vx, real_om).

    Returns (vx, omega, kde_density). KDE density is reported per draw so the
    diagnostics notebook can colour the joint scatter by source likelihood.
    """
    from scipy.stats import gaussian_kde

    pts = np.stack([real_vx, real_om], axis=0)  # (2, N)
    kde = gaussian_kde(pts, bw_method=bandwidth)

    out_v: list[np.ndarray] = []
    out_o: list[np.ndarray] = []
    out_d: list[np.ndarray] = []
    remaining = int(n_samples)
    n_oversample = max(1, min(max_oversample, 16))
    seed = int(rng.integers(0, 2**31 - 1))
    kde_rng = np.random.default_rng(seed)
    for _ in range(n_oversample * 4):  # safety cap
        if remaining <= 0:
            break
        draw = max(remaining, 4)
        kde.set_bandwidth(bw_method=bandwidth)
        # gaussian_kde respects numpy's global seed only via re-seeding -- we
        # work around that by reseeding before each resample call.
        np.random.seed(int(kde_rng.integers(0, 2**31 - 1)))
        s = kde.resample(size=draw).T  # (draw, 2)
        v, o = s[:, 0], s[:, 1]
        if reject_outside_grid:
            mask = (v >= vx_min) & (v <= vx_max) & (o >= omega_min) & (o <= omega_max)
            v, o = v[mask], o[mask]
        if v.size == 0:
            continue
        d = kde.evaluate(np.stack([v, o], axis=0))
        out_v.append(v); out_o.append(o); out_d.append(d)
        remaining -= int(v.size)
    if not out_v:
        raise RuntimeError("KDE sampler produced 0 in-grid draws -- tighten the grid or the bandwidth")
    vx = np.concatenate(out_v)[:n_samples].astype(np.float32)
    om = np.concatenate(out_o)[:n_samples].astype(np.float32)
    dn = np.concatenate(out_d)[:n_samples].astype(np.float32)
    if vx.size < n_samples:
        # bootstrap-pad from real data as a last resort
        idx = rng.integers(0, real_vx.size, size=n_samples - vx.size)
        vx = np.concatenate([vx, real_vx[idx].astype(np.float32)])
        om = np.concatenate([om, real_om[idx].astype(np.float32)])
        dn = np.concatenate([dn, np.zeros(idx.size, dtype=np.float32)])
    return vx, om, dn


def sample_edge_uniform_across_bins(
    b_rare: list[int],
    n_samples: int,
    spec: BinSpec,
    rng: np.random.Generator,
    jitter: str = "uniform",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample n_samples (vx, omega) uniformly across B_rare bins.

    Returns (vx, omega, bin_id). The number per bin is balanced
    (`n_samples // n_bins`) with the remainder spread at random.
    """
    if not b_rare:
        raise ValueError("B_rare is empty; cannot sample edge frames")
    n_bins = len(b_rare)
    base = n_samples // n_bins
    rem = n_samples - base * n_bins
    counts = np.full(n_bins, base, dtype=np.int64)
    if rem > 0:
        bonus = rng.choice(n_bins, size=rem, replace=False)
        counts[bonus] += 1

    vxs: list[np.ndarray] = []
    oms: list[np.ndarray] = []
    bids: list[np.ndarray] = []
    for k, bid in zip(counts, b_rare):
        if k == 0:
            continue
        vx_lo, vx_hi, om_lo, om_hi = _bin_bounds(int(bid), spec)
        if jitter == "centre":
            v = np.full(k, 0.5 * (vx_lo + vx_hi), dtype=np.float32)
            o = np.full(k, 0.5 * (om_lo + om_hi), dtype=np.float32)
        else:  # uniform
            v = rng.uniform(vx_lo, vx_hi, size=k).astype(np.float32)
            o = rng.uniform(om_lo, om_hi, size=k).astype(np.float32)
        vxs.append(v); oms.append(o); bids.append(np.full(k, int(bid), dtype=np.int64))
    return np.concatenate(vxs), np.concatenate(oms), np.concatenate(bids)


# ---------------------------------------------------------------------------
# Decoder loading + inference
# ---------------------------------------------------------------------------

def _resolve_device(name: str | None) -> torch.device:
    name = (name or "auto").lower()
    if name == "cuda":
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_decoder(ckpt_path: str, device: torch.device,
                 latent_dim: int = 128, cond_dim: int = 2) -> Decoder:
    """Build a Decoder, load `decoder` state_dict from a Phase-3 checkpoint."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = state.get("config", {})
    latent_dim = int(cfg.get("latent_dim", latent_dim))
    cond_dim = int(cfg.get("cond_dim", cond_dim))
    dec = Decoder(latent=latent_dim, cond_dim=cond_dim)
    dec.load_state_dict(state["decoder"])
    dec.eval()
    dec.to(device)
    return dec


@torch.no_grad()
def decode_batch(
    decoder: Decoder,
    cond_z: torch.Tensor,
    latent_dim: int,
    device: torch.device,
    max_range: float,
    min_range: float = 0.1,
    no_return_threshold: float = 0.1,
) -> np.ndarray:
    """Run the decoder on a batch of normalized conds, return raw range images.

    Output: (B, H, W) float32 in meters, clipped to [0, max_range], with
    pixels whose decoded range falls below `no_return_threshold` set to
    exactly 0 to match the real LiDAR's "no return" semantics. The
    sigmoid decoder cannot output an exact zero, so we apply this
    post-process; the back-projection step in src/brob/data/projection.py
    treats pixel==0 as no-return, the same convention used for real data.

    `no_return_threshold` defaults to `min_range` (0.1 m) -- the physical
    minimum the simulated/recorded LiDAR can measure. Pixels below that
    bound are non-physical and would inflate point-cloud MMD if kept.
    """
    z = torch.randn(cond_z.size(0), latent_dim, device=device)
    img01 = decoder(z, cond_z.to(device))           # (B, 1, H, W) in [0, 1]
    img_m = (img01.clamp(0.0, 1.0) * float(max_range)).squeeze(1)  # (B, H, W)
    if no_return_threshold > 0.0:
        img_m = torch.where(img_m < float(no_return_threshold),
                            torch.zeros_like(img_m), img_m)
    return img_m.detach().to(torch.float32).cpu().numpy()


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

@dataclass
class GenerationSummary:
    n_total: int = 0
    n_nominal: int = 0
    n_edge: int = 0
    n_in_b_rare: int = 0
    seed: int = 0
    ckpt_path: str = ""
    range_dir: str = ""
    manifest_path: str = ""
    elapsed_seconds: float = 0.0
    device: str = ""
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _ensure_dirs(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def _save_npy(path: str, arr: np.ndarray) -> None:
    np.save(path, arr.astype(np.float32, copy=False))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    cfg = _load_yaml(args.config)
    data_cfg = _load_yaml(args.data_config)
    max_range = float(data_cfg.get("max_range", 50.0))
    min_range = float(data_cfg.get("min_range", 0.1))

    # CLI overrides ----------------------------------------------------------
    if args.smoke:
        cfg.update({"n_total": 50, "n_nominal": 30, "n_edge": 20, "batch_size": 8})
    if args.n_total is not None:
        cfg["n_total"] = int(args.n_total)
    if args.n_nominal is not None:
        cfg["n_nominal"] = int(args.n_nominal)
    if args.n_edge is not None:
        cfg["n_edge"] = int(args.n_edge)
    if args.batch_size is not None:
        cfg["batch_size"] = int(args.batch_size)
    if args.device is not None:
        cfg["device"] = args.device
    if args.seed is not None:
        cfg["seed"] = int(args.seed)

    n_nominal = int(cfg.get("n_nominal", 6000))
    n_edge = int(cfg.get("n_edge", 4000))
    n_total = int(cfg.get("n_total", n_nominal + n_edge))
    if n_nominal + n_edge != n_total:
        # Trust the explicit split (n_nominal + n_edge); update n_total.
        n_total = n_nominal + n_edge
    batch_size = int(cfg.get("batch_size", 32))
    seed = int(cfg.get("seed", 0))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Resolve checkpoint -----------------------------------------------------
    ckpt_path = args.ckpt or _resolve_repo_path(cfg.get("ckpt", "runs/gan_seed0/best.pth"))
    if not os.path.exists(ckpt_path):
        raise SystemExit(f"checkpoint not found: {ckpt_path}")

    # Resolve output dirs ----------------------------------------------------
    out_cfg = cfg.get("output", {})
    range_dir = _resolve_repo_path(out_cfg.get("range_dir", "data/synthetic/range"))
    manifest_path = _resolve_repo_path(out_cfg.get("manifest_path", "data/synthetic/manifest.csv"))
    if args.output_dir:
        # Override BOTH the range dir and the manifest path together so they
        # land in the same parent.
        out_root = _resolve_repo_path(args.output_dir)
        range_dir = os.path.join(out_root, "range")
        manifest_path = os.path.join(out_root, "manifest.csv")
    _ensure_dirs(range_dir)
    _ensure_dirs(os.path.dirname(manifest_path))

    # Bins + B_rare ----------------------------------------------------------
    bin_spec = load_bin_spec(args.eval_config)
    b_rare = sorted(load_b_rare(args.eval_config))

    # Load real GAN-train conds for the KDE ---------------------------------
    if not os.path.exists(args.manifest):
        raise SystemExit(f"manifest not found: {args.manifest}")
    df = pd.read_csv(args.manifest)
    df_train = df[df["split"] == "gan_train"].copy()
    if df_train.empty:
        raise SystemExit("no gan_train rows in manifest")
    real_vx = df_train["vx"].to_numpy(dtype=np.float64)
    real_om = df_train["omega"].to_numpy(dtype=np.float64)

    nominal_cfg = cfg.get("nominal", {})
    edge_cfg = cfg.get("edge", {})

    # Sample conds -----------------------------------------------------------
    print(f"=== Phase-4 synthesis ===")
    print(f"ckpt   : {ckpt_path}")
    print(f"n_total: {n_total}  ({n_nominal} nominal + {n_edge} edge)")
    print(f"output : {range_dir}")
    print(f"seed   : {seed}")

    print(f"sampling {n_nominal} nominal conds via KDE ...")
    nom_vx, nom_om, nom_density = sample_nominal_kde(
        real_vx, real_om, n_nominal, rng,
        bandwidth=nominal_cfg.get("kde_bandwidth", "scott"),
        vx_min=float(nominal_cfg.get("vx_min", -1.0)),
        vx_max=float(nominal_cfg.get("vx_max", 4.0)),
        omega_min=float(nominal_cfg.get("omega_min", -1.5)),
        omega_max=float(nominal_cfg.get("omega_max", 1.5)),
        reject_outside_grid=bool(nominal_cfg.get("reject_outside_grid", True)),
    )

    print(f"sampling {n_edge} edge conds across {len(b_rare)} B_rare bins ...")
    edge_vx, edge_om, edge_bin = sample_edge_uniform_across_bins(
        b_rare, n_edge, bin_spec, rng,
        jitter=edge_cfg.get("jitter", "uniform"),
    )

    # Tag and concatenate ----------------------------------------------------
    edge_flag = np.concatenate([np.zeros(nom_vx.size, dtype=np.int64),
                                np.ones(edge_vx.size, dtype=np.int64)])
    all_vx = np.concatenate([nom_vx, edge_vx]).astype(np.float32)
    all_om = np.concatenate([nom_om, edge_om]).astype(np.float32)
    kde_density = np.concatenate([nom_density,
                                  np.zeros(edge_vx.size, dtype=np.float32)])
    bin_ids_after = bin_spec.assign(all_vx, all_om).astype(np.int64)

    # Shuffle so nominal/edge interleave inside each batch
    perm = rng.permutation(all_vx.size)
    all_vx = all_vx[perm]
    all_om = all_om[perm]
    edge_flag = edge_flag[perm]
    kde_density = kde_density[perm]
    bin_ids_after = bin_ids_after[perm]

    # Normalize conds --------------------------------------------------------
    norm = CondNormalizer.load(args.normalizer)
    cond_z = norm.transform(all_vx, all_om)              # (N, 2) float32
    cond_z_t = torch.from_numpy(cond_z)

    # Decode in batches ------------------------------------------------------
    device = _resolve_device(cfg.get("device", "auto"))
    decoder = load_decoder(ckpt_path, device=device)
    latent_dim = int(decoder.latent)
    print(f"device : {device}")

    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for start in range(0, all_vx.size, batch_size):
        end = min(start + batch_size, all_vx.size)
        batch_cond = cond_z_t[start:end]
        imgs = decode_batch(
            decoder, batch_cond, latent_dim, device,
            max_range=max_range, min_range=min_range,
            no_return_threshold=min_range,
        )
        for j in range(imgs.shape[0]):
            idx = start + j
            frame_id = idx
            range_path = os.path.join(range_dir, f"{frame_id:06d}.npy")
            _save_npy(range_path, imgs[j])
            rows.append({
                "env": "synth",
                "traj": f"synth_seed{seed}",
                "frame_id": int(frame_id),
                "range_path": range_path,
                "vx": float(all_vx[idx]),
                "omega": float(all_om[idx]),
                "vx_z": float(cond_z[idx, 0]),
                "omega_z": float(cond_z[idx, 1]),
                "bin_id": int(bin_ids_after[idx]),
                "split": "synth_train",
                "source": "synth",
                "edge_flag": int(edge_flag[idx]),
                "kde_density": float(kde_density[idx]),
            })
        if start // batch_size % 50 == 0:
            elapsed = time.time() - t0
            done = end
            print(f"  {done:>6}/{all_vx.size}  ({done/all_vx.size*100:.1f}%)"
                  f"  {elapsed:.1f}s")
    elapsed = time.time() - t0

    # Manifest ---------------------------------------------------------------
    df_out = pd.DataFrame(rows)
    df_out.to_csv(manifest_path, index=False)
    n_in_b_rare = int(((np.asarray([r["bin_id"] for r in rows], dtype=np.int64)
                       == np.asarray(b_rare, dtype=np.int64)[:, None]).any(axis=0)).sum())

    summary = GenerationSummary(
        n_total=len(rows),
        n_nominal=int((edge_flag == 0).sum()),
        n_edge=int((edge_flag == 1).sum()),
        n_in_b_rare=n_in_b_rare,
        seed=seed,
        ckpt_path=ckpt_path,
        range_dir=range_dir,
        manifest_path=manifest_path,
        elapsed_seconds=float(elapsed),
        device=str(device),
    )
    summary_path = os.path.join(os.path.dirname(manifest_path),
                                "generation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary.to_dict(), f, indent=2)
    print("\n=== Phase-4 synthesis complete ===")
    print(json.dumps(summary.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
