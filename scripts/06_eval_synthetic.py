"""Phase-4 quality gate (MASTER_PLAN section 10.2).

Runs the 4-metric MMD suite + diversity-per-cond on synthetic vs real data,
prints PASS/FAIL per gate, and writes:

    results/mmd_suite.csv         -- one row per metric
    results/phase4_gates.json     -- pass/fail summary + ratios
    results/phase4_perbin_mmd.csv -- per-bin conditional MMD breakdown

Run:
    python scripts/06_eval_synthetic.py                   # default seed-0 ckpt
    python scripts/06_eval_synthetic.py --ckpt runs/gan_seed1/best.pth \
        --synth-manifest data/synthetic/manifest.csv

Expected baseline numbers (from configs/gen.yaml):
    Unconditional image MMD <= 2 x  real-vs-real bootstrap p95
    Per-bin nominal MMD     <= 3 x  real-vs-real bootstrap p95
    Per-bin rare MMD        reported, NOT gated (this is what we extrapolate)
    Point-cloud MMD         <= 3 x  real-vs-real bootstrap p95
    Diversity ratio          >= 0.5 of training-data per-pixel variance
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from brob.data.normalizer import CondNormalizer  # noqa: E402
from brob.data.projection import back_project_from_config  # noqa: E402
from brob.data.splits import load_b_rare  # noqa: E402
from brob.eval.mmd import (  # noqa: E402
    diversity_per_cond,
    gate_pass,
    image_mmd2,
    per_bin_image_mmd2,
    pointcloud_mmd2,
    real_vs_real_baseline,
)
from brob.models.decoder import Decoder  # noqa: E402


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _resolve_repo_path(p: str) -> str:
    p = os.path.expanduser(p)
    return p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)


def _load_image(path: str, max_range: float, normalize: bool = True) -> np.ndarray:
    """Load a (64, 1024) range image; optionally normalize to [0, 1]."""
    img = np.load(path).astype(np.float32)
    if img.ndim == 3 and img.shape[0] == 1:
        img = img[0]
    if normalize:
        img = np.clip(img, 0.0, max_range) / max_range
    return img


def _stack_images(paths: Sequence[str], max_range: float, normalize: bool = True) -> torch.Tensor:
    arrs = [_load_image(p, max_range=max_range, normalize=normalize) for p in paths]
    arr = np.stack(arrs, axis=0)[:, None, :, :]   # (B, 1, H, W)
    return torch.from_numpy(arr)


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------

def _sample_rows(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    if n >= len(df):
        return df.reset_index(drop=True)
    idx = rng.choice(len(df), size=n, replace=False)
    return df.iloc[idx].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Suite computation
# ---------------------------------------------------------------------------

@dataclass
class SuiteResult:
    image_mmd: float = float("nan")
    image_mmd_baseline_mean: float = float("nan")
    image_mmd_baseline_p95: float = float("nan")
    pointcloud_mmd: float = float("nan")
    pointcloud_mmd_baseline_mean: float = float("nan")
    pointcloud_mmd_baseline_p95: float = float("nan")
    per_bin_mmd_nominal: list[tuple[int, float]] = field(default_factory=list)
    per_bin_mmd_rare: list[tuple[int, float]] = field(default_factory=list)
    per_bin_mmd_baseline_mean: float = float("nan")
    per_bin_mmd_baseline_p95: float = float("nan")
    diversity_ratio: float = float("nan")
    real_pixel_variance: float = float("nan")
    synth_diversity_variance: float = float("nan")

    def to_rows(self) -> list[dict[str, Any]]:
        rows = [
            {"metric": "unconditional_image_mmd",
             "value": self.image_mmd,
             "baseline_mean": self.image_mmd_baseline_mean,
             "baseline_p95": self.image_mmd_baseline_p95},
            {"metric": "pointcloud_mmd",
             "value": self.pointcloud_mmd,
             "baseline_mean": self.pointcloud_mmd_baseline_mean,
             "baseline_p95": self.pointcloud_mmd_baseline_p95},
            {"metric": "diversity_ratio",
             "value": self.diversity_ratio,
             "baseline_mean": float("nan"),
             "baseline_p95": float("nan")},
        ]
        for b, v in self.per_bin_mmd_nominal:
            rows.append({"metric": f"per_bin_image_mmd[nominal_bin_{int(b)}]",
                         "value": float(v),
                         "baseline_mean": self.per_bin_mmd_baseline_mean,
                         "baseline_p95": self.per_bin_mmd_baseline_p95})
        for b, v in self.per_bin_mmd_rare:
            rows.append({"metric": f"per_bin_image_mmd[rare_bin_{int(b)}]",
                         "value": float(v),
                         "baseline_mean": self.per_bin_mmd_baseline_mean,
                         "baseline_p95": self.per_bin_mmd_baseline_p95})
        return rows


def _compute_image_metrics(
    real_imgs: torch.Tensor,
    synth_imgs: torch.Tensor,
    real_bins: list[int],
    synth_bins: list[int],
    b_rare: set[int],
    bandwidth_factors: Sequence[float],
    bootstrap_iters: int,
    rng: np.random.Generator,
) -> tuple[SuiteResult, dict[int, float]]:
    res = SuiteResult()

    # Unconditional image MMD
    res.image_mmd = float(image_mmd2(real_imgs, synth_imgs,
                                     bandwidth_factors=bandwidth_factors))

    # Real-vs-real baseline (split real_imgs into halves repeatedly)
    base = real_vs_real_baseline(
        real_imgs,
        n_iters=bootstrap_iters,
        bandwidth_factors=bandwidth_factors,
        seed=int(rng.integers(0, 2**31 - 1)),
    )
    res.image_mmd_baseline_mean = float(base["mean"])
    res.image_mmd_baseline_p95 = float(base["p95"])

    # Per-bin breakdown (nominal vs rare partitioning).
    #
    # NOTE: by construction (`src/brob/data/splits.py::assign_split`) gan_train
    # contains *zero* frames in B_rare bins -- B_rare frames live in
    # tier1_test by design, since the diploma's claim is that synth
    # extrapolates to held-out rare bins without having seen them.
    #
    # That means per-bin nominal MMD = MMD(synth, gan_train) on the bins
    # that overlap, but per-bin rare MMD is computed against tier1_test
    # in `_compute_perbin_rare_mmd` (called separately from the main path).
    per_bin = per_bin_image_mmd2(
        real_imgs, real_bins, synth_imgs, synth_bins,
        bandwidth_factors=bandwidth_factors,
        min_per_bin=4,
    )
    nominal_bins = [(int(b), float(v)) for b, v in sorted(per_bin.items())
                    if int(b) not in b_rare]
    res.per_bin_mmd_nominal = nominal_bins
    # res.per_bin_mmd_rare populated separately from tier1_test below.

    # The per-bin baseline is the SAME real-vs-real bootstrap (same image
    # space, same kernel) -- per-bin ratios are interpreted vs the same noise
    # floor. We re-use the unconditional baseline for the gate ratio.
    res.per_bin_mmd_baseline_mean = res.image_mmd_baseline_mean
    res.per_bin_mmd_baseline_p95 = res.image_mmd_baseline_p95
    return res, per_bin


def _compute_perbin_rare_mmd(
    res: SuiteResult,
    df_tier1: pd.DataFrame,
    df_synth: pd.DataFrame,
    max_range: float,
    bandwidth_factors: Sequence[float],
    rng: np.random.Generator,
    max_per_bin: int = 32,
    min_per_bin: int = 4,
) -> SuiteResult:
    """Per-bin rare MMD against the held-out Tier-1 frames (the only place
    the real LiDAR has B_rare samples since gan_train excludes them).

    For each bin that has >= min_per_bin frames on BOTH sides, sample up to
    max_per_bin per side and compute the image MMD^2.
    """
    if df_tier1.empty:
        return res

    df_synth_rare = df_synth[df_synth["edge_flag"] == 1].reset_index(drop=True)
    if df_synth_rare.empty:
        return res

    rare_pairs: list[tuple[int, float]] = []
    for bid, sub_real in df_tier1.groupby("bin_id"):
        sub_synth = df_synth_rare[df_synth_rare["bin_id"] == int(bid)]
        if len(sub_real) < min_per_bin or len(sub_synth) < min_per_bin:
            continue
        n = min(max_per_bin, len(sub_real), len(sub_synth))
        real_paths = sub_real.sample(n=n, random_state=int(rng.integers(0, 2**31 - 1))
                                     )["range_path"].tolist()
        synth_paths = sub_synth.sample(n=n, random_state=int(rng.integers(0, 2**31 - 1))
                                       )["range_path"].tolist()
        real_t = _stack_images(real_paths, max_range, normalize=True)
        synth_t = _stack_images(synth_paths, max_range, normalize=True)
        v = float(image_mmd2(real_t, synth_t,
                             bandwidth_factors=bandwidth_factors))
        rare_pairs.append((int(bid), v))
    res.per_bin_mmd_rare = rare_pairs
    return res


def _compute_pointcloud_metric(
    res: SuiteResult,
    real_paths: Sequence[str],
    synth_paths: Sequence[str],
    bandwidth_factors: Sequence[float],
    n_points: int,
    bootstrap_iters: int,
    rng: np.random.Generator,
) -> SuiteResult:
    real_clouds = [back_project_from_config(np.load(p).astype(np.float32))
                   for p in real_paths]
    synth_clouds = [back_project_from_config(np.load(p).astype(np.float32))
                    for p in synth_paths]

    res.pointcloud_mmd = float(pointcloud_mmd2(
        real_clouds, synth_clouds,
        n_points=n_points,
        bandwidth_factors=bandwidth_factors,
        seed=int(rng.integers(0, 2**31 - 1)),
    ))

    # Bootstrap real-vs-real baseline at the point-cloud level.
    n = len(real_clouds)
    if n >= 8:
        h = max(2, n // 2)
        vals = []
        for _ in range(int(bootstrap_iters)):
            perm = rng.permutation(n)
            a = [real_clouds[i] for i in perm[:h]]
            b = [real_clouds[i] for i in perm[h: 2 * h]]
            vals.append(float(pointcloud_mmd2(
                a, b, n_points=n_points,
                bandwidth_factors=bandwidth_factors,
                seed=int(rng.integers(0, 2**31 - 1)),
            )))
        if vals:
            res.pointcloud_mmd_baseline_mean = float(np.mean(vals))
            res.pointcloud_mmd_baseline_p95 = float(np.percentile(vals, 95))
    return res


def _compute_diversity(
    res: SuiteResult,
    decoder: Decoder,
    cond_z: torch.Tensor,
    real_imgs: torch.Tensor,
    latent_dim: int,
    n_z_samples: int,
    device: torch.device,
) -> SuiteResult:
    # Reference: per-pixel variance of the real images (same shape, normalized)
    real_pixel_var = float(real_imgs.float().var(dim=0).mean().item())
    res.real_pixel_variance = real_pixel_var

    # Synth diversity-per-cond: average pixel variance across n_z_samples
    # decoder draws sharing each cond.
    n = cond_z.size(0)
    chunk = max(8, min(64, n))
    div_acc, n_chunks = 0.0, 0
    for s in range(0, n, chunk):
        sub = cond_z[s: s + chunk].to(device)
        v = diversity_per_cond(decoder, sub, latent_dim=latent_dim,
                               n_samples=n_z_samples)
        div_acc += float(v); n_chunks += 1
    synth_var = div_acc / max(n_chunks, 1)
    res.synth_diversity_variance = float(synth_var)

    if real_pixel_var > 0:
        res.diversity_ratio = float(synth_var / real_pixel_var)
    return res


# ---------------------------------------------------------------------------
# Gate evaluation
# ---------------------------------------------------------------------------

@dataclass
class Gates:
    unconditional_mmd: dict[str, Any] = field(default_factory=dict)
    per_bin_nominal_mmd: dict[str, Any] = field(default_factory=dict)
    per_bin_rare_mmd: dict[str, Any] = field(default_factory=dict)
    pointcloud_mmd: dict[str, Any] = field(default_factory=dict)
    diversity: dict[str, Any] = field(default_factory=dict)
    all_gates_passed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _gate_per_bin(
    bin_pairs: list[tuple[int, float]],
    baseline_p95: float,
    multiplier: float | None,
) -> dict[str, Any]:
    if multiplier is None:
        return {
            "gated": False,
            "passed": True,
            "reason": "rare bins are reported, not gated (MASTER_PLAN section 10.2)",
            "bin_count": len(bin_pairs),
            "median_value": float(np.median([v for _, v in bin_pairs])) if bin_pairs else float("nan"),
            "max_value": float(max((v for _, v in bin_pairs), default=float("nan"))),
            "n_bins_failing": 0,
        }
    n_fail, ratios = 0, []
    for _b, v in bin_pairs:
        passed, ratio = gate_pass(v, baseline_p95, multiplier)
        ratios.append(ratio)
        if not passed:
            n_fail += 1
    return {
        "gated": True,
        "multiplier": float(multiplier),
        "baseline_p95": float(baseline_p95),
        "bin_count": len(bin_pairs),
        "median_value": float(np.median([v for _, v in bin_pairs])) if bin_pairs else float("nan"),
        "max_value": float(max((v for _, v in bin_pairs), default=float("nan"))),
        "median_ratio": float(np.nanmedian(ratios)) if ratios else float("nan"),
        "n_bins_failing": int(n_fail),
        # An overall pass requires that no nominal bin exceeds the multiplier.
        # We deliberately keep this strict because the diploma claim hinges on
        # the generator being faithful in nominal kinematic conditions.
        "passed": bool(n_fail == 0),
    }


def evaluate_gates(res: SuiteResult, gen_cfg: dict[str, Any]) -> Gates:
    g = gen_cfg.get("gates", {})
    out = Gates()

    # Unconditional image
    passed, ratio = gate_pass(
        res.image_mmd, res.image_mmd_baseline_p95,
        float(g.get("unconditional_image_mmd_multiplier", 2.0)),
    )
    out.unconditional_mmd = {
        "value": res.image_mmd,
        "baseline_p95": res.image_mmd_baseline_p95,
        "multiplier": float(g.get("unconditional_image_mmd_multiplier", 2.0)),
        "ratio": ratio, "passed": bool(passed),
    }

    # Per-bin nominal
    out.per_bin_nominal_mmd = _gate_per_bin(
        res.per_bin_mmd_nominal, res.per_bin_mmd_baseline_p95,
        float(g.get("per_bin_nominal_mmd_multiplier", 3.0)),
    )

    # Per-bin rare (reported only)
    out.per_bin_rare_mmd = _gate_per_bin(
        res.per_bin_mmd_rare, res.per_bin_mmd_baseline_p95,
        g.get("per_bin_rare_mmd_multiplier"),
    )

    # Point-cloud
    passed, ratio = gate_pass(
        res.pointcloud_mmd, res.pointcloud_mmd_baseline_p95,
        float(g.get("pointcloud_mmd_multiplier", 3.0)),
    )
    out.pointcloud_mmd = {
        "value": res.pointcloud_mmd,
        "baseline_p95": res.pointcloud_mmd_baseline_p95,
        "multiplier": float(g.get("pointcloud_mmd_multiplier", 3.0)),
        "ratio": ratio, "passed": bool(passed),
    }

    # Diversity (floor not ceiling)
    floor = float(g.get("diversity_floor_ratio", 0.5))
    out.diversity = {
        "value": res.diversity_ratio,
        "real_pixel_variance": res.real_pixel_variance,
        "synth_diversity_variance": res.synth_diversity_variance,
        "floor_ratio": floor,
        "passed": bool(np.isfinite(res.diversity_ratio) and res.diversity_ratio >= floor),
    }

    out.all_gates_passed = bool(
        out.unconditional_mmd["passed"]
        and out.per_bin_nominal_mmd["passed"]
        and out.pointcloud_mmd["passed"]
        and out.diversity["passed"]
    )
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase-4 4-metric MMD quality gate")
    ap.add_argument("--gen-config", default=os.path.join(REPO_ROOT, "configs", "gen.yaml"))
    ap.add_argument("--data-config", default=os.path.join(REPO_ROOT, "configs", "data.yaml"))
    ap.add_argument("--eval-config", default=os.path.join(REPO_ROOT, "configs", "eval.yaml"))
    ap.add_argument("--manifest", default=os.path.join(REPO_ROOT, "data", "processed", "manifest.csv"))
    ap.add_argument("--synth-manifest", default=os.path.join(REPO_ROOT, "data", "synthetic", "manifest.csv"))
    ap.add_argument("--normalizer", default=os.path.join(REPO_ROOT, "data", "processed", "normalizer.json"))
    ap.add_argument("--ckpt", default=None,
                    help="Decoder ckpt for diversity-per-cond. Defaults to gen.yaml.")
    ap.add_argument("--output-dir", default=os.path.join(REPO_ROOT, "results"))
    ap.add_argument("--n-image-samples", type=int, default=None,
                    help="Override gen.yaml eval.n_samples_image_mmd.")
    ap.add_argument("--n-pointcloud-samples", type=int, default=None,
                    help="Override gen.yaml eval.n_samples_pointcloud_mmd.")
    ap.add_argument("--bootstrap-iters", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def _resolve_device(name: str) -> torch.device:
    name = (name or "auto").lower()
    if name == "cuda":
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    cfg = _load_yaml(args.gen_config)
    eval_cfg = cfg.get("eval", {})
    data_cfg = _load_yaml(args.data_config)
    max_range = float(data_cfg.get("max_range", 50.0))

    n_image = int(args.n_image_samples or eval_cfg.get("n_samples_image_mmd", 256))
    n_cloud = int(args.n_pointcloud_samples or eval_cfg.get("n_samples_pointcloud_mmd", 64))
    n_points = int(eval_cfg.get("n_points_per_cloud", 4096))
    bootstrap_iters = int(args.bootstrap_iters or eval_cfg.get("bootstrap_iters", 50))
    bandwidths = list(eval_cfg.get("bandwidth_factors", [0.5, 1.0, 2.0, 4.0, 8.0]))
    seed = int(args.seed)
    rng = np.random.default_rng(seed)

    # Manifests --------------------------------------------------------------
    if not os.path.exists(args.manifest):
        raise SystemExit(f"real manifest not found: {args.manifest}")
    if not os.path.exists(args.synth_manifest):
        raise SystemExit(f"synth manifest not found: {args.synth_manifest}; "
                         f"run scripts/05_generate.py first")
    df_real = pd.read_csv(args.manifest)
    df_real_train = df_real[df_real["split"] == "gan_train"].reset_index(drop=True)
    df_real_tier1 = df_real[df_real["split"] == "tier1_test"].reset_index(drop=True)
    df_synth = pd.read_csv(args.synth_manifest).reset_index(drop=True)
    if df_real_train.empty:
        raise SystemExit("no gan_train rows in real manifest")
    if df_synth.empty:
        raise SystemExit("synth manifest has 0 rows")

    # Sample frames ----------------------------------------------------------
    print(f"=== Phase-4 quality gate ===")
    print(f"real gan_train : {len(df_real_train)} frames")
    print(f"synth          : {len(df_synth)} frames")
    print(f"sampling {n_image} per side for image MMD ...")
    df_real_img = _sample_rows(df_real_train, n_image, rng)
    df_synth_img = _sample_rows(df_synth, n_image, rng)

    real_imgs = _stack_images(df_real_img["range_path"].tolist(), max_range, normalize=True)
    synth_imgs = _stack_images(df_synth_img["range_path"].tolist(), max_range, normalize=True)
    real_bins = [int(b) for b in df_real_img["bin_id"].tolist()]
    synth_bins = [int(b) for b in df_synth_img["bin_id"].tolist()]
    b_rare = set(load_b_rare(args.eval_config))

    # Image-space + per-bin --------------------------------------------------
    print("computing image MMD + bootstrap baseline ...")
    res, _all_per_bin = _compute_image_metrics(
        real_imgs, synth_imgs, real_bins, synth_bins, b_rare,
        bandwidth_factors=bandwidths,
        bootstrap_iters=bootstrap_iters,
        rng=rng,
    )

    # Per-bin rare (against Tier-1 held-out frames) -------------------------
    print(f"computing per-bin rare MMD against Tier-1 ({len(df_real_tier1)} frames) ...")
    res = _compute_perbin_rare_mmd(
        res, df_real_tier1, df_synth,
        max_range=max_range,
        bandwidth_factors=bandwidths,
        rng=rng,
    )

    # Point-cloud ------------------------------------------------------------
    print(f"computing point-cloud MMD on {n_cloud} per side, {n_points} pts each ...")
    df_real_pc = _sample_rows(df_real_train, n_cloud, rng)
    df_synth_pc = _sample_rows(df_synth, n_cloud, rng)
    res = _compute_pointcloud_metric(
        res,
        df_real_pc["range_path"].tolist(),
        df_synth_pc["range_path"].tolist(),
        bandwidth_factors=bandwidths,
        n_points=n_points,
        bootstrap_iters=max(8, bootstrap_iters // 4),
        rng=rng,
    )

    # Diversity --------------------------------------------------------------
    ckpt_path = args.ckpt or _resolve_repo_path(cfg.get("ckpt", "runs/gan_seed0/best.pth"))
    if not os.path.exists(ckpt_path):
        raise SystemExit(f"checkpoint not found: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_cfg = state.get("config", {})
    latent_dim = int(state_cfg.get("latent_dim", 128))
    cond_dim = int(state_cfg.get("cond_dim", 2))
    device = _resolve_device(args.device)
    decoder = Decoder(latent=latent_dim, cond_dim=cond_dim).to(device).eval()
    decoder.load_state_dict(state["decoder"])

    norm = CondNormalizer.load(args.normalizer)
    n_div = min(64, len(df_synth))
    df_synth_div = _sample_rows(df_synth, n_div, rng)
    cond_z = torch.from_numpy(
        norm.transform(df_synth_div["vx"].to_numpy(), df_synth_div["omega"].to_numpy())
    ).float()

    print(f"computing diversity-per-cond on {n_div} conds ...")
    res = _compute_diversity(res, decoder, cond_z, real_imgs,
                             latent_dim=latent_dim,
                             n_z_samples=8,
                             device=device)

    # Gates ------------------------------------------------------------------
    gates = evaluate_gates(res, cfg)

    # Output -----------------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)
    suite_csv = os.path.join(args.output_dir, "mmd_suite.csv")
    perbin_csv = os.path.join(args.output_dir, "phase4_perbin_mmd.csv")
    gates_json = os.path.join(args.output_dir, "phase4_gates.json")

    pd.DataFrame(res.to_rows()).to_csv(suite_csv, index=False)
    perbin_rows = (
        [{"bin_id": int(b), "value": float(v), "kind": "nominal"}
         for b, v in res.per_bin_mmd_nominal]
        + [{"bin_id": int(b), "value": float(v), "kind": "rare"}
           for b, v in res.per_bin_mmd_rare]
    )
    pd.DataFrame(perbin_rows).to_csv(perbin_csv, index=False)

    summary = {
        "ckpt": ckpt_path,
        "n_image_samples": n_image,
        "n_pointcloud_samples": n_cloud,
        "bootstrap_iters": bootstrap_iters,
        "metrics": {
            "image_mmd": res.image_mmd,
            "image_mmd_baseline_mean": res.image_mmd_baseline_mean,
            "image_mmd_baseline_p95": res.image_mmd_baseline_p95,
            "pointcloud_mmd": res.pointcloud_mmd,
            "pointcloud_mmd_baseline_p95": res.pointcloud_mmd_baseline_p95,
            "diversity_ratio": res.diversity_ratio,
            "synth_diversity_variance": res.synth_diversity_variance,
            "real_pixel_variance": res.real_pixel_variance,
            "n_per_bin_nominal": len(res.per_bin_mmd_nominal),
            "n_per_bin_rare": len(res.per_bin_mmd_rare),
        },
        "gates": gates.to_dict(),
    }
    with open(gates_json, "w") as f:
        json.dump(summary, f, indent=2)

    # Human-readable print ---------------------------------------------------
    print("\n=== Phase-4 gate report ===")
    def _fmt(g: dict[str, Any], name: str) -> str:
        if not g.get("gated", True):
            return f"  {name:<28s}  {'(reported)':>14s}    -- {g.get('reason', '')}"
        passed = g.get("passed", False)
        tag = "PASS" if passed else "FAIL"
        v = g.get("value", g.get("median_value", float("nan")))
        ratio = g.get("ratio", g.get("median_ratio", float("nan")))
        m = g.get("multiplier", float("nan"))
        return f"  {name:<28s}  [{tag}]  value={v:.6f}  ratio={ratio:.3f}  (cap = {m})"
    print(_fmt(gates.unconditional_mmd, "unconditional_image_mmd"))
    print(_fmt(gates.per_bin_nominal_mmd, "per_bin_nominal_mmd"))
    print(_fmt(gates.per_bin_rare_mmd, "per_bin_rare_mmd"))
    print(_fmt(gates.pointcloud_mmd, "pointcloud_mmd"))
    div_passed = gates.diversity["passed"]
    print(f"  {'diversity_ratio':<28s}  [{'PASS' if div_passed else 'FAIL'}]  "
          f"value={gates.diversity['value']:.4f}  "
          f"floor={gates.diversity['floor_ratio']:.2f}  "
          f"real_pix_var={gates.diversity['real_pixel_variance']:.4f}  "
          f"synth_div_var={gates.diversity['synth_diversity_variance']:.4f}")
    overall = "ALL GATES PASSED" if gates.all_gates_passed else "GATE FAILURE(S)"
    print(f"\n[{overall}]   wrote -> {suite_csv}")
    print(f"                          -> {perbin_csv}")
    print(f"                          -> {gates_json}")
    return 0 if gates.all_gates_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
