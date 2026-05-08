"""Visualization pipeline CLI for brob-synth."""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
src_path = os.path.join(REPO_ROOT, "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from visuals.animations import AnimationConfig, cond_interpolation, latent_interpolation  # noqa: E402
from visuals.architecture import DiagramConfig, generate_all as generate_arch  # noqa: E402
from visuals.hero_kinematic import HeroConfig, generate as generate_hero  # noqa: E402
from visuals.mmd_failure import MMDFailureConfig, generate as generate_mmd  # noqa: E402
from visuals.pointcloud import render_batch  # noqa: E402
from visuals.range_panels import PanelConfig, generate as generate_panels  # noqa: E402
from visuals.tier_results import TierConfig, generate_all as generate_tiers  # noqa: E402
from visuals.trajectories import TrajectoryConfig, generate as generate_traj  # noqa: E402
from visuals.paths import repo_root  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Visualization pipeline for brob-synth")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("hero")
    sub.add_parser("range_panels")
    sub.add_parser("pointclouds")
    sub.add_parser("mmd")
    sub.add_parser("tiers")
    sub.add_parser("trajectories")
    sub.add_parser("architecture")
    sub.add_parser("animations")

    return p


def main() -> int:
    args = build_parser().parse_args()

    root = repo_root()

    if args.cmd == "hero":
        cfg = HeroConfig(manifest_path=root / "data" / "processed" / "manifest.csv")
        generate_hero(cfg)
        return 0

    if args.cmd == "range_panels":
        cfg = PanelConfig(
            manifest_path=root / "data" / "processed" / "manifest.csv",
            synth_manifest_path=root / "data" / "synthetic" / "manifest.csv",
            normalizer_path=root / "data" / "processed" / "normalizer.json",
            gan_checkpoint=root / "runs" / "gan_seed0" / "best.pth",
        )
        generate_panels(cfg)
        return 0

    if args.cmd == "pointclouds":
        render_batch(root / "data" / "processed" / "manifest.csv", n=6)
        return 0

    if args.cmd == "mmd":
        cfg = MMDFailureConfig(
            real_manifest=root / "data" / "processed" / "manifest.csv",
            synth_manifest=root / "data" / "synthetic" / "manifest.csv",
        )
        generate_mmd(cfg)
        return 0

    if args.cmd == "tiers":
        generate_tiers(TierConfig())
        return 0

    if args.cmd == "trajectories":
        cfg = TrajectoryConfig(manifest_path=root / "data" / "processed" / "manifest.csv")
        generate_traj(cfg)
        return 0

    if args.cmd == "architecture":
        generate_arch(DiagramConfig())
        return 0

    if args.cmd == "animations":
        cfg = AnimationConfig(
            manifest_path=root / "data" / "processed" / "manifest.csv",
            normalizer_path=root / "data" / "processed" / "normalizer.json",
            gan_checkpoint=root / "runs" / "gan_seed0" / "best.pth",
        )
        latent_interpolation(cfg)
        cond_interpolation(cfg)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

