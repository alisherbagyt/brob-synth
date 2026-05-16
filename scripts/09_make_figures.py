"""Phase-8 canonical figure orchestrator (MASTER_PLAN section 14.4).

Re-generates every figure under `results/figures/` by dispatching to the
existing per-phase generators. This is the single entry point the paper /
slides cite — every figure in the diploma is either produced by this script
(transitively) or listed in `FIGURE_PROVENANCE.txt` as a documented manual
export.

Dispatch map (sub-scripts owned per phase):

    [P1] visuals/hero_kinematic.py       → hero_kinematic_distribution.{png,pdf,svg}
    [P2] visuals/trajectories.py         → trajectories/traj_*.{png,pdf,svg}
    [P3] scripts/05_gan_diagnostics.py   → gan_seed{0,1,2}_{curves,collapse,samples}.png
                                            gan_validation_*.png, gan_smoke_*.png
    [P4] scripts/07_phase4_figures.py    → phase4_synth_vs_real.png
                                            phase4_diversity_panel.png
                                            phase4_perbin_mmd_heatmap.png
         visuals/mmd_failure.py          → mmd_failure.{png,pdf,svg}
         visuals/range_panels.py         → range_panels/panel_*.png
    [P5] scripts/10_phase5_figures.py    → phase5_*.png
         visuals/tier_results.py         → tier1_*, tier2_*, tier_violin.{png,pdf,svg}
    [P6] visuals/architecture.py         → architecture_*.{png,pdf,svg}
    [P7] scripts/14_phase7_metrics.py    → phase7_*.png + phase7_trajectory_table.csv
    [extras] visuals/animations.py       → animations/{latent,cond}_interp.mp4

Subset selection:
    python scripts/09_make_figures.py                  # everything
    python scripts/09_make_figures.py --only phase7    # one phase
    python scripts/09_make_figures.py --skip animations
    python scripts/09_make_figures.py --dry-run        # print what would run

Each step is skipped (with a warning) if its required inputs are missing,
so partial-state repos still complete the steps they have artefacts for.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PY = sys.executable


@dataclass(frozen=True)
class Step:
    name: str           # e.g. "phase7"
    label: str          # human label for logs
    cmd: list[str]      # argv to subprocess.run
    requires: list[str] # files that must exist (relative to repo root)


def _exists(rel: str) -> bool:
    return os.path.exists(os.path.join(REPO_ROOT, rel))


def _gan_diag_steps() -> list[Step]:
    steps: list[Step] = []
    for tag in ("gan_seed0", "gan_seed1", "gan_seed2", "gan_validation"):
        log_dir = os.path.join("runs", tag)
        if not _exists(log_dir):
            continue
        steps.append(Step(
            name=f"gan_diag_{tag}",
            label=f"GAN diagnostics ({tag})",
            cmd=[PY, "scripts/05_gan_diagnostics.py",
                 "--log-dir", log_dir,
                 "--seed-tag", tag,
                 "--out-dir", "results/figures"],
            requires=[os.path.join(log_dir, "history.json")],
        ))
    return steps


def build_steps() -> list[Step]:
    steps: list[Step] = [
        Step("hero", "Hero kinematic distribution (Fig 4)",
             [PY, "scripts/90_visuals.py", "hero"],
             ["data/processed/manifest.csv", "configs/eval.yaml"]),

        Step("trajectories", "Trajectory panels",
             [PY, "scripts/90_visuals.py", "trajectories"],
             ["data/processed/manifest.csv", "configs/eval.yaml"]),

        Step("architecture", "Architecture diagrams (Fig 1)",
             [PY, "scripts/90_visuals.py", "architecture"],
             []),

        Step("range_panels", "Real vs synth range panels (Fig 2)",
             [PY, "scripts/90_visuals.py", "range_panels"],
             ["data/processed/manifest.csv",
              "data/synthetic/manifest.csv",
              "runs/gan_seed0/best.pth"]),

        Step("pointclouds", "Back-projected point cloud panels (Fig 3)",
             [PY, "scripts/90_visuals.py", "pointclouds"],
             ["data/processed/manifest.csv"]),

        Step("mmd", "MMD failure illustration",
             [PY, "scripts/90_visuals.py", "mmd"],
             ["data/processed/manifest.csv", "data/synthetic/manifest.csv"]),
    ]

    steps.extend(_gan_diag_steps())

    steps.extend([
        Step("phase4", "Phase-4 synth/real + diversity + per-bin MMD (Figs 5,7,13)",
             [PY, "scripts/07_phase4_figures.py"],
             ["results/phase4_perbin_mmd.csv"]),

        Step("phase5", "Phase-5 Tier-1/Tier-2 + per-seed curves (Figs 8,9,10)",
             [PY, "scripts/10_phase5_figures.py"],
             ["results/tier1_per_bin_summary.csv",
              "results/tier1_b_rare_aggregate.csv",
              "results/tier2_per_frame_loss.csv"]),

        Step("tiers", "Tier results (extra views: violin + seed consistency)",
             [PY, "scripts/90_visuals.py", "tiers"],
             ["results/tier1_perframe.csv", "results/tier2_per_frame_loss.csv"]),

        Step("phase7", "Phase-7 Tier-3 metrics + figures (Figs 11,12 input table)",
             [PY, "scripts/14_phase7_metrics.py", "--allow-partial"],
             ["results/tier3_episodes.csv"]),

        Step("animations", "Latent/conditional interpolation MP4s",
             [PY, "scripts/90_visuals.py", "animations"],
             ["data/processed/manifest.csv", "runs/gan_seed0/best.pth"]),
    ])

    return steps


def run_step(step: Step, *, dry_run: bool) -> int:
    missing = [r for r in step.requires if not _exists(r)]
    print(f"\n>>> {step.label}  [{step.name}]")
    print(f"    cmd: {shlex.join(step.cmd)}")
    if missing:
        print(f"    SKIP — missing inputs: {missing}")
        return 0
    if dry_run:
        return 0
    rc = subprocess.run(step.cmd, cwd=REPO_ROOT).returncode
    if rc != 0:
        print(f"    [warn] step '{step.name}' returned {rc}")
    return rc


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase-8 figure orchestrator")
    ap.add_argument("--only", nargs="*", default=None,
                    help="Run only these step names (see --list).")
    ap.add_argument("--skip", nargs="*", default=[],
                    help="Skip these step names.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print steps without executing.")
    ap.add_argument("--list", action="store_true",
                    help="List available steps and exit.")
    ap.add_argument("--strict", action="store_true",
                    help="Exit non-zero on any sub-step failure.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    steps = build_steps()

    if args.list:
        for s in steps:
            print(f"  {s.name:<22s}  {s.label}")
        return 0

    selected: list[Step] = []
    for s in steps:
        if args.only is not None and s.name not in args.only:
            continue
        if s.name in args.skip:
            continue
        selected.append(s)

    failures: list[str] = []
    for s in selected:
        rc = run_step(s, dry_run=args.dry_run)
        if rc != 0:
            failures.append(s.name)

    print("\n=== summary ===")
    print(f"  ran:    {len(selected)} step(s)")
    print(f"  failed: {failures or 'none'}")
    if failures and args.strict:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
