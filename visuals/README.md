# brob-synth Visualization Pipeline

This directory contains the publication-grade visualization stack for the brob-synth thesis.

## Quick Start

Run individual modules via the CLI:

```bash
python scripts/90_visuals.py hero
python scripts/90_visuals.py range_panels
python scripts/90_visuals.py pointclouds
python scripts/90_visuals.py mmd
python scripts/90_visuals.py tiers
python scripts/90_visuals.py trajectories
python scripts/90_visuals.py architecture
python scripts/90_visuals.py animations
```

## Inputs and Prerequisites

Common inputs (expected at repo-relative paths):
- Real manifest: `data/processed/manifest.csv` (must include `range_path`, `vx`, `omega`, `bin_id`, `env`, `traj`, `frame_id`).
- Synthetic manifest (for synth comparisons): `data/synthetic/manifest.csv`.
- Conditioning normalizer: `data/processed/normalizer.json`.
- GAN checkpoint: `runs/gan_seed0/best.pth`.
- Results CSVs (tier plots): `results/tier1_b_rare_aggregate.csv`, `results/tier1_per_bin_summary.csv`,
  `results/tier1_perframe.csv`, `results/tier2_summary.csv`, `results/tier2_per_frame_loss.csv`.

Config inputs:
- `configs/eval.yaml` provides `edge_case_region` for the hero figure.
- `configs/data.yaml` provides `pose_dt` for trajectory integration.

## Output Locations

- Hero figure: `results/figures/hero_kinematic_distribution.{png,pdf,svg}`
- Range panels: `results/figures/range_panels/panel_*.png`
- Point clouds: `results/figures/pointclouds/cloud_*.png`
- MMD failure: `results/figures/mmd_failure.{png,pdf,svg}`
- Tier results: `results/figures/tier1_brare_aggregate.*`, `tier1_per_bin_heatmap.*`, `tier2_summary.*`,
  `tier2_seed_consistency.*`, `tier_violin.*`
- Trajectories: `results/figures/trajectories/traj_*.{png,pdf,svg}`
- Architecture: `results/figures/architecture_*.{png,pdf,svg}`
- Animations: `results/figures/animations/*.mp4`

## How to Interpret Each Visual

### Hero kinematic distribution (`hero`)
- What it shows: 2D histogram of `vx` vs `omega` with smoothed density and contour lines.
- Grid lines: discrete bin edges from the bin spec.
- Highlighted bins: B_rare bins outlined in accent color.
- Dashed rectangle: `edge_case_region` from `configs/eval.yaml`.
- Interpretation: denser regions indicate frequently observed motion; outlined bins flag rare conditions
  and the dashed region marks the evaluation focus for edge-case behavior.

### Range image panels (`range_panels`)
- What it shows: 2x2 panel of (Real, Reconstruction, Synth with matched cond, Synth with random cond).
- Title: conditioning values (`vx`, `omega`) for the real sample (denormalized).
- Interpretation:
  - Real vs Reconstruction: reconstruction fidelity for a specific frame.
  - Synth (matched cond): how well the generator respects conditioning when sampling.
  - Synth (random cond): diversity and failure modes when conditioning differs.
  - Range colors map normalized distance: darker = lower normalized range; lighter = higher.

### Point clouds (`pointclouds`)
- What it shows: 3D point cloud reconstructed from a range image using projection config.
- Color: depth-based coloring (farther points tend to shift toward lighter hues).
- Interpretation: qualitative geometry fidelity and occlusion structure; useful for spotting artifacts
  that are less visible in 2D range images.

### MMD failure figure (`mmd`)
- Top row: pixel value distribution, zero-return ratio, and gradient magnitude histogram.
- Bottom row: example real/synth images and an overlay of center crops.
- Interpretation: highlights the failure mode where global geometry aligns but texture/surface
  detail is smoothed. The gradient histogram is the key texture proxy; lower gradients in
  synth indicate over-smoothing.

### Tier results (`tiers`)
- `tier1_brare_aggregate`: bar chart of mean loss for rare bins across training configs.
- `tier1_per_bin_heatmap`: heatmap of loss per (vx, omega) bin.
- `tier2_summary`: mean loss with confidence interval across environments (generalization).
- `tier2_seed_consistency`: rolling per-frame loss by seed, revealing stability across runs.
- `tier_violin`: per-frame loss distribution across Tier-1 and Tier-2.
- Interpretation: lower loss is better; spread indicates stability/variance across seeds
  and environments; heatmap isolates motion regimes that remain challenging.

### Trajectories (`trajectories`)
- What it shows: integrated paths from velocity logs, one trajectory per environment.
- Three outputs per trajectory:
  - Speed-colored path with start/end markers.
  - |omega|-colored path to show turn intensity.
  - Rare-bin occupancy overlay (coolwarm): highlights where the path visits rare bins.
- Interpretation: shows whether rare motion regimes are reached and how they co-occur
  with high speed or sharp turning.

### Architecture diagrams (`architecture`)
- `architecture_gan`: CVAE-WGAN flow from range image → latent → synth with critic branch.
- `architecture_policy`: policy inference from range image → CNN → control output.
- `architecture_pipeline`: end-to-end synthesis pipeline (LiDAR → projection → GAN → policy).
- `architecture_ros`: deployment loop (Gazebo → ROS2 → policy node → actuation).
- Interpretation: these are schematic block diagrams for the thesis, not empirical results;
  they summarize module wiring and dataflow.

### Animations (`animations`)
- `latent_interp.mp4`: interpolate latent `z` with fixed conditioning.
  - Interpretation: shows texture/geometry morphing while kinematics stay fixed.
- `cond_interp.mp4`: interpolate conditioning with fixed latent.
  - Interpretation: shows how the generator responds to changing kinematics.

## Dependencies

Required (already used in the repo):
- matplotlib, numpy, pandas, scipy, open3d, opencv-python

Added for animations:
- imageio, imageio-ffmpeg

## Notes

- All Matplotlib exports default to 300 DPI with vector-friendly settings.
- Use `visuals/style.py` to control theme/typography.
- Ensure GAN checkpoints exist at `runs/gan_seed0/best.pth` for range panels/animations.

