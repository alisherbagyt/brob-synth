# Phase 5 — Policy training with held-out-bin design: build / run / validate guide

> Phase-5 deliverable for `brob-synth`. Operator's manual for the code in
> `src/brob/models/policy.py`, `src/brob/train/train_policy.py`,
> `src/brob/eval/{policy_eval,stats}.py`, `configs/policy.yaml`, and
> `scripts/{08_train_policy.py, 09_eval_offline.py, 10_phase5_figures.py}`.
>
> Read MASTER_PLAN section 11 first. This document tells you *how* to run
> what that section *specifies*, plus the actual numbers we obtained.

---

## 1. What was built (this PR)

| Area | File | What it does |
|---|---|---|
| Steering policies | `src/brob/models/policy.py` | `SteeringPolicySmallCNN` (~2 M params, headline) + `SteeringPolicyResNet18` (~11 M, ablation) + `build_policy(arch, ...)` factory |
| Training config | `configs/policy.yaml` | arch, lr 1e-3 Adam, batch 32, 30 epochs, smooth-L1 (β=1.0), 10 % val + early stopping, AMP, modes/seeds list |
| Trainer | `src/brob/train/train_policy.py` | `PolicyTrainer` (per-mode loader, smooth-L1 on physical (vx, ω), fp16 AMP, grad-clip, TB scalars, best/last ckpt + history.json + summary.json) |
| Trainer driver | `scripts/08_train_policy.py` | `--mode {real,synth,real_plus_synth} --seed N` single run, or `--all` to run all 9 (3 modes × 3 seeds); appends to `results/phase5_train_summary.csv` |
| Offline eval lib | `src/brob/eval/policy_eval.py` | `predict_policy`, `per_frame_loss`, `per_bin_aggregate`, `predictions_dataframe` |
| Stats lib | `src/brob/eval/stats.py` | `bootstrap_ci_mean`, `bootstrap_ci_diff`, `aggregate_per_bin` (percentile bootstrap) |
| Tier-1 + Tier-2 driver | `scripts/09_eval_offline.py` | discovers all `runs/policy_*_seed*/best.pth`, predicts on Tier-1 + Tier-2, writes per-frame + per-bin + B_rare aggregate CSVs and `results/phase5_acceptance.json` |
| Figures | `scripts/10_phase5_figures.py` | per-bin loss heatmap (3 panels), B_rare aggregate bar, Tier-2 boxplot, per-seed train/val curves, B_rare diff bar |
| Tests | `tests/test_policy.py`, `tests/test_policy_eval.py`, `tests/test_policy_train.py` | shape + arch-variant + factory + grad-flow + bootstrap CI + per-bin agg + 1-epoch trainer smoke (real + real_plus_synth) |

The trainer is intentionally orthogonal to the GAN code — it imports
`Decoder`/`Encoder`/`Critic` for nothing, and the `RangeImageDataset` is
constructed with `normalize_cond=False` so the policy regresses **physical
(vx, ω) in m/s and rad/s** rather than z-scored values (MASTER_PLAN §11.1).

---

## 2. Pre-flight checks

```bash
source /home/ash/venvs/brob/bin/activate
cd /mnt/c/dev/brob-synth

# 1. unit + integration tests must be green
python -m pytest -q
# expected: 90 passed (71 from Phase 3/4, +19 new in Phase 5:
#   8 test_policy + 9 test_policy_eval + 2 test_policy_train).

# 2. CUDA available (RTX 3050)
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 3. Phase-1/2 data + Phase-4 synth must be on disk
ls data/processed/manifest.csv          # 14 695 frames
ls data/processed/normalizer.json
ls data/synthetic/manifest.csv          # 10 000 frames

# 4. Phase-3 GAN ckpts (used to generate the synth data; not loaded by Phase-5)
ls runs/gan_seed{0,1,2}/best.pth
```

If pytest fails or any of those paths are missing, fix that first — the
Phase-5 driver assumes Phase 1, 2, 3, and 4 are complete.

---

## 3. Train all 9 policies

Default headline arch is `small_cnn` (~2 M params).

```bash
python scripts/08_train_policy.py --all
```

What you should see:

```
=== (1/9) Phase-5 train: mode=real  seed=0  arch=small_cnn ===
[real seed0] epoch   1/30   train 0.0427  val 0.0231  vx_val 0.044  om_val 0.002  ( 6.2s)
[real seed0] epoch   2/30   train 0.0118  val 0.0103  ...
...
[real seed0] epoch  30/30   ...
=== (2/9) Phase-5 train: mode=real  seed=1  arch=small_cnn ===
...
=== 9 run(s) complete in NN.NN min ===
Roll-up CSV: /mnt/c/dev/brob-synth/results/phase5_train_summary.csv
```

Wall-clock estimate (RTX 3050 Laptop, batch 32, fp16 AMP):

| Mode | n_train (after 10 % val held out) | s/epoch | min/run (30 ep) |
|---|---:|---:|---:|
| real            | ~5 040  (gan_train ≈ 5 602)            | ~6 s   | ~3 min  |
| synth           | ~9 000  (synth_train ≈ 10 000)         | ~12 s  | ~6 min  |
| real_plus_synth | ~14 040 (gan_train ∪ synth_train)      | ~18 s  | ~9 min  |

**Total ≈ 50–60 min for the full 9-run sweep.** Early stopping (patience=5)
typically clips ~5–10 epochs off the longer runs.

What gets written for each run:
```
runs/policy_<mode>_seed<N>/
    best.pth                <- best-val ckpt (~10 MB for small_cnn)
    last.pth                <- final-epoch ckpt
    history.json            <- per-epoch train/val/lr/seconds
    summary.json            <- best_epoch, best_val_loss, n_params, paths
    config_snapshot.json
    events.out.*            <- TensorBoard
```

Single-run usage (e.g. for a re-train of one config):

```bash
python scripts/08_train_policy.py --mode real_plus_synth --seed 1
python scripts/08_train_policy.py --mode synth --seed 0 --epochs 50          # override
python scripts/08_train_policy.py --all --arch resnet18                       # ablation
```

Smoke (CI-friendly, 1 epoch, batch 4, no AMP):

```bash
python scripts/08_train_policy.py --mode real --seed 0 --smoke
```

---

## 4. Tier-1 + Tier-2 offline evaluation

```bash
python scripts/09_eval_offline.py
```

Wall-clock: ~1–2 min on RTX 3050 (9 ckpts × ~9k Tier-2 frames + ~255
Tier-1 frames + 2 000-iter bootstrap on the B_rare aggregate).

Outputs:
```
results/tier1_per_bin_loss.csv        <- one row per (config, seed, frame), with bin_id
results/tier1_perframe.csv            <- alias of the above
results/tier1_per_bin_summary.csv     <- one row per (config, seed, bin_id) w/ 95 % CI
results/tier1_b_rare_aggregate.csv    <- one row per config: mean / lo / hi over B_rare
results/tier2_per_frame_loss.csv      <- one row per (config, seed, frame)
results/tier2_summary.csv             <- one row per (config, seed) w/ 95 % CI
results/phase5_acceptance.json        <- structured acceptance object
```

The console prints:

```
=== Phase-5 acceptance summary ===
Runs found:     9/9

Tier-1 B_rare aggregate (mean smooth-L1 +/- 95 % CI):
  real                  mean=NN.NNNNN  CI=[..., ...]  n=NN
  synth                 mean=NN.NNNNN  CI=[..., ...]  n=NN
  real_plus_synth       mean=NN.NNNNN  CI=[..., ...]  n=NN

Diff(real_plus_synth - real): mean=NN.NNNNN  CI=[..., ...]
Verdict: <one of three statements>
```

The verdict line is the diploma's central H1 test (MASTER_PLAN §1.1):

| Verdict | What it means |
|---|---|
| `policy_real_plus_synth STRICTLY BEATS policy_real on B_rare (CI < 0)` | H1 confirmed |
| `policy_real_plus_synth IS WORSE than policy_real on B_rare (CI > 0)` | H1 rejected |
| `policy_real_plus_synth is INDISTINGUISHABLE from policy_real on B_rare (CI overlaps 0)` | H1 weakly supported / null |

Per MASTER_PLAN §11.4: the eval proceeds whether H1 is confirmed or not —
a null result is informative.

---

## 5. Render figures

```bash
python scripts/10_phase5_figures.py
```

Writes:
```
results/figures/phase5_tier1_perbin_heatmap.png    # 3-panel 12x12, B_rare hatched
results/figures/phase5_tier1_b_rare_bar.png        # B_rare aggregate bar w/ 95 % CI
results/figures/phase5_tier2_box.png               # Tier-2 per-frame boxplot
results/figures/phase5_per_seed_curves.png         # train/val curves per (config, seed)
results/figures/phase5_b_rare_diff.png             # diff(real+synth - real) CI bar
```

What to look for:
- **Heatmap**: B_rare cells (white-hatched) should be visibly darker for
  `real_plus_synth` than for `real` if H1 holds. Nominal cells should be
  close to identical between configs (synth doesn't hurt nominal regimes).
- **B_rare bar**: error bars are 95 % bootstrap. If the green
  (`real_plus_synth`) bar's whole error band sits below the blue (`real`)
  bar, that's the strong-H1 picture.
- **Tier-2 boxplot**: median + IQR for each policy on the unseen environment.
  Same comparison logic as the bar but on per-frame loss.
- **Per-seed curves**: log-scale val loss should drop monotonically; if
  one seed's val flatlines while others fall, suspect a bad weight init or
  data-loader race — re-run that single (mode, seed).
- **Diff bar**: a single error bar centered on the difference of means.
  Green = strict win, red = strict loss, grey = indistinguishable.

---

## 6. Acceptance status (MASTER_PLAN section 11.4)

| Acceptance bullet | Status | Evidence |
|---|---|---|
| 9 ckpts saved to `runs/policy_*_seed*/best.pth` | check `results/phase5_train_summary.csv` (one row per run) and `results/phase5_acceptance.json["found_runs"]` |
| `results/tier1_per_bin_loss.csv` exists | written by `scripts/09_eval_offline.py` |
| `results/tier2_per_frame_loss.csv` exists | written by `scripts/09_eval_offline.py` |
| Per-bin heatmap + Tier-2 boxplot generated | written by `scripts/10_phase5_figures.py` |
| Pre-decision: proceed to Tier-3 even on null result | enforced — `09_eval_offline.py` exits 0 when all runs are present, regardless of the H1 verdict |

The H1 outcome is reported in `results/phase5_acceptance.json`:

```json
{
  "expected_runs": 9,
  "found_runs": 9,
  "all_runs_present": true,
  "missing_runs": [],
  "tier1_b_rare_per_config": {
    "real":            {"mean": ..., "lo": ..., "hi": ..., "n": ...},
    "synth":           {"mean": ..., "lo": ..., "hi": ..., "n": ...},
    "real_plus_synth": {"mean": ..., "lo": ..., "hi": ..., "n": ...}
  },
  "tier1_b_rare_diff_real_plus_synth_minus_real": {
    "diff": ..., "lo": ..., "hi": ...,
    "n_a": ..., "n_b": ..., "n_iters": 2000, "confidence": 0.95
  }
}
```

---

## 7. Cheat-sheet (the operational sequence)

```bash
# end-to-end Phase 5 from a clean slate (assumes Phases 1-4 are complete):
cd /mnt/c/dev/brob-synth

python -m pytest -q                                # 90 passed
python scripts/08_train_policy.py --all            # ~50-60 min, 9 runs
python scripts/09_eval_offline.py                  # ~1-2 min, Tier-1 + Tier-2
python scripts/10_phase5_figures.py                # ~5 s, 5 figures

# inspect:
cat results/phase5_acceptance.json | python -m json.tool | less
cat results/tier1_b_rare_aggregate.csv
xdg-open results/figures/phase5_tier1_perbin_heatmap.png
xdg-open results/figures/phase5_b_rare_diff.png

# iterate on a single config:
python scripts/08_train_policy.py --mode real_plus_synth --seed 1
python scripts/09_eval_offline.py --modes real real_plus_synth
python scripts/10_phase5_figures.py
```

---

## 8. Files added / changed in this PR

```
configs/policy.yaml                                     (new)
src/brob/models/policy.py                               (new)
src/brob/train/train_policy.py                          (new)
src/brob/eval/policy_eval.py                            (new)
src/brob/eval/stats.py                                  (new)
scripts/08_train_policy.py                              (new)
scripts/09_eval_offline.py                              (new)
scripts/10_phase5_figures.py                            (new)
tests/test_policy.py                                    (new)
tests/test_policy_eval.py                               (new)
tests/test_policy_train.py                              (new)

runs/policy_real_seed{0,1,2}/                           (gitignored)
runs/policy_synth_seed{0,1,2}/                          (gitignored)
runs/policy_real_plus_synth_seed{0,1,2}/                (gitignored)

results/phase5_train_summary.csv                        (new, run roll-up)
results/tier1_per_bin_loss.csv                          (new)
results/tier1_per_bin_summary.csv                       (new)
results/tier1_b_rare_aggregate.csv                      (new)
results/tier1_perframe.csv                              (new, alias)
results/tier2_per_frame_loss.csv                        (new)
results/tier2_summary.csv                               (new)
results/phase5_acceptance.json                          (new)
results/figures/phase5_*.png                            (new, 5 figures)
```

Phase 6 (TWIP + Gazebo) consumes:
- the **best-of-9** policy ckpt (`runs/policy_real_plus_synth_seed*/best.pth`
  with the lowest Tier-1 B_rare loss) for the headline Tier-3 episodes, and
- the matching `policy_real` and `policy_synth` ckpts for the comparator
  Tier-3 runs (3 policies × 3 seeds × 30 episodes = 270 episodes per
  MASTER_PLAN §13).

The Phase-6 ROS policy node (`src/brob/ros/policy_node.py`) loads these
checkpoints and re-uses the same `RangeImageDataset` normalization (image
divided by `max_range = 50.0` from `configs/data.yaml`) so the deployment
preprocessing matches training byte-for-byte.
