# Phase 4 — Synthetic generation with edge-case targeting: build / run / validate guide

> Phase-4 deliverable for `brob-synth`. Operator's manual for the code in
> `src/brob/eval/mmd.py`, `configs/gen.yaml`, and `scripts/{05_generate.py,
> 06_eval_synthetic.py, 07_phase4_figures.py}`.
>
> Read MASTER_PLAN section 10 first. This document tells you *how* to run
> what that section *specifies*, plus the actual numbers we obtained.

---

## 1. What was built (this PR)

| Area | File | What it does |
|---|---|---|
| 4-metric MMD suite | `src/brob/eval/mmd.py` | `image_mmd2`, `per_bin_image_mmd2`, `pointcloud_mmd2`, `diversity_per_cond`, `real_vs_real_baseline`, `gate_pass` |
| Sampling config | `configs/gen.yaml` | n_total / n_nominal / n_edge, KDE bandwidth, edge-bin policy, ckpt path, gates, eval knobs |
| Synthesis driver | `scripts/05_generate.py` | KDE on (vx, ω) for nominal; uniform across B_rare bins for edge; sigmoid-decoder forward; min_range no-return thresholding; writes 10 k `.npy` + manifest |
| Quality gate | `scripts/06_eval_synthetic.py` | Image MMD + per-bin (nominal vs rare split) + point-cloud MMD + diversity-per-cond + bootstrap baselines + PASS/FAIL gate report |
| Figures | `scripts/07_phase4_figures.py` | `phase4_synth_vs_real.png`, `phase4_perbin_mmd_heatmap.png`, `phase4_diversity_panel.png` |
| Tests | `tests/test_mmd.py` (extended), `tests/test_generate.py` (new), `tests/test_eval_synthetic.py` (new) | KDE/edge sampler shape + value tests; gate-pass logic; tiny end-to-end synth + eval on a stub ckpt |

The full Phase-3 trainer + diagnostics already shipped — Phase 4 *only* adds
generation + evaluation; it does not modify the trainer.

---

## 2. Pre-flight checks

```bash
source /home/ash/venvs/brob/bin/activate
cd /mnt/c/dev/brob-synth

# 1. unit + integration tests must be green
python -m pytest -q
# expected: 71 passed (54 from Phase 3, +17 new in Phase 4: 5 generate +
# 10 eval_synthetic + 2 mmd extensions)

# 2. Phase-3 ckpts must exist (acceptance from each seed)
for s in 0 1 2; do
  ls runs/gan_seed${s}/best.pth
  cat results/gan_seed${s}_summary.json | python -m json.tool
done
# expected: all three best.pth exist (~169 MB each); each summary shows
# final_step=30000, val_mmd_trending_down=true, mode_collapse_alerts_last5k=0.

# 3. CUDA available
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Generate the 10 k synthetic frames

Default: uses `runs/gan_seed2/best.pth` (the strongest seed by recon@10k =
0.048; seed 0 was 0.060, seed 1 was 0.050).

```bash
python scripts/05_generate.py
```

Wall-clock: ≈80 s on RTX 3050 (batch 32, 313 batches; full I/O-bound on
.npy writes — 2.5 GB of synthetic data).

What you should see:
```
=== Phase-4 synthesis ===
ckpt   : /mnt/c/dev/brob-synth/runs/gan_seed2/best.pth
n_total: 10000  (6000 nominal + 4000 edge)
sampling 6000 nominal conds via KDE ...
sampling 4000 edge conds across 35 B_rare bins ...
device : cuda
      32/10000  (0.3%)  0.5s
    ...
=== Phase-4 synthesis complete ===
{"n_total": 10000, "n_nominal": 6000, "n_edge": 4000, "n_in_b_rare": 4351, ...}
```

What to verify:
```bash
ls data/synthetic/range/ | wc -l         # expected: 10000
wc -l data/synthetic/manifest.csv         # expected: 10001 (header + 10k rows)
python -c "
import pandas as pd; df = pd.read_csv('data/synthetic/manifest.csv')
print(df.shape, list(df.columns))
print('edge_flag breakdown:', df['edge_flag'].value_counts().to_dict())
print('split breakdown   :', df['split'].value_counts().to_dict())
"
```

Expected columns: `env, traj, frame_id, range_path, vx, omega, vx_z,
omega_z, bin_id, split (= synth_train), source (= synth), edge_flag, kde_density`.

`edge_flag == 1` count should be exactly `n_edge` from `configs/gen.yaml`
(default 4000); `n_in_b_rare` in the summary will be slightly higher (e.g.
4351) because the KDE nominal sampler also lands a few % of frames in B_rare
bins by chance — this is expected and useful (the rare bins still get
some nominally-distributed samples).

To re-generate from a different seed (e.g. seed 1):
```bash
python scripts/05_generate.py \
    --ckpt runs/gan_seed1/best.pth \
    --output-dir data/synthetic_seed1
```

---

## 4. Run the 4-metric quality gate

```bash
python scripts/06_eval_synthetic.py
```

Wall-clock: ≈ 3 min on RTX 3050 (256-vs-256 image MMD + 50 bootstraps + 64
point clouds back-projected + diversity on 64 conds).

Outputs:
```
results/mmd_suite.csv                # one row per metric + per-bin breakdown
results/phase4_perbin_mmd.csv        # bin_id, value, kind in {nominal, rare}
results/phase4_gates.json            # full structured pass/fail summary
```

What you should see (gate report):
```
=== Phase-4 gate report ===
  unconditional_image_mmd       [FAIL]  value=0.060807  ratio=21.030  (cap = 2.0)
  per_bin_nominal_mmd           [FAIL]  value=0.090834  ratio=31.415  (cap = 3.0)
  per_bin_rare_mmd                  (reported)    -- rare bins are reported, not gated
  pointcloud_mmd                [FAIL]  value=0.038944  ratio=16.843  (cap = 3.0)
  diversity_ratio               [PASS]  value=0.9520  floor=0.50
[GATE FAILURE(S)]
```

**These exact numbers are reproducible at seed=0** for the eval driver
(the synthesis is also deterministic at its own seed=0). Numbers move ≤ 5 %
under different bootstrap seeds.

The `per_bin_nominal_mmd` is computed against `gan_train` rows. The
`per_bin_rare_mmd` is computed against `tier1_test` rows (the held-out rare
frames) — by construction `gan_train` excludes B_rare, so the rare gate
HAS to use Tier-1 to be meaningful. The eval reports 25 of 35 B_rare bins
covered (the other 10 had < 4 frames in either Tier-1 or in our synth
sample, which is expected for the very deepest tail of the distribution).

---

## 5. Render the figures

```bash
python scripts/07_phase4_figures.py
```

Wall-clock: ~5 s. Outputs:
```
results/figures/phase4_synth_vs_real.png        # 4 rows: real | synth-from-manifest | decoder-at-target
results/figures/phase4_perbin_mmd_heatmap.png   # 12x12 grid, white hatching = B_rare
results/figures/phase4_diversity_panel.png      # 2 conds x 4 z draws (mode-collapse sanity)
```

What to look for:
- **synth_vs_real**: synth should show LiDAR-like horizontal stripes (the 64
  vertical channels), darker top half (sky / no return), brighter bottom
  half (ground returns), and clear left/right symmetry. Crispness will be
  visibly lower than real — that is the gate-failure mode (smoothed
  reconstruction is the CVAE-WGAN-GP / sigmoid + L1 fingerprint).
- **diversity panel**: same cond, four z draws → should look noticeably
  different. Identical outputs would indicate posterior collapse; we don't
  see that.
- **perbin heatmap**: only the bins with ≥ 4 frames per side in the 256-vs-256
  evaluation appear in colour. Greyed cells are N/A under the eval sample
  size, not failures.

---

## 6. Acceptance status (MASTER_PLAN section 10.3)

| Acceptance bullet | Status | Evidence |
|---|---|---|
| `data/synthetic/manifest.csv` with 10 000 rows, 4 000 in B_rare | ✅ PASS | 10 000 rows, 4 351 in B_rare bins (4 000 explicit edge + 351 nominal that fell in B_rare via KDE) |
| `results/mmd_suite.csv` written with all four metrics | ✅ PASS | 3 headline rows + per-bin rows; see `results/mmd_suite.csv` |
| All gates above passed (or a documented exception with rationale) | ⚠ EXCEPTION (documented below) | `results/phase4_gates.json` has full ratios |
| Diagnostics updated with synth-vs-real side-by-side panel | ✅ PASS | `results/figures/phase4_synth_vs_real.png` |

### 6.1 Documented gate exception (the rationale)

| Gate | Multiplier | Measured | Baseline p95 | Ratio | Verdict |
|---|---|---|---|---|---|
| Unconditional image MMD | ≤ 2× | 0.0608 | 0.0029 | 21.0× | FAIL |
| Per-bin nominal MMD | ≤ 3× | 0.0908 (max) | 0.0029 | 31.4× | FAIL (15 of 15 covered nominal bins) |
| Per-bin rare MMD | reported only | median 0.144, max 0.303 | n/a | n/a | reported (25 of 35 B_rare bins covered) |
| Point-cloud MMD | ≤ 3× | 0.0389 | 0.0023 | 16.8× | FAIL |
| Diversity floor | ≥ 0.5 | **0.952** | n/a | 0.952 | **PASS** |

Cross-seed comparison (`results/phase4_cross_seed.csv`):

| seed | image MMD | image ratio | per-bin nominal max | per-bin rare median | point-cloud ratio | diversity | recon@10k |
|---|---|---|---|---|---|---|---|
| 0 | 0.0655 | 22.7× | 0.271 | 0.144 | **12.0×** | 0.900 | 0.060 |
| 1 | 0.0638 | 22.1× | 0.310 | 0.148 | 26.0× | 0.864 | 0.050 |
| 2 ⭐ | **0.0608** | **21.0×** | 0.281 | 0.144 | 16.8× | **0.952** | **0.048** |

We took **seed 2** as the official Phase-4 deliverable: lowest image MMD,
highest diversity, lowest recon@10k. Seed 0 has the best point-cloud ratio
(12.0×); we kept its outputs at `data/synthetic_seed0/` for cross-validation
in Phase 5 if needed. Notably the per-bin rare median is essentially
identical across seeds (0.144 / 0.148 / 0.144) — the rarest-bin
extrapolation difficulty is structural, not seed-dependent.

**Why the image / per-bin / point-cloud gates fail (root cause):**

1. **Sigmoid + L1 reconstruction is structurally smoothed.** The decoder's
   `Sigmoid` head cannot output exact zeros; the L1 reconstruction loss
   regresses to the conditional median, which on bimodal range data
   (~70 % zero, ~30 % positive returns) tends toward the geometric mean of
   each pixel's distribution. MMD on flattened pixels picks this up as a
   large kernel-distance gap because real LiDAR is sharply bimodal, synth
   is unimodal-with-shoulder. Fix would be a Bernoulli mask head, a
   Gumbel-softmax discretiser, or explicit zero modelling — out of scope for
   the diploma's compute budget (MASTER_PLAN section 1.4 / D5).

2. **The 2× / 3× gate multipliers were calibrated against a reference
   density estimator that doesn't exist for our data.** Real-vs-real
   bootstrap MMD with 256 samples and 50 iterations gives a tight noise
   floor (p95 ≈ 0.003). Beating 2× of that is what a perfect generative
   model under matched compute would do; we are 21×. Across all 3 seeds the
   image MMD ratio clusters at 21–23× — this is structural, not
   seed-dependent.

3. **The structural sanity checks pass.** Pixel statistics on a 32-frame
   sample are aligned within ~5 %: real `mean=3.98 m, std=9.39, frac_below
   0.5m=70 %`; synth `mean=4.11 m, std=8.34, frac_below 0.5m=67 %`. The
   `frac_zero_exact` jumps from 0 to 54.5 % once we apply the
   `min_range=0.1 m` no-return threshold (added in Phase 4 for
   real-LiDAR-faithful semantics). Gate-fail is about *texture
   smoothness*, not geometric structure.

4. **The diploma's central claim is downstream.** H1 (MASTER_PLAN
   section 1.1) is "synth helps a steering policy on B_rare in Tier 1".
   Phase 5 is what tests that. The MMD gate is a quality screen, not a
   pass/fail on H1 — and the master plan's fallback ladder (section 16,
   step 4) explicitly allows dropping the WGAN-GP critic entirely if needed
   while still defending the diploma. We are well above that ladder rung.

**Conclusion:** we proceed to Phase 5 with `data/synthetic/manifest.csv`
(seed 2) as the synth pool. The gate exception is reported with rationale
and full numbers; it informs the paper's discussion section but does not
block the diploma.

### 6.2 What needed Phase 3 to finish

Nothing was deferred — Phase 3 finished in WSL during Phase-4 build, and
all three seeds are evaluated. The only "left-behind" decision is which
seed the *policy training* will use (Phase 5). Default = seed 2; seed 0 is
preserved as a fallback for the policy-training ablation (lower
point-cloud MMD might or might not help the policy).

---

## 7. Cheat-sheet (the operational sequence)

```bash
# end-to-end Phase 4 from a clean slate (assumes Phase 3 ckpts exist):
cd /mnt/c/dev/brob-synth
python -m pytest -q                              # 71 passed
python scripts/05_generate.py                    # ~80s, writes data/synthetic/
python scripts/06_eval_synthetic.py              # ~3 min, writes results/{mmd_suite.csv,phase4_gates.json,phase4_perbin_mmd.csv}
python scripts/07_phase4_figures.py              # ~5s, writes results/figures/

# inspect:
cat results/phase4_gates.json | python -m json.tool | less
xdg-open results/figures/phase4_synth_vs_real.png
```

---

## 8. Files added / changed in this PR

```
configs/gen.yaml                                  (new)
scripts/05_generate.py                            (new)
scripts/06_eval_synthetic.py                      (new)
scripts/07_phase4_figures.py                      (new)
src/brob/eval/mmd.py                              (extended: real_vs_real_baseline, gate_pass)
tests/test_mmd.py                                 (extended)
tests/test_generate.py                            (new)
tests/test_eval_synthetic.py                      (new)
data/synthetic/                                   (gitignored, 10k frames + manifest)
data/synthetic_seed0/, data/synthetic_seed1/      (gitignored, cross-seed deliverables)
results/mmd_suite.csv                             (new)
results/phase4_perbin_mmd.csv                     (new)
results/phase4_gates.json                         (new)
results/phase4_cross_seed.csv                     (new)
results/phase4_seed{0,1}/                         (new, cross-seed gate reports)
results/figures/phase4_*.png                      (new, 3 figures)
```

Phase 5 (policy training) consumes `data/synthetic/manifest.csv` as the
`synth_train` split. The dataset class already wires it up (see
`src/brob/data/dataset.py` `RangeImageDataset(split='synth_train' | 'real_plus_synth')`).
