# Phase 3 — CVAE-WGAN-GP retraining: build / run / validate guide

> Phase-3 deliverable for `brob-synth`. This is the operator's manual for the
> code that lives in `src/brob/{models,losses,train,eval}/` and the scripts
> `scripts/04_train_gan.py` + `scripts/05_gan_diagnostics.py`.
>
> Read MASTER_PLAN section 9 first. This document tells you *how* to run
> what that section *specifies*.

---

## 1. What was built (this PR)

| Area | File | What it does |
|---|---|---|
| Trainer | `src/brob/train/train_gan.py` | Full Phase-3 trainer with KL warmup, diversity, validation MMD, mode/KL collapse monitors, best-ckpt tracking, history.json dump |
| Callbacks | `src/brob/train/callbacks.py` | `kl_warmup`, `KLCollapseMonitor`, `ModeCollapseMonitor`, `ValidationMMD`, `estimate_real_pixel_variance` |
| 4-metric MMD | `src/brob/eval/mmd.py` | `mmd2_unbiased`, `image_mmd2`, `per_bin_image_mmd2`, `pointcloud_mmd2`, `diversity_per_cond`, `four_metric_suite` |
| Driver | `scripts/04_train_gan.py` | CLI: `--seed`, `--smoke`, `--total-iters`, `--val-every`, `--log-dir` |
| Diagnostics | `scripts/05_gan_diagnostics.py` | Renders curves / collapse / samples PNGs and an acceptance JSON |
| Config | `configs/gan.yaml` | All Phase-3 hyperparameters (cond_dim=2, kl_warmup_steps=5000, β_div=0.05, val_every=1000, val_frames=256) |
| Tests | `tests/test_mmd.py`, `tests/test_callbacks.py`, `tests/test_gan_trainer.py` | 20 new tests, full suite is 54 |

What was deleted / replaced:
- The v1 30k-iter checkpoint at `runs/gan/ckpt_30000.pth` (decision D7).
- The old broken `scripts/02_train_gan.py` driver (now a deprecation shim
  that redirects to `04_train_gan.py`).

---

## 2. Pre-flight checks (run these first, in WSL `(brob)`)

```bash
# 0. activate env if not auto-activated by .bashrc
source /home/ash/venvs/brob/bin/activate
cd /mnt/c/dev/brob-synth

# 1. unit + integration tests must be green
python -m pytest -q
# expected: 54 passed

# 2. Phase-2 outputs must exist
ls data/processed/manifest.csv data/processed/normalizer.json
python -c "import pandas as pd; df=pd.read_csv('data/processed/manifest.csv'); print(df['split'].value_counts())"
# expected: gan_train ~5602, tier1_test ~255, tier2_test ~8838

# 3. CUDA must be available
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# expected: True NVIDIA GeForce RTX 3050 Laptop GPU

# 4. parameter budget sanity
python -c "
from brob.models.encoder import Encoder; from brob.models.decoder import Decoder; from brob.models.critic import Critic
total = sum(p.numel() for p in Encoder().parameters()) + sum(p.numel() for p in Decoder().parameters()) + sum(p.numel() for p in Critic().parameters())
print(f'{total/1e6:.2f} M params (budget < 20 M)')"
# expected: 14.09 M params
```

---

## 3. Smoke run (verifies wiring on real data, ~10 s)

The smoke path uses the same trainer code and the same Phase-2 dataset, with
deliberately small total_iters/val_every. It writes a `runs/gan_seed0` that
you can throw away afterwards.

```bash
rm -rf runs/gan_seed0 runs/gan_smoke
python scripts/04_train_gan.py --smoke --seed 0
```

What you should see:
- `=== Phase-3 CVAE-WGAN-GP ===`
- `device : cuda`
- `train frames: 5602    val frames: 255`
- A tqdm bar to step 8/8.
- A summary block ending with `last_ckpt: .../ckpt_8.pth`.

What to verify:
```bash
ls runs/gan_seed0/
# expected: best.pth ckpt_4.pth ckpt_8.pth config_snapshot.json events.out.tfevents... history.json

python -c "
import json
h = json.load(open('runs/gan_seed0/history.json'))
print('steps:', len(h['steps']))
print('val mmd points:', len(h['val_mmd_steps']))
print('val mmd sampled:', h['val_mmd_sampled'])"
# expected: steps 8, val mmd points 2, both finite floats > 0
```

If anything in this section fails, do NOT continue to Section 4.

---

## 4. Real Phase-3 training (the actual deliverable)

The real run is **3 seeds × 30 000 iterations**, each in its own log_dir.

### Throughput we measured

On the Phase-2 dataset (5602 frames, batch 8, RTX 3050 Laptop, Windows
11/WSL2) the trainer averages **~4 iter/s** after warm-up, including
validation MMD every 1000 steps and ckpts every 2000.

That gives **~125 minutes per seed**, ~6 hours for all three. The MASTER
PLAN's "10-12 hr per seed" estimate is conservative; you have margin.

### Commands

```bash
# Seed 0 (foreground, ~2 hr)
python scripts/04_train_gan.py --seed 0

# Seed 1 (overnight; redirect stdout so the tqdm output doesn't blow up the log)
nohup python scripts/04_train_gan.py --seed 1 > runs/gan_seed1.log 2>&1 &

# Seed 2 (after seed 1 finishes, or in parallel if you have spare VRAM headroom -- you don't on a 3050; run sequentially)
python scripts/04_train_gan.py --seed 2
```

`--seed N` automatically routes outputs to `runs/gan_seed{N}/`. Override with
`--log-dir` if you want a different name.

### TensorBoard

```bash
# In a separate WSL terminal
tensorboard --logdir runs/ --bind_all
# then on Windows, open http://localhost:6006
```

Charts to watch (in TensorBoard):
- `Loss/Critic` — should oscillate around 0 once warm.
- `Metrics/Recon_L1` — must drop below **0.05 by step 10 000** (acceptance gate).
- `Metrics/KL` — should stay **above 0.1** once warmup ends.
- `Schedule/beta_kl` — should ramp 0→0.1 linearly over the first 5 000 steps.
- `Val/Image_MMD2_sampled` — should trend down then plateau.
- `Monitors/ModeCollapseRatio` — should stay **above 0.01**.
- The 4-image grid `1_Real / 2_Recon / 3_Sampled_matched / 4_Sampled_random_cond`
  should show that varying the condition vector visibly changes the
  generated geometry (the conditional-response qualitative gate).

### Recovering from interruptions

The trainer doesn't auto-resume yet (intentional — Phase-3 is short enough).
If a run crashes:
1. Inspect the last checkpoint: `runs/gan_seedN/ckpt_<step>.pth`.
2. Restart with the same seed; the run will overwrite from step 1.
3. If you want to keep the partial run for diagnostics, mv it to
   `runs/gan_seedN_aborted/` first.

---

## 5. Acceptance check after each run

```bash
python scripts/05_gan_diagnostics.py --log-dir runs/gan_seed0 --seed-tag gan_seed0
python scripts/05_gan_diagnostics.py --log-dir runs/gan_seed1 --seed-tag gan_seed1
python scripts/05_gan_diagnostics.py --log-dir runs/gan_seed2 --seed-tag gan_seed2

cat results/gan_seed0_summary.json results/gan_seed1_summary.json results/gan_seed2_summary.json
```

Each `*_summary.json` reports:

| Field | Phase-3 acceptance criterion (MASTER_PLAN §9.5) |
|---|---|
| `recon_l1_at_step_10k` | **must be < 0.05** |
| `recon_l1_target_met` | **must be true** |
| `mode_collapse_alerts_last5k` | **must be 0** |
| `kl_collapse_alerts_total` | should taper to 0 after warmup; alerts during warm-up are normal |
| `val_mmd_trending_down` | **must be true** (or plateau) |
| `n_val_mmd_points` | should be ~30 (one per 1 000 steps) |

Figures to inspect:
- `results/figures/gan_seed{0,1,2}_curves.png` — six-panel loss curve grid.
- `results/figures/gan_seed{0,1,2}_collapse.png` — KL with alert markers.
- `results/figures/gan_seed{0,1,2}_samples.png` — real / recon / sampled @ matched / sampled @ random.

The samples panel is the qualitative gate: in the rightmost column the same
`z` is paired with a *random* condition; the geometry should look different
from the matched-cond column. If it doesn't, the network has ignored the
conditioning vector — do not advance to Phase 4.

---

## 6. Phase-3 acceptance checklist (paste into the diploma defense file)

- [ ] All 3 seeds reach `Recon_L1 < 0.05` by step 10 k
      (`results/gan_seed{N}_summary.json` → `recon_l1_target_met == true`)
- [ ] No mode-collapse alerts in the last 5 000 iters of any seed
      (`mode_collapse_alerts_last5k == 0`)
- [ ] Validation MMD trends down then plateaus
      (`val_mmd_trending_down == true`, plus visual inspection of
      `*_curves.png`)
- [ ] Sampled images visually show conditional structure
      (qualitative; record by saving `gan_seed0_samples.png` to `paper/figures/`)
- [ ] Best ckpt per seed saved
      (`runs/gan_seed{0,1,2}/best.pth` exists)
- [ ] Diagnostics rendered
      (`results/figures/gan_seed{0,1,2}_*.png` all present)
- [ ] All Phase-2 tests still pass (`pytest` shows 54 passed)
- [ ] Git committed: `feat(phase3): CVAE-WGAN-GP trainer + collapse monitors + 4-metric MMD`

---

## 7. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ValueError: bin id arrays must align with the corresponding tensors` | Old trainer with full-length `val_bin_ids` against subset val loader | Already patched; re-run with the current code. |
| OOM on seed 0 | batch_size 8 too aggressive on a hot GPU | Drop `batch_size` to 4 in `configs/gan.yaml`; halves throughput, fits 4 GB easily. |
| `KL` stuck at exactly 0 forever | Posterior collapse | Verify `kl_warmup_steps == 5000` is being read from yaml; lower kl_weight further or raise warmup steps. |
| Mode-collapse alerts spamming all 30 k iters | Diversity loss not actually applied or β_div too small | Check `Metrics/Diversity` in TensorBoard isn't flat-zero; if it is, raise `diversity_weight` from 0.05 → 0.1. |
| `Val/Image_MMD2_sampled` plateaus far above `Val/Image_MMD2_recon` | Sampling path can't match the data; encoder is fine but decoder z-prior fit is poor | Either (a) train longer, or (b) increase `kl_weight` so the latent stays close to N(0, I). |
| GAN diverges (critic loss → ±10⁹) | n_critic too high vs lr_C, or GP weight too low | Drop `n_critic` from 5 → 3, or raise `gp_weight` 10 → 15. |

If two of these symptoms hit at once, stop and reread MASTER_PLAN §15
(Risk register R-D2/R-D3) and §16 (fallback ladder).

---

## 8. What Phase 4 expects from this phase

Phase 4 (`scripts/05_generate.py`) reads **the best checkpoint per seed** plus
the same `data/processed/normalizer.json`, and writes 10 000 synthetic
range images. The interface contract:

- `torch.load("runs/gan_seed{N}/best.pth", map_location=device)` returns a
  dict with `encoder`, `decoder`, `critic`, `opt_G`, `opt_C`, `scaler_G`,
  `scaler_C`, `best_val_mmd`, `best_step`, `config`.
- The `config` field carries `latent_dim` and `cond_dim` so Phase-4 can
  rebuild the decoder without guessing.
- Cond is z-scored using the same `normalizer.json` you used for training.
- Output range image: `(1, 64, 1024)` in `[0, 1]`. Multiply by `max_range`
  (50.0) to recover meters.

Don't break this contract. Phase 4 will not run on a checkpoint that doesn't
have these keys.
