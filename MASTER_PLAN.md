# MASTER_PLAN.md — `brob-synth` diploma execution plan

> **Diploma:** *Synthetic Data Generation for Self-Balancing Differential Robots.*
> **Author:** Alisher.
> **Status:** v2 (post-validation). Replaces v1 (5-day prototype sprint).

This document is the single source of truth for execution. It supersedes everything in earlier conversations. If a future decision contradicts this file, update this file first.

---

## 0. TL;DR

Build, validate, and defend a perception pipeline that:

1. Ingests **multi-trajectory** TartanGround LiDAR data from the Urban category (Differential Drive subset, P1xxx).
2. Projects 3D point clouds → 2D range images via a **measurement-validated** spherical projection (≥ 95 % round-trip retention, vs. 12 % in v1).
3. Trains a **CVAE-WGAN-GP** generator conditioned on **2-D** kinematics `(vx, ω)`, with mode-collapse and posterior-collapse monitors.
4. Generates synthetic range images with **explicit edge-case targeting** (low-density `(vx, ω)` bins).
5. Trains three steering policies — `policy_real`, `policy_synth`, `policy_real+synth` — under a **held-out-bin protocol** that scientifically isolates the contribution of synthetic data.
6. Evaluates on a **three-tier test stack**: (Tier-1) held-out bins in training env, (Tier-2) entirely unseen Urban environment, (Tier-3) Gazebo deployment on a TWIP with virtual-stabilizer fallback (N = 30 episodes × 3 seeds × 3 policies = **270 episodes**).
7. Reports a **4-metric MMD suite** + diversity + per-bin conditional metrics, with confidence intervals on all numbers.
8. Produces a defensible diploma paper (8–10 pages), a reproducible repo, a demo video, and a defense slide deck.

**Defensibility hinge:** the held-out-bin design (§3) makes the central diploma claim falsifiable and the negative result still publishable.

---

## 1. Diploma framing (the why)

### 1.1 The problem this project addresses

> *Self-driving mobile robots remain in development because their learning systems are constrained by the scarcity of diverse, accurately labelled, and physically consistent training data. Rare safety-critical edge cases cannot be safely captured in real environments, limiting model robustness.*

We translate that into one falsifiable hypothesis:

> **H1.** *A CVAE-WGAN-GP generator conditioned on diff-drive kinematics produces synthetic range images that, when used to augment a perception-based steering policy, measurably reduce test loss on real held-out edge-case kinematic bins, compared to a baseline trained on real data alone.*

This is the diploma's load-bearing claim. Everything else exists to support, measure, or contextualize it.

### 1.2 What "edge case" means concretely in this project

The TartanGround diff-drive trajectory generator (§III.B.4 of the dataset paper) reorients the robot before moving. As a consequence, the joint distribution of `(vx, ω)` is **L-shaped**: high-vx samples have near-zero ω, high-|ω| samples have near-zero vx. The diagonal — *turning while moving fast* — is the rarest and most safety-critical regime. We define it as the diploma's edge-case region:

> **Edge-case region E** = `{(vx, ω) : vx ≥ 2.0 m/s ∧ |ω| ≥ 0.4 rad/s}`

These thresholds are provisional; they will be relocked after Phase-1 data audit produces the actual joint histogram (§7.4). Any bin in **E** with empirical density below the global median we treat as "rare". The set of rare bins is **B_rare**.

### 1.3 What success looks like

| Outcome | What we conclude |
|---|---|
| `policy_real+synth` strictly beats `policy_real` on B_rare with non-overlapping CIs | H1 confirmed. Strong diploma. |
| `policy_real+synth` ≥ `policy_real` on B_rare, overlap | H1 weakly supported. We frame as positive trend with statistical caveats. |
| `policy_real+synth` indistinguishable from `policy_real` on nominal bins, better on B_rare | H1 confirmed for the regime where it matters. **This is the most likely positive outcome.** |
| No improvement anywhere | H1 rejected. We frame the diploma as a methodology and analysis pipeline; the contribution becomes the framework itself. |

### 1.4 Pre-baked answers to defense questions

- **"Your TWIP and the TartanGround diff-drive don't share kinematics. Isn't your data invalid for a TWIP?"**
  We isolate the perception module. Synth data shapes the range-image input distribution to the CNN. The cascaded balance PID is model-based and orthogonal. Our claim is about **perception generalization**, not balance learning. The TWIP is included because the diploma title commits to the platform; the perception result transfers to any (vx, ω)-controlled differential robot.
- **"Why CVAE-WGAN-GP and not a diffusion model?"**
  Memory budget (4 GB VRAM RTX 3050). CVAE-WGAN-GP gives controllable conditioning + mode-coverage at a fraction of the diffusion compute. Future work.
- **"MMD on flattened images is noisy. How do you trust it?"**
  We report a 4-metric suite (§9.2) and per-bin conditional MMD, not a single scalar.
- **"With one urban environment, isn't your generalization claim over-stated?"**
  Tier-2 evaluation uses a *different* urban environment never seen during GAN or policy training. Tier-3 uses Gazebo, which is a different rendering engine entirely. Both are explicit in the paper.
- **"Negative result?"**
  Held-out-bin design makes a negative result still informative — it tells us which edge-case regimes the generator cannot fill. We report and discuss them.

---

## 2. Locked decisions

These supersede v1's Section 1.

| # | Decision | Value | Rationale |
|---|---|---|---|
| D1 | Dev environment | **WSL2 Ubuntu-22.04** with venv `brob` at `/home/ash/venvs/brob`. PyCharm Professional connects via WSL Python interpreter — no file migration. | Single env for Python + ROS + Gazebo. Matches eventual deployment runtime. |
| D2 | Trajectory budget | **4 trajectories** across 2 environments: `downtown/p1000` + `downtown/p1001` (training pool) + `modularneighborhood/p1000` + `modularneighborhood/p1001` (Tier-2 unseen env, both used for stronger statistics). | Defensible diploma scale; bonus trajectory in unseen env tightens Tier-2 CIs. |
| D3 | Conditioning vector | **2-D `(vx, ω)`**, z-score normalized. Drop height. | Height is constant within a trajectory; carries no signal for our use. Simpler model. |
| D4 | Evaluation strategy | **Held-out-bin protocol** + three-tier test stack (§3). | Makes H1 falsifiable; salvages diploma even on a negative result. |
| D5 | Robot platform | **TWIP with virtual stabilizer fallback as primary**, full physical balance as a stretch goal. | De-risks Day-3 PID-tuning rabbit-hole; honors diploma title. |
| D6 | Episode count | **N = 30 episodes × 3 random seeds × 3 policies = 270 episodes**. | Enables 95 % CIs; standard for robotics benchmarks. |
| D7 | GAN warm-start | **Discard** `runs/gan/ckpt_30000.pth`. Retrain from scratch on corrected data. | Old ckpt was trained on 12 %-retention range images — fundamentally different input distribution. |
| D8 | MMD methodology | **4-metric suite**: unconditional image MMD, conditional per-bin image MMD, point-cloud MMD on back-projected clouds, diversity-per-condition. | Single-scalar MMD cannot survive Q&A. |
| D9 | Project framing | **Diploma-grade with full ablations**, not 5-day prototype. | This is your diploma. |

Other invariants carried over from v1 (unchanged):

| Decision | Value |
|---|---|
| OS / runtime | WSL2 Ubuntu 22.04 on Windows 11 |
| ROS distro | ROS 2 Humble |
| Simulator | Gazebo Classic 11 |
| ML framework | PyTorch 2.x + CUDA 12.1 (cu121 wheels) |
| Training precision | fp16 autocast + GradScaler; GP in fp32 |
| Range image size | **64 × 1024** (revised from 64×512; see §7.2 for justification) |
| Latent dim | 128 |
| Repo | Public GitHub `brob-synth`, MIT license |
| Tracking | TensorBoard local |

---

## 3. The three-tier evaluation strategy (the centerpiece)

This is the single most important design change vs. v1. Read it twice.

### 3.1 Data partitioning

Let:
- `D_train_env = downtown` (one Urban environment, two trajectories: `p1000`, `p1001`)
- `D_test_env  = modularneighborhood` (a different Urban environment, never seen in training; both `p1000` and `p1001`)
- For each trajectory, all `(vx, ω)` pairs are binned into a 12×12 grid. **B_rare** ⊂ bins is the set whose joint density is below the global median (i.e., the edge-case region around `vx ≥ 2 m/s ∧ |ω| ≥ 0.4 rad/s`, finalized in Phase-1).

Splits:

| Set | Source | Used for |
|---|---|---|
| **GAN-train** | All frames from `downtown/p1000` ∪ `downtown/p1001` **except** frames in B_rare | Train the CVAE-WGAN-GP. The generator NEVER sees real edge-case frames. |
| **Policy-train (real)** | Same as GAN-train | Train `policy_real` |
| **Policy-train (synth)** | 10 000 synthetic frames sampled from generator with conditions covering full `(vx, ω)` space, with explicit oversampling of B_rare | Train `policy_synth` |
| **Policy-train (real+synth)** | Policy-train(real) ∪ Policy-train(synth) | Train `policy_real+synth` |
| **Tier-1 test** | `downtown` frames from B_rare | Held-out edge-case eval (the diploma's central test) |
| **Tier-2 test** | `modularneighborhood/p1000` ∪ `modularneighborhood/p1001` (both trajectories, full) | Unseen-environment generalization |
| **Tier-3 test** | Gazebo TWIP, urban-like arena | Sim-to-sim transfer |

### 3.2 What this design proves

| Claim | Evidence | Supports |
|---|---|---|
| Synth data fills missing kinematic bins | `policy_real+synth` outperforms `policy_real` on Tier-1 with non-overlapping CIs | H1 — central diploma claim |
| Synth data does no harm on nominal bins | `policy_real+synth` matches `policy_real` on Tier-1 nominal bins | Robustness |
| Synth data improves cross-environment generalization | `policy_real+synth` outperforms `policy_real` on Tier-2 | Generalization claim in objective 5 |
| Synth data improves sim-deployment robustness | `policy_real+synth` collision-free episode rate ≥ `policy_real` in Tier-3 | Practical deployment value |
| Synth data preserves geometric realism | MMD suite + diversity metric | Quality of generation, evaluation objective |

### 3.3 Statistical rigor

- **3 random seeds** for: GAN training, policy training, Gazebo episode randomization.
- **95 % bootstrap CIs** on all reported numbers.
- **Per-bin** test loss reported as a 12×12 heatmap, not just an average.
- **Episode-level metrics** logged: collision (bool), distance traveled, time alive, mean |ω|, mean |pitch error| (TWIP).

---

## 4. System architecture (revised)

```
                                   TartanGround Urban subset
                ┌──────────────────────────┴───────────────────────────┐
                │                                                      │
   downtown/p1000  downtown/p1001       modularneighborhood/{p1000,p1001}
       (3.5k)         (~2.5k est.)              (~3k + ~2.5k est., Tier-2)
                │                       │                              │
                └───────────┬───────────┘                              │
                            ▼                                          │
                  [INGEST + PARSE]                                     │
                            ▼                                          │
            Per-frame (N×3) point clouds + pose                        │
                            ▼                                          │
              [SPHERICAL PROJECTION 3D → 2D]                           │
                  (FOV-validated, 64×1024)                             │
                            ▼                                          │
            Range images (1×64×1024) + manifest                        │
                       split by bin                                    │
                            │                                          │
                ┌───────────┴────────────┐                              │
                ▼                        ▼                              │
       GAN-train / Tier-1 test       (held-out bins in B_rare)         │
                ▼                                                      │
    [CVAE-WGAN-GP TRAINING]                                            │
       w/ collapse monitors                                            │
                ▼                                                      │
        Trained generator                                              │
                ▼                                                      │
   [SYNTHETIC GENERATION                                               │
   w/ edge-case oversampling]                                          │
                ▼                                                      │
        10k synth frames                                               │
                │                                                      │
                ├── train policy_synth                                 │
                ├── train policy_real (no synth)                       │
                └── train policy_real+synth                            │
                            ▼                                          │
                      Three policies                                   │
                            │                                          │
            ┌───────────────┼─────────────────────────┬────────────────┘
            ▼               ▼                         ▼
       [Tier-1 eval]   [Tier-2 eval]            [Tier-3 eval]
       held-out bins   unseen Urban env         Gazebo TWIP, 270 eps
            │               │                         │
            └───────┬───────┴─────────────────────────┘
                    ▼
         [PAPER + FIGURES + DEFENSE]
```

### 4.1 Data contracts (locked)

| Stage | Input | Output |
|---|---|---|
| Ingest | TartanGround zip files | `data/processed/<env>/<traj>/clouds/*.npy` (N×3 float32) |
| Projection forward | (N, 3) cloud | (1, 64, 1024) float32 range image, range in meters, 0 = no return |
| Projection inverse | (1, 64, 1024) | (M, 3) cloud, M / N ≥ 0.95 |
| Conditioning | metadata + smoothed pose | `manifest.csv` row: `env, traj, frame_id, range_path, vx, omega, vx_z, omega_z, bin_id, split` |
| Encoder | (B, 1, 64, 1024) | μ (B, 128), logσ (B, 128) |
| Decoder | z (B, 128) ⊕ cond (B, 2) | (B, 1, 64, 1024) |
| Critic | (B, 1, 64, 1024) ⊕ cond (B, 2) | (B, 1) scalar |
| Policy | (1, 64, 1024) | (2,) → (vx, ω) |
| ROS bridge | sensor_msgs/PointCloud2 on `/scan` | geometry_msgs/Twist on `/policy/cmd_vel` |

`vx_z, omega_z` are z-score normalized using statistics from GAN-train set only (never includes Tier-1/2/3).

### 4.2 Why 64 × 1024 (not 64 × 512 from v1)

TartanGround LiDAR is post-processed from depth maps with full 360° azimuth coverage. At 64 × 512, each azimuth bin is 0.7° — coarser than the angular resolution actually present in the depth-projected clouds. We double horizontal resolution to 1024 (≈ 0.35°/bin) to retain more structure. Memory cost: ~30 MB per batch-of-8 fp16 — fits 3050.

If Phase-1 measurement shows the source resolution doesn't justify 1024, we drop to 512. Decision gate is a Phase-1 acceptance test (§7.4).

---

## 5. Repository layout (revised)

```
brob-synth/
├── README.md                     ← (re)written in Phase 8
├── LICENSE                       ← MIT, written in Phase 0
├── .gitignore                    ← strict; data/, runs/, *.pth, *.pt, etc.
├── pyproject.toml                ← updated deps incl. torch, scipy, scikit-learn
├── MASTER_PLAN.md                ← this file
├── TARTANGROUND.md               ← reference, do not edit
│
├── configs/
│   ├── data.yaml                 ← projection params, FOV, normalization
│   ├── gan.yaml                  ← latent_dim, lr, n_critic, gp_weight, batch
│   ├── gen.yaml                  ← synth sampling: n_samples, edge_oversample
│   ├── policy.yaml               ← policy net config + train hyperparams
│   └── eval.yaml                 ← MMD config, episode params
│
├── data/                         ← gitignored
│   ├── raw/
│   │   ├── downtown/
│   │   │   └── data_diff/
│   │   │       ├── p1000/{lidar,imu,metadata}.zip
│   │   │       └── p1001/{lidar,imu,metadata}.zip
│   │   └── modularneighborhood/
│   │       └── data_diff/
│   │           ├── p1000/{lidar,imu,metadata}.zip
│   │           └── p1001/{lidar,imu,metadata}.zip
│   ├── processed/
│   │   ├── downtown/p1000/range/*.npy
│   │   ├── downtown/p1001/range/*.npy
│   │   ├── modularneighborhood/p1000/range/*.npy
│   │   ├── modularneighborhood/p1001/range/*.npy
│   │   ├── manifest.csv          ← merged, with split tags
│   │   └── normalizer.json       ← fitted z-score params for cond
│   └── synthetic/
│       ├── range/*.npy
│       └── manifest.csv
│
├── src/brob/
│   ├── __init__.py
│   ├── data/
│   │   ├── ingest.py             ← multi-trajectory loader
│   │   ├── projection.py         ← FOV-validated, 64×1024
│   │   ├── conditioning.py       ← smoothed velocity + bin assignment
│   │   ├── normalizer.py         ← z-score fit/apply
│   │   ├── splits.py             ← bin definition + split assignment
│   │   └── dataset.py            ← unified Dataset; supports real/synth/mixed
│   ├── models/
│   │   ├── encoder.py            ← 64×1024-aware
│   │   ├── decoder.py            ← 64×1024-aware
│   │   ├── critic.py             ← 64×1024-aware
│   │   └── policy.py             ← spec + ResNet-18 variant for ablation
│   ├── losses/
│   │   ├── wgan_gp.py
│   │   ├── kl.py
│   │   ├── recon.py
│   │   └── diversity.py          ← NEW: variance-over-z penalty
│   ├── train/
│   │   ├── train_gan.py          ← collapse monitors, val MMD, KL warmup
│   │   ├── train_policy.py       ← real / synth / real+synth modes
│   │   ├── callbacks.py
│   │   └── utils.py
│   ├── eval/
│   │   ├── mmd.py                ← 4-metric suite
│   │   ├── diversity.py
│   │   ├── visualize.py          ← figure-ready plots
│   │   ├── policy_eval.py        ← Tier-1, Tier-2 offline; Tier-3 driver
│   │   └── stats.py              ← bootstrap CIs
│   └── ros/
│       └── policy_node.py        ← imports projection from src.brob.data
│
├── ros_ws/src/
│   ├── brob_robot/
│   │   ├── package.xml
│   │   ├── CMakeLists.txt
│   │   ├── urdf/twip.xacro
│   │   ├── urdf/twip_stabilized.xacro    ← virtual-stabilizer fallback
│   │   ├── worlds/urban_arena.world
│   │   ├── launch/sim.launch.py
│   │   └── config/balance_pid.yaml
│   ├── brob_control/
│   │   ├── package.xml
│   │   ├── setup.py
│   │   └── brob_control/balance_node.py  ← cascaded PID
│   └── brob_policy/
│       ├── package.xml
│       ├── setup.py
│       └── launch/policy.launch.py
│
├── scripts/
│   ├── 00_setup_check.sh         ← WSL+CUDA+ROS+Gazebo verifier
│   ├── 01_download_data.md       ← TartanGround download instructions
│   ├── 02_audit_data.py          ← FOV, frame, coord, alignment audit (Phase-1)
│   ├── 03_preprocess.py          ← all envs / trajs → manifest
│   ├── 04_train_gan.py
│   ├── 05_generate.py
│   ├── 06_train_policy.py        ← --mode {real,synth,real_plus_synth} --seed
│   ├── 07_eval_offline.py        ← Tier-1 + Tier-2 + MMD suite
│   ├── 08_eval_gazebo.sh         ← Tier-3 episodes driver
│   ├── 09_make_figures.py        ← regenerate every paper figure
│   └── 10_run_demo.sh
│
├── notebooks/
│   ├── 01_inspect_lidar.ipynb
│   ├── 02_check_projection.ipynb
│   ├── 03_data_audit.ipynb       ← Phase-1 product
│   ├── 04_kinematic_distribution.ipynb  ← (vx, ω) joint hist + bin defs
│   ├── 05_gan_diagnostics.ipynb
│   └── 06_results.ipynb
│
├── tests/                        ← NEW. pytest, run before each commit
│   ├── test_projection.py        ← round-trip retention ≥ 95 %
│   ├── test_conditioning.py      ← velocity-smoothing correctness
│   ├── test_normalizer.py
│   ├── test_dataset_splits.py    ← no leakage between sets
│   ├── test_mmd.py
│   └── test_models_shapes.py
│
├── results/
│   ├── tier1_per_bin_loss.csv
│   ├── tier2_per_frame_loss.csv
│   ├── tier3_episodes.csv
│   ├── mmd_suite.csv
│   └── figures/                  ← regenerated by scripts/09_make_figures.py
│
└── paper/
    ├── main.tex                  ← IEEE conference template, 8–10 pp
    ├── refs.bib
    ├── figures/                  ← linked from results/figures/
    └── slides/defense.tex        ← Beamer
```

---

## 6. Phase 0 — WSL2 migration & PyCharm reconfiguration

**Goal:** keep your PyCharm workflow, run all Python in WSL2 against your existing `(brob)` conda env, validate the full toolchain end-to-end.

You already have (verified 2026-05-05):
- WSL2 default distro: Ubuntu-22.04
- venv `(brob)` at `/home/ash/venvs/brob/bin/python` (note: this is a venv, not a conda env — same tooling, slightly different activation)
- `nvidia-smi`: RTX 3050 Laptop GPU, driver 581.57, CUDA 13.0 driver, NVCC 12.6
- `python -c "import torch; print(torch.cuda.is_available())"` → `True`, `NVIDIA GeForce RTX 3050 Laptop GPU`
- Gazebo + ROS GUI working

What you don't have yet:
- PyCharm using `/home/ash/venvs/brob/bin/python` as the project interpreter
- pytest, ruff, isort, scikit-learn installed in `(brob)`
- A verification script that runs all checks in one shot
- Git initialized, repo on GitHub

### 6.0 Critical understanding before you do anything

**You do not move files.** The folder `C:\dev\brob-synth\` and the WSL path `/mnt/c/dev/brob-synth/` are the **same directory**, mounted twice. PyCharm will simply switch which interpreter executes scripts. Your editing experience stays identical.

The only "migration" is: PyCharm interpreter Windows-conda → WSL-conda. That's it.

### 6.1 Step-by-step migration (run on Windows host, except where noted)

**Step 6.1.1 — WSL & CUDA verification.** Already completed and confirmed working (see "you already have" above). Skip.

**Step 6.1.2 — On the CUDA / wheel question.**
PyTorch wheels (`cu121`, `cu124`, etc.) ship their own CUDA runtime libraries inside the package; the wheel-CUDA is independent of the system NVCC. Your system NVCC 12.6 + a torch wheel built against any cu12.x will work — and yours already does. **Do not reinstall torch.**

**Step 6.1.3 — Install dev tooling into `(brob)`.** In WSL, with `(brob)` active:
```bash
pip install pytest ruff isort tqdm pyyaml tensorboard matplotlib scikit-learn open3d pandas scipy
```

**Step 6.1.4 — Install the project package in editable mode from WSL.**
```bash
cd /mnt/c/dev/brob-synth
pip install -e .
python -c "import brob; print('brob package OK')"
```

**Step 6.1.5 — Run PyCharm Settings → Project → Python Interpreter.**

In PyCharm:
1. `File → Settings → Project: brob-synth → Python Interpreter`.
2. Click the gear icon → `Add Interpreter` → `On WSL`.
3. Linux distribution: `Ubuntu-22.04`.
4. **Existing environment** → set Interpreter path to: `/home/ash/venvs/brob/bin/python`
5. Apply. PyCharm will index packages — this takes 1–3 minutes.

After this, every time you click "Run" in PyCharm or open the embedded terminal, it's a WSL bash with `(brob)` active.

**Step 6.1.6 — Set the PyCharm terminal default to WSL bash.**
1. `File → Settings → Tools → Terminal`.
2. `Shell path`: `wsl.exe -d Ubuntu-22.04`.
3. Apply.

Now `Alt+F12` opens a WSL bash, and the conda env auto-activates from your `.bashrc`.

**Step 6.1.7 — Add ROS sourcing to your shell.** In WSL, edit `~/.bashrc`:
```bash
source /opt/ros/humble/setup.bash
[ -f /mnt/c/dev/brob-synth/ros_ws/install/setup.bash ] && source /mnt/c/dev/brob-synth/ros_ws/install/setup.bash
```
(The second line is no-op until Phase 6 builds the ROS workspace.)

**Step 6.1.8 — One-shot validation.** Save this as `scripts/00_setup_check.sh` and run it in WSL:

```bash
#!/usr/bin/env bash
set -e
echo "=== WSL ===";  uname -a
echo "=== conda ==="; conda info --envs | grep brob
echo "=== Python ==="; which python && python -V
echo "=== Torch CUDA ==="; python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
echo "=== brob ==="; python -c "import brob; print('OK')"
echo "=== ROS 2 ==="; ros2 doctor --report | head -5
echo "=== Gazebo ==="; gazebo --version
echo "=== xeyes (GUI) ===";  timeout 3 xeyes || echo "WARN: xeyes not found, install x11-apps"
echo "All green."
```

```bash
chmod +x scripts/00_setup_check.sh
bash scripts/00_setup_check.sh
```

**Phase 0 acceptance:**
- [ ] PyCharm runs `python -c "import torch; print(torch.cuda.is_available())"` → `True`
- [ ] PyCharm terminal opens WSL bash by default
- [ ] `bash scripts/00_setup_check.sh` exits 0
- [ ] You can edit a file in PyCharm and run it without leaving the IDE

### 6.2 Git initialization (also Phase 0)

The repo is currently NOT a git repo. From WSL:
```bash
cd /mnt/c/dev/brob-synth
cat > .gitignore <<'EOF'
data/
runs/
results/
synthetic/
*.pth
*.pt
*.ckpt
__pycache__/
*.pyc
.ipynb_checkpoints/
ros_ws/build/
ros_ws/install/
ros_ws/log/
.venv/
.vscode/
.idea/
.claude*/
.mcp.json
*.bag
EOF

cat > LICENSE <<'EOF'
MIT License

Copyright (c) 2026 Alisher

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
EOF

git init
git add -A
git commit -m "chore: initial commit, project state at end of v1 sprint"

# Then on github.com create empty public repo brob-synth, then:
# git remote add origin https://github.com/<your-handle>/brob-synth.git
# git branch -M main
# git push -u origin main
```

### 6.3 Phase 0 deliverables

| Artifact | Owner | Acceptance |
|---|---|---|
| `scripts/00_setup_check.sh` | me | exits 0 |
| PyCharm WSL interpreter | you | torch.cuda.is_available() in run config |
| `.gitignore`, `LICENSE` | me | committed |
| GitHub remote | you | `git push` succeeds |
| `tests/` skeleton | me | `pytest` returns 0 tests, no errors |

**Phase-0 wall-clock estimate: 2–3 hr (mostly your migration + validation; my work is ~30 min of file writes).**

---

## 7. Phase 1 — Data validation & critical fixes

**Goal:** every assumption underneath the existing data pipeline is tested. Every bug is found and fixed before any retraining.

### 7.1 Trajectory inventory (downloads complete)

Layout actually on disk, with per-traj raw size:

```
data/raw/
├── downtown/data_diff/
│   ├── p1000/{lidar.zip, imu.zip, metadata.zip}     ~2.2 GB   (existing)
│   └── p1001/{lidar.zip, imu.zip, metadata.zip}     ~1.5 GB   (download)
└── modularneighborhood/data_diff/
    ├── p1000/{lidar.zip, imu.zip, metadata.zip}     ~3.7 GB   (download)
    └── p1001/{lidar.zip, imu.zip, metadata.zip}     ~1.7 GB   (download, bonus)
```

Total raw: ~9.1 GB. All four trajectories are diff-drive Urban — diploma scope holds. The bonus 4th trajectory `modularneighborhood/p1001` is allocated to **Tier-2** alongside `modularneighborhood/p1000`, doubling the unseen-environment evaluation pool.

### 7.2 Data audit script — `scripts/02_audit_data.py`

A one-shot validator I'll write that produces `results/audit_report.json` and a notebook-renderable `audit.html`. It checks:

| Check | What it produces | Pass criterion |
|---|---|---|
| **A1** Frame count consistency | LiDAR frames vs pose rows for each (env, traj) | abs delta ≤ 5 |
| **A2** LiDAR z-distribution | histogram of z / range over 200 sampled clouds | reports 99th-percentile pitch → sets FOV |
| **A3** LiDAR azimuth distribution | histogram of yaw | confirms 360° coverage |
| **A4** Pose frame convention | xy-plane forward direction sanity check | mean projected vx > 0 over a forward-moving segment |
| **A5** Round-trip retention | (project → back-project) point retention | ≥ 95 % at chosen FOV (was 12 % in v1) |
| **A6** Pose smoothing improvement | finite-diff vx vs Savitzky-Golay-smoothed vx | std drops by > 30 % |
| **A7** Inter-trajectory time alignment | LiDAR timestamps vs pose timestamps | ≤ 1 frame mismatch |
| **A8** Cross-env range distribution | range histograms Downtown vs ModNeighborhood | overlap > 80 % (sanity, not failure) |

**Critical: A2 sets the FOV used everywhere downstream.** It writes `configs/data.yaml` with the measured `fov_up_deg`, `fov_down_deg`, plus `H, W = 64, 1024` (or 64, 512 if A2 says lower angular density).

**Phase-1 acceptance:** all A1–A7 pass. A8 reported but not enforced.

### 7.3 Fix `projection.py` based on A2

Concretely, A2 produces something like:
```
99th percentile pitch up:    +28.3°
01st percentile pitch down:  -34.7°
```
We round outward and write `fov_up_deg=29.0, fov_down_deg=-35.0` (or whatever). Update `configs/data.yaml`. The projection function reads from config, no hardcoded defaults.

### 7.4 Lock the edge-case region from A2 + a kinematic histogram

Notebook `04_kinematic_distribution.ipynb` produces the joint `(vx, ω)` histogram across all training-pool frames (Downtown/P1000 + Downtown/P1001 after Phase-1 download). It:

1. Plots the joint histogram (12×12 bins).
2. Identifies the **median bin density**.
3. Marks every bin below median as **B_rare**.
4. Visually confirms B_rare lies along the diagonal "moving + turning" region.
5. Writes `configs/eval.yaml` with `b_rare_bin_ids: [...]`.
6. Writes `data/processed/manifest.csv` `bin_id` column for every frame.
7. Writes `data/processed/manifest.csv` `split` column: `gan_train`, `tier1_test`, `tier2_test` (Tier-3 has no manifest — it's Gazebo).

**Phase-1 deliverables:**

| Artifact | Owner | Path |
|---|---|---|
| `scripts/02_audit_data.py` | me | runs in < 5 min |
| `configs/data.yaml` (FOV, H, W locked) | me + audit results | committed |
| `configs/eval.yaml` (B_rare locked) | me + notebook | committed |
| `notebooks/03_data_audit.ipynb` | me | renders A1–A8 with plots |
| `notebooks/04_kinematic_distribution.ipynb` | me | renders bin grid + B_rare overlay |
| Updated `src/brob/data/projection.py` | me | reads FOV from config |
| Smoothed `src/brob/data/conditioning.py` | me | Savitzky-Golay window=5, polynomial=2 |

**Phase-1 wall-clock: 4–6 hr** (includes your downloads in parallel with my code).

---

## 8. Phase 2 — Multi-trajectory data pipeline

**Goal:** one pass over all (env, traj) pairs produces the final manifest + range images. Round-trip retention ≥ 95 %. All splits assigned. Tests in CI.

### 8.1 Refactor `src/brob/data/ingest.py`

```python
def list_trajectories(raw_dir: str) -> list[tuple[str, str]]:
    """Return [('Downtown', 'P1000'), ('Downtown', 'P1001'), ...]."""

def iter_lidar_frames(raw_dir: str, env: str, traj: str) -> Iterator[Tuple[int, np.ndarray]]:
    """Reads {raw_dir}/{env}/{traj}/lidar.zip."""

def load_metadata(raw_dir: str, env: str, traj: str) -> pd.DataFrame:
    """Reads {raw_dir}/{env}/{traj}/metadata.zip → pose_lcam_front.txt."""
```

Backward compat: detect old flat layout (`data/raw/lidar.zip`) and either error with a clear "move your files" message or auto-migrate. Auto-migrate is cleaner — I'll do that.

### 8.2 New `src/brob/data/normalizer.py`

```python
class CondNormalizer:
    """z-score over (vx, omega). Fit on GAN-train only, apply everywhere."""
    def fit(self, df_gan_train: pd.DataFrame) -> None: ...
    def transform(self, vx, omega) -> np.ndarray: ...
    def inverse(self, vx_z, omega_z) -> tuple[float, float]: ...
    def save(self, path: str) -> None: ...
    @classmethod
    def load(cls, path: str) -> "CondNormalizer": ...
```

`data/processed/normalizer.json` is committed via DVC or just kept locally — it's a few floats.

### 8.3 New `src/brob/data/splits.py`

Bin assignment + split assignment, deterministic (uses a fixed seed). One frame → one bin → one split, no overlap, no leakage.

### 8.4 Updated `src/brob/data/dataset.py`

```python
class RangeImageDataset(Dataset):
    def __init__(self, manifest_csv: str, split: str, normalizer: CondNormalizer): ...
    # filters to one split, applies normalizer
```

`split ∈ {"gan_train", "tier1_test", "tier2_test", "synth_train", "real_plus_synth"}`.

### 8.5 Tests (mandatory before moving on)

```
tests/test_projection.py      ← retention ≥ 95 % on 100 random clouds
tests/test_conditioning.py    ← smoothed vx variance < raw vx variance
tests/test_normalizer.py      ← inverse(transform(x)) ≈ x
tests/test_dataset_splits.py  ← Tier-1 ∩ GAN-train = ∅; Tier-2 ⊂ ModNeighborhood
tests/test_models_shapes.py   ← encoder/decoder/critic/policy I/O shapes match contracts
```

CI policy: `pytest` must pass before any `git commit -m "feat: …"`.

### 8.6 Run `scripts/03_preprocess.py`

Driver script. Writes ~15–20 k range images, one master `manifest.csv`, one `normalizer.json`, one `b_rare_bin_ids.json`. Runtime estimate: 15–25 min wall-clock.

### 8.7 Phase-2 acceptance

- [ ] `pytest` exits 0
- [ ] `data/processed/manifest.csv` exists with columns `env, traj, frame_id, range_path, vx, omega, vx_z, omega_z, bin_id, split`
- [ ] No NaNs in `vx, omega`
- [ ] Each split's row count matches expectation (we'll log it)
- [ ] Notebook `02_check_projection.ipynb` shows ≥ 95 % retention on a fresh sample
- [ ] `git commit -m "feat(data): multi-traj pipeline + tests + Tier-1/2 splits"`

**Phase-2 wall-clock: 4–5 hr.**

---

## 9. Phase 3 — GAN refactor & retraining

**Goal:** trained generator with monitored convergence, no posterior collapse, no mode collapse, conditional generation actually responds to (vx, ω).

### 9.1 Model adjustments

64 × 1024 input has bottleneck spatial size 4 × 64 (instead of 4 × 32 in v1). Encoder/decoder/critic linear sizes update accordingly. I will recompute exactly:
- Encoder bottleneck features: `base*4 × 4 × 64 = 32768` flat → `Linear(32768, 128)` for μ and logσ.
- Decoder fc: `Linear(128 + 2, 32768)` then reshape to (B, 128, 4, 64).
- Critic features: same 32768 flat dim.
- Param count target: ≤ 10 M total. Re-measured.

### 9.2 Loss schedule with KL warmup

```
For step s ∈ [1, total_iters]:
  β_kl(s) = kl_weight * min(1.0, s / kl_warmup_steps)   # default warmup_steps = 5000
  Update critic n_critic times: L_C = E[C(fake)] - E[C(real)] + λ_gp * GP
  Update G once: L_G = -E[C(fake)] + β_recon * L1 + β_kl(s) * KL + β_div * L_div
```

`L_div`: variance of decoder outputs over 4 z samples for the same condition. Encourages the latent to actually do something. Coefficient `β_div = 0.05`. New term, low risk, easy to ablate.

### 9.3 Validation hooks (every 1000 iters)

- 4-metric MMD on a held-out 256-frame validation slice of GAN-train
- Mode-collapse detector: per-cond pixel variance over 16 z samples; alert if < 1 % of training-data pixel variance
- KL-collapse detector: alert if `KL < 0.1` for 3 consecutive checks
- TensorBoard image grid: real / recon / sampled @ same conds / sampled @ random conds

### 9.4 Retraining schedule

- 3 random seeds: `{0, 1, 2}`
- 30 000 iters each
- batch 8, fp16, AMP, GP in fp32
- Estimated wall-clock per seed on RTX 3050: ~10–12 hr → ~30–36 hr total

We can run two seeds back-to-back overnight; spot-check the third manually.

### 9.5 Phase-3 acceptance

- [ ] All 3 seeds reach `Recon_L1 < 0.05` by step 10 k (was reported around 0.1–0.2 in v1 — but on broken data, so this number is freshly calibrated by Phase-1)
- [ ] No mode-collapse alerts in the last 5000 iters
- [ ] Validation MMD trends down then plateaus
- [ ] Sampled images visually show conditional structure (varying ω → visibly different turn geometry)
- [ ] Best ckpt per seed saved to `runs/gan_seed{0,1,2}/best.pth`
- [ ] `notebooks/05_gan_diagnostics.ipynb` renders all curves + samples

**Phase-3 wall-clock: 6 hr code + 30–36 hr training (overlaps with later phases' code work).**

---

## 10. Phase 4 — Synthetic generation with edge-case targeting

**Goal:** 10 k synthetic frames whose conditioning distribution we control. Includes deliberate oversampling of B_rare.

### 10.1 Sampling strategy (`scripts/05_generate.py`)

```
For nominal coverage:
  conds_nominal: 6000 samples drawn from KDE fitted on GAN-train (vx, ω)

For edge-case coverage:
  conds_edge:    4000 samples drawn uniformly from B_rare bins
                 (oversampled relative to their natural rate)

Conds are then z-score normalized via normalizer.json.

For each cond:
  z ~ N(0, I_128)
  img = decoder(z, cond_z)
  un-normalize range: img * 50.0
  back-project optional sanity check (skip for speed)
  save to data/synthetic/range/{idx:06d}.npy
  append to data/synthetic/manifest.csv with bin_id, source='synth', edge_flag
```

### 10.2 Quality gate before policy training

Run the 4-metric MMD suite (§11.1) on synth vs GAN-train before declaring the synthetic dataset usable.

| Metric | Pass criterion |
|---|---|
| Unconditional image MMD | ≤ 2× (real-vs-real bootstrap baseline) |
| Per-bin conditional MMD on B_nominal | ≤ 3× baseline |
| Per-bin conditional MMD on B_rare | reported but not gated (this is what we're trying to extrapolate) |
| Point-cloud MMD (4096 points) | ≤ 3× baseline |
| Diversity per cond (pixel-variance over z) | ≥ 50 % of training-data per-bin variance |

If any nominal gate fails: regenerate with a different seed / bigger ckpt / different KL-warmup, or fall back to top-2 of 3 seeds.

### 10.3 Phase-4 acceptance

- [ ] `data/synthetic/manifest.csv` with 10 000 rows, 4 000 in B_rare
- [ ] `results/mmd_suite.csv` written with all four metrics
- [ ] All gates above passed (or a documented exception with rationale)
- [ ] `notebooks/05_gan_diagnostics.ipynb` updated with synth-vs-real side-by-side panel

**Phase-4 wall-clock: 2–3 hr.**

---

## 11. Phase 5 — Policy training with held-out-bin design

**Goal:** three policies, fair comparison, statistically valid.

### 11.1 Common training spec

```
Architecture: SteeringPolicy(small CNN) — also a ResNet-18 variant for ablation
Input: (1, 64, 1024) range image, normalized
Output: (vx, ω) raw (NOT z-scored — we want physical units)
Loss: smooth-L1 on (vx, ω) (more robust than MSE for tail conds)
Optimizer: Adam lr 1e-3
Batch: 32
Epochs: 30, with early stopping on val loss
Seeds: {0, 1, 2}
```

### 11.2 Three configurations

| Config | Train data | Val data | Comment |
|---|---|---|---|
| `policy_real` | manifest.split == 'gan_train' | 10 % held out from same | The baseline |
| `policy_synth` | manifest_synth (10 k) | 10 % held out from same | Pure-synth control |
| `policy_real+synth` | gan_train ∪ manifest_synth | 10 % held out from union | The treatment |

All three use the same seeds, same arch, same hyperparams. Only the training data changes.

### 11.3 Tier-1 + Tier-2 offline evaluation

`scripts/07_eval_offline.py`:

For each policy ckpt:
- Predict on Tier-1 frames (held-out bins of Downtown). Log per-bin smooth-L1.
- Predict on Tier-2 frames (entire ModNeighborhood/P1000). Log per-frame smooth-L1, plus aggregate.
- Report bootstrap CIs.

Output: `results/tier1_per_bin_loss.csv`, `results/tier2_per_frame_loss.csv`.

### 11.4 Phase-5 acceptance

- [ ] 3 policies × 3 seeds = 9 ckpts saved to `runs/policy_{config}_seed{i}/best.pth`
- [ ] `results/tier1_per_bin_loss.csv` exists with `[config, seed, bin_id, loss]`
- [ ] `results/tier2_per_frame_loss.csv` exists with `[config, seed, frame_id, loss]`
- [ ] Per-bin heatmap + Tier-2 boxplot generated
- [ ] **Pre-decision:** if `policy_real+synth` does NOT improve over `policy_real` on B_rare in Tier-1, we still proceed to Tier-3 — the negative result is informative.

**Phase-5 wall-clock: 4 hr code + 6 hr training (3 configs × 3 seeds × ~45 min).**

---

## 12. Phase 6 — TWIP robot, virtual stabilizer, Gazebo arena

**Goal:** a robot in Gazebo that publishes `/scan` matching the byte-exact LiDAR resolution we trained on, and consumes `/policy/cmd_vel` to drive.

### 12.1 URDF — `urdf/twip.xacro` and `urdf/twip_stabilized.xacro`

Geometry:
- Body: 0.30 m × 0.10 m × 0.05 m, mass 1.5 kg, COM upper-half
- Two wheels: r=0.05 m, w=0.02 m, mass 0.2 kg
- IMU above wheel axle
- LiDAR mast at top of body

LiDAR plugin (`libgazebo_ros_ray_sensor.so`):
```xml
<sensor name="lidar" type="ray">
  <pose>0 0 0.30 0 0 0</pose>
  <ray>
    <scan>
      <horizontal>
        <samples>1024</samples>           <!-- W -->
        <resolution>1</resolution>
        <min_angle>-3.14159</min_angle>
        <max_angle>3.14159</max_angle>
      </horizontal>
      <vertical>
        <samples>64</samples>              <!-- H -->
        <resolution>1</resolution>
        <min_angle>${FOV_DOWN_RAD}</min_angle>   <!-- from configs/data.yaml -->
        <max_angle>${FOV_UP_RAD}</max_angle>
      </vertical>
    </scan>
    <range>
      <min>0.1</min>
      <max>50.0</max>
    </range>
  </ray>
  <update_rate>10</update_rate>
</sensor>
```

The `${FOV_*_RAD}` placeholders are filled by a small shell script at launch from `configs/data.yaml`. **This eliminates the train/deploy preprocessing mismatch by construction.**

### 12.2 Two URDF variants

- `twip.xacro`: full-physics TWIP. Falls over without balance controller.
- `twip_stabilized.xacro`: adds a virtual joint constraint that softly clamps base pitch to ±10° via a strong restoring spring/damper. This is the **D5=B primary** mode. Used for the policy episodes.

### 12.3 Cascaded PID balance node

`brob_control/balance_node.py`. Standard cascaded structure as in v1 §8.2. Tuned in the full-physics URDF as a **stretch goal**. For the headline diploma result we use the stabilized URDF and treat balance as solved.

### 12.4 Urban-like arena — `worlds/urban_arena.world`

20 × 20 m floor, perimeter walls, 8 box "buildings" (1 × 2 × 3 m), 6 cylinder "posts" (0.3 m radius, 2 m tall), arranged to mimic a city block. Random spawn poses defined in launch file via 30 named goal poses; episode runner picks one per episode.

### 12.5 Policy node — `src/brob/ros/policy_node.py`

Subscribes to `/scan`, projects to range image **using the same `project_to_range_image` from `src/brob/data/projection.py`**, normalizes with the same `normalizer.json`, runs the policy on CUDA if available else CPU, publishes `/policy/cmd_vel`.

### 12.6 Phase-6 acceptance

- [ ] `colcon build --symlink-install` clean
- [ ] `ros2 launch brob_robot sim.launch.py` opens Gazebo with TWIP-stabilized
- [ ] Robot teleop driving works
- [ ] `/scan` publishes `PointCloud2` at 10 Hz with 64 × 1024 fields
- [ ] LiDAR FOV in URDF matches `configs/data.yaml`
- [ ] Policy node loads a checkpoint and publishes `/policy/cmd_vel`
- [ ] Manual test drive with `policy_real` runs without crash for ≥ 30 s

**Phase-6 wall-clock: 8 hr.**

---

## 13. Phase 7 — Sim deployment & 270-episode evaluation

**Goal:** statistically valid Tier-3 result.

### 13.1 Episode protocol

```
For each policy in {real, synth, real+synth}:
  For each seed in {0, 1, 2}:
    For each episode_idx in 1..30:
      reset robot to spawn pose seeded by (seed, episode_idx)  ← deterministic
      randomize obstacle positions seeded by (seed, episode_idx)
      run for 60 s OR until collision
      log: collision, distance_traveled, time_alive, mean_vx,
           mean_abs_omega, mean_pitch_error
      save to results/tier3_episodes.csv
```

Total: 270 episodes. Each ≤ 60 s. Wall-clock at real-time speed = 4.5 hr; we run Gazebo at 2× real-time (typical) → ~2.5 hr.

### 13.2 Headline metrics

| Metric | Definition |
|---|---|
| Success rate | % of episodes with `time_alive ≥ 30 s ∧ no collision` |
| Mean distance traveled | `mean(distance_traveled)` |
| Edge-case behavior | `mean(|ω|)` conditional on `vx > 1.5` — proxy for willingness to turn under speed |

All reported as `mean ± 95 % bootstrap CI` over 90 episodes per policy (3 seeds × 30).

### 13.3 Phase-7 acceptance

- [ ] `results/tier3_episodes.csv` with 270 rows
- [ ] Headline metrics computed with CIs
- [ ] No system crashes; if a Gazebo crash happens, episode is rerun, not skipped
- [ ] Plots: success-rate bars w/ CIs, distance histograms, per-episode trajectory snapshots for top-3 / bottom-3 episodes per policy

**Phase-7 wall-clock: 4 hr code + 2.5 hr episode wall-clock.**

---

## 14. Phase 8 — Paper, figures, defense

### 14.1 Paper structure (8–10 pages, IEEE conference format)

Structure mirrors diploma objectives 1–6:

1. **Abstract** (200 w): hypothesis, three-tier eval, headline number on Tier-1 B_rare improvement.
2. **Introduction** (1.5 pp): problem, contributions, paper outline.
3. **Related work** (1 pp): TartanGround, range-image generative models, GAN-based augmentation in robotics, MMD.
4. **Method**:
   - 4.1 Data source and projection
   - 4.2 Conditioning
   - 4.3 CVAE-WGAN-GP
   - 4.4 Edge-case-targeted generation
   - 4.5 Three-tier evaluation
5. **Experiments**:
   - 5.1 Setup
   - 5.2 Generative quality (4-metric MMD + diversity)
   - 5.3 Tier-1: held-out bins
   - 5.4 Tier-2: unseen environment
   - 5.5 Tier-3: TWIP in Gazebo
   - 5.6 Ablations (cond-dim, KL-weight, synth-size, model size)
6. **Discussion** (1 pp): when synth helps, when it doesn't, limitations.
7. **Conclusion + future work**.

### 14.2 Figures (the full set)

| # | Figure | Source |
|---|---|---|
| 1 | Pipeline diagram | `paper/figures/pipeline.pdf` (draw.io) |
| 2 | Real vs synth range images, 4 pairs | from `notebooks/06_results.ipynb` |
| 3 | Real vs synth back-projected point clouds, top-down | open3d screenshot |
| 4 | (vx, ω) joint histogram with B_rare overlay | `04_kinematic_distribution.ipynb` |
| 5 | Conditioning sweep: fixed z, vary ω → 4 generated images | new |
| 6 | GAN training curves: critic, recon, KL, val-MMD | TensorBoard export |
| 7 | 4-metric MMD bar chart with CIs | `09_make_figures.py` |
| 8 | Tier-1 per-bin loss heatmap, three policies side-by-side | `09_make_figures.py` |
| 9 | Tier-1 B_rare aggregate bar chart with CIs | `09_make_figures.py` |
| 10 | Tier-2 unseen-env loss boxplots | `09_make_figures.py` |
| 11 | Tier-3 success rate bars with CIs | `09_make_figures.py` |
| 12 | Tier-3 example trajectory snapshots, top/bottom 3 per policy | Gazebo screenshots stitched |
| 13 | Diversity-per-cond plot | `09_make_figures.py` |
| 14 | Mode-collapse / posterior-collapse monitors | TensorBoard |

### 14.3 Defense slide deck (Beamer)

7-min talk, 12 slides max:
1. Title
2. Problem
3. Hypothesis H1
4. Method overview (pipeline)
5. CVAE-WGAN-GP detail
6. Edge-case region definition
7. Three-tier eval (key slide)
8. Tier-1 result
9. Tier-2 result
10. Tier-3 demo video (embedded)
11. Limitations
12. Conclusion

Q&A prep doc with 12 anticipated questions and 1-paragraph answers each, drawing from §1.4.

### 14.4 Phase-8 acceptance

- [ ] Paper compiles to PDF without warnings
- [ ] Every figure traceable to `09_make_figures.py` or a documented manual export
- [ ] Slides compile
- [ ] `README.md` quickstart reproduces from clean clone
- [ ] Demo video in repo
- [ ] `git tag v1.0`

**Phase-8 wall-clock: 10–12 hr.**

---

## 15. Risk register (sorted by impact × likelihood)

Numbering inherits v1 prefixes; `R-D` items added in this revision are new.

| # | Risk | L | I | Mitigation |
|---|---|---|---|---|
| R-D1 | Synth doesn't help anywhere | High | High | Held-out-bin design (§3) keeps a negative result publishable |
| R-D2 | Mode collapse | Med | High | Diversity loss term + per-cond variance monitor |
| R-D3 | Posterior collapse (KL → 0) | Med | High | KL warmup (5k iters) + monitor alert |
| R-D4 | Sim-to-sim domain gap | Med | High | LiDAR plugin params from `configs/data.yaml`; same Python projection imported in policy node |
| R-D5 | TWIP balance instability obscures perception result | Med | High | Virtual-stabilizer URDF as PRIMARY; full physics is bonus |
| R-D6 | One trajectory too few for GAN | Resolved by D2=B | — | 3 trajectories now |
| R-D7 | Defense Q on TWIP-vs-diff-drive kinematic mismatch | High | Low | §1.4 pre-baked answer |
| R1 | WSL Gazebo GUI fails | Med | High | WSLg confirmed working; fallback X-forwarding |
| R2 | GAN diverges | Med | High | Drop critic → pure CVAE (fallback ladder step 3) |
| R5 | OOM during GAN training | Med | High | Drop to 64×512; batch 4; gradient checkpointing |
| R8 | Gazebo crashes on TWIP spawn | Med | Med | Stabilized URDF path is simpler; fewer crash modes |
| R9 | Disk fills | Low | Med | data/ gitignored; image zips skipped; ~30 GB headroom needed |
| R10 | Paper takes longer | High | Med | Phase-8 has buffer; cut to 8 pp; reuse §1.4 text |
| R-D8 | TartanGround download portal slow / requires academic email | Med | Med | Begin downloads on day 1 of Phase-1; use mirror if available |
| R-D9 | ModNeighborhood unavailable | Low | Low | Fallback list: OldtownSummer → NordicHarbor |

---

## 16. Fallback ladder (cumulative cuts if behind schedule)

In order, least painful first. You should never need to go below step 4.

1. **Drop ablations** in Phase-8. Headline 3-policy comparison stays.
2. **Drop ResNet-18 policy variant.** Stick with the small CNN.
3. **Drop full-physics TWIP attempt.** Use stabilized URDF only — already the primary.
4. **Drop critic.** Pure CVAE generator. The diploma still holds; reframe section 4.3 as "we found CVAE alone sufficient under our compute budget."
5. **Drop Tier-2.** Single-environment evaluation. Title slightly weaker.
6. **Drop Tier-3.** Pure-paper diploma — no Gazebo deployment. Last resort.
7. **Skip self-balancing entirely.** Use diff-drive only and rename. Worst case.

---

## 17. Quick reference (cheat-sheet)

```bash
# Activate (in WSL — auto from .bashrc)
conda activate brob
source /opt/ros/humble/setup.bash
source /mnt/c/dev/brob-synth/ros_ws/install/setup.bash 2>/dev/null

cd /mnt/c/dev/brob-synth

# Daily commits (only after pytest)
pytest && git add -A && git commit -m "phaseN: <summary>" && git push

# Run any phase script
python scripts/02_audit_data.py
python scripts/03_preprocess.py
python scripts/04_train_gan.py --seed 0
python scripts/05_generate.py
python scripts/06_train_policy.py --mode real_plus_synth --seed 0
python scripts/07_eval_offline.py
bash   scripts/08_eval_gazebo.sh

# TensorBoard (browse from Windows: localhost:6006)
tensorboard --logdir runs/ --bind_all

# GPU memory
nvidia-smi --query-gpu=memory.used,memory.total --format=csv

# Build ROS workspace
cd ros_ws && colcon build --symlink-install && source install/setup.bash

# Kill all gazebo
pkill -9 gazebo gzserver gzclient

# Sanity: ROS topics
ros2 topic list
ros2 topic hz /scan
ros2 topic echo /policy/cmd_vel --once
```

---

## 18. Glossary

- **CVAE** — Conditional Variational Autoencoder.
- **WGAN-GP** — Wasserstein GAN with Gradient Penalty.
- **MMD** — Maximum Mean Discrepancy.
- **TWIP** — Two-Wheeled Inverted Pendulum.
- **Range image** — 2-D LiDAR representation, pixels are depths at (vertical channel, azimuth bin) bins.
- **Cascaded PID** — Two PID loops in series (outer sets setpoint for inner).
- **Domain gap** — Distribution mismatch between train and deploy.
- **B_rare** — The set of low-density `(vx, ω)` bins in our training distribution; the diploma's edge-case region.
- **Tier-1/2/3** — Held-out bins / unseen environment / Gazebo deployment evaluations.
- **Posterior collapse** — VAE failure mode where the decoder ignores z.
- **Mode collapse** — GAN failure mode where the generator outputs the same sample for varied input.
- **Z-score normalization** — `x → (x - μ) / σ`, fitted on training set only.

---

## 19. Final checklist before defense

- [ ] Repo public on GitHub, no broken links
- [ ] Quickstart reproduces from clean clone in WSL
- [ ] All phases 0–8 acceptance criteria met
- [ ] All `pytest` tests pass
- [ ] Demo video in repo + LinkedIn-ready
- [ ] Paper PDF in `paper/`
- [ ] Slides PDF in `paper/slides/`
- [ ] All 3 GAN ckpts preserved
- [ ] All 9 policy ckpts preserved
- [ ] `results/*.csv` preserved
- [ ] Tag `v1.0` pushed
- [ ] Spoken talk rehearsed end-to-end at least twice
- [ ] Q&A doc reviewed
- [ ] Backup of repo on a second drive

---

## 20. What happens next (immediate, after you read this)

The very next actions, in strict order:

1. **You** confirm Phase 0.1 (`wsl --status`, `nvidia-smi` in WSL, `python -c "import torch; print(torch.cuda.is_available())"`).
2. **You** start the two TartanGround downloads (Phase 7.1) — they run for hours, can begin now.
3. **Me** writes `scripts/00_setup_check.sh`, `.gitignore`, `LICENSE`, `tests/` skeleton, `pyproject.toml` deps update. Initial commit.
4. **Me** writes `scripts/02_audit_data.py` and the audit notebooks. They will run as soon as the downloads finish.
5. **You** point PyCharm at WSL conda interpreter (Phase 6.1.5).
6. **You** run `bash scripts/00_setup_check.sh` — if green, phase 0 done.
7. We sync, then I begin Phase 1.

Time budget summary:

| Phase | Wall-clock estimate |
|---|---|
| 0 — WSL & git | 2–3 hr |
| 1 — Validation & audit | 4–6 hr (with downloads) |
| 2 — Pipeline | 4–5 hr |
| 3 — GAN code + training | 6 hr code + 30–36 hr training (background) |
| 4 — Generation | 2–3 hr |
| 5 — Policy code + training | 4 hr code + 6 hr training |
| 6 — Robot + sim | 8 hr |
| 7 — Episodes | 4 hr code + 2.5 hr episodes |
| 8 — Paper + slides | 10–12 hr |
| **Total active work** | **~50 hr coding** + **~45 hr training/episode wall-clock** (overlapping) |

Realistic calendar: **3 weeks** of part-time work, or **~10 days** of full-time focus, with overnight training cycles overlapped against daytime code work.

---

*End of plan. Update this document, not the conversation, when decisions change.*
