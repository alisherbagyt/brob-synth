"""Phase-5 policy trainer (MASTER_PLAN section 11).

A single trainer that handles all three modes:

    real            -> RangeImageDataset(split='gan_train')
    synth           -> RangeImageDataset(split='synth_train')
    real_plus_synth -> RangeImageDataset(split='real_plus_synth')

Common training spec across modes (only the data changes, MASTER_PLAN
section 11.1 / 11.2):

    - Architecture from configs/policy.yaml ('small_cnn' headline,
      'resnet18' ablation).
    - Smooth-L1 loss on PHYSICAL (vx, omega) -- the policy regresses raw
      units, NOT the z-scored cond used by the GAN encoder. The dataset is
      constructed with `normalize_cond=False` for the policy path.
    - Adam lr 1e-3, batch 32, 30 epochs.
    - 10 % val split held out from the trainer's data, with early stopping
      on val loss (patience configurable; default 5 epochs).
    - fp16 autocast on CUDA, full fp32 on CPU.
    - TensorBoard scalars + a final history.json in the run dir.

The trainer writes:
    runs/policy_<mode>_seed<N>/
        best.pth        -- best (lowest) val-loss checkpoint
        last.pth        -- final-epoch checkpoint
        history.json    -- per-epoch train/val numbers
        config_snapshot.json
        events.out.*    -- TensorBoard
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.tensorboard import SummaryWriter

from brob.data.dataset import RangeImageDataset
from brob.models.policy import build_policy, policy_param_count


# ---------------------------------------------------------------------------
# Defaults (configs/policy.yaml overrides)
# ---------------------------------------------------------------------------

DEFAULT_CFG: dict[str, Any] = {
    "arch": "small_cnn",
    "dropout": 0.1,
    "in_ch": 1,
    "optimizer": "adam",
    "lr": 1e-3,
    "weight_decay": 0.0,
    "betas": [0.9, 0.999],
    "batch_size": 32,
    "num_workers": 2,
    "amp": True,
    "grad_clip_norm": 5.0,
    "epochs": 30,
    "val_fraction": 0.10,
    "val_min_frames": 256,
    "early_stopping_patience": 5,
    "loss": "smooth_l1",
    "smooth_l1_beta": 1.0,
    "log_every": 50,
    "log_dir": "runs/policy",
    "manifest_csv": "data/processed/manifest.csv",
    "synth_manifest_csv": "data/synthetic/manifest.csv",
    "normalizer_path": "data/processed/normalizer.json",
    "seed_python": True,
    # H1 fix (Phase-5 v2): for real_plus_synth, validate on REAL frames only
    # and downweight synth in the train loss. Defaults are no-ops for the
    # real-only and synth-only modes; they only kick in for real_plus_synth.
    "real_only_val": False,
    "synth_loss_weight": 1.0,
}


@dataclass
class PolicyTrainHistory:
    epochs: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    train_vx_loss: list[float] = field(default_factory=list)
    train_om_loss: list[float] = field(default_factory=list)
    val_vx_loss: list[float] = field(default_factory=list)
    val_om_loss: list[float] = field(default_factory=list)
    learning_rate: list[float] = field(default_factory=list)
    seconds_per_epoch: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Dataset wiring
# ---------------------------------------------------------------------------

VALID_MODES = ("real", "synth", "real_plus_synth")

_MODE_TO_SPLIT = {
    "real": "gan_train",
    "synth": "synth_train",
    "real_plus_synth": "real_plus_synth",
}


def _build_dataset(
    mode: str,
    cfg: dict[str, Any],
    repo_root: str,
) -> RangeImageDataset:
    if mode not in VALID_MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {VALID_MODES}")
    split = _MODE_TO_SPLIT[mode]

    def _abs(p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(repo_root, p)

    real_manifest = _abs(str(cfg["manifest_csv"]))
    synth_manifest = _abs(str(cfg["synth_manifest_csv"]))
    normalizer = _abs(str(cfg["normalizer_path"]))

    return RangeImageDataset(
        manifest_csv=real_manifest,
        split=split,
        normalizer=normalizer,                      # required for image norm parity
        synth_manifest_csv=synth_manifest if split != "gan_train" else None,
        normalize_cond=False,                       # policy regresses physical units
        normalize_image=True,
    )


def _split_train_val(
    dataset: Dataset,
    val_fraction: float,
    val_min_frames: int,
    seed: int,
    real_only_val: bool = False,
) -> tuple[Subset, Subset]:
    n = len(dataset)
    n_val = max(int(val_min_frames), int(round(n * float(val_fraction))))
    n_val = min(n_val, max(1, n // 5))              # safety: never > 20 % val
    if n_val >= n:
        n_val = max(1, n // 5)
    g = torch.Generator().manual_seed(int(seed) + 13)

    if real_only_val and hasattr(dataset, "manifest") and "source" in dataset.manifest.columns:
        # Stratified val: pull val frames ONLY from `source == "real"`. Train
        # gets the remaining real frames + ALL synth frames. This makes early
        # stopping a function of real-data fit, not the synth-dominated mix.
        src = dataset.manifest["source"].astype(str).to_numpy()
        real_idx = np.where(src == "real")[0]
        synth_idx = np.where(src != "real")[0]
        n_val = min(int(n_val), max(1, len(real_idx) // 5))     # cap at 20 % of real
        n_val = max(int(n_val), 1)
        perm = torch.randperm(len(real_idx), generator=g).tolist()
        real_perm = real_idx[perm]
        val_idx = real_perm[:n_val].tolist()
        train_real = real_perm[n_val:].tolist()
        train_idx = list(train_real) + list(synth_idx.tolist())
        # Shuffle train indices so synth doesn't all sit at the tail of an epoch.
        g2 = torch.Generator().manual_seed(int(seed) + 17)
        order = torch.randperm(len(train_idx), generator=g2).tolist()
        train_idx = [train_idx[i] for i in order]
        return Subset(dataset, train_idx), Subset(dataset, val_idx)

    idx = torch.randperm(n, generator=g).tolist()
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    return Subset(dataset, train_idx), Subset(dataset, val_idx)


class _WeightedRangeDataset(Dataset):
    """Wrap a `RangeImageDataset` (or a Subset of one) so __getitem__ returns
    `(img, cond, weight)`. Used to downweight synth frames in the train loss.
    """

    def __init__(self, base: Dataset, weights: np.ndarray | list[float]) -> None:
        self.base = base
        w = np.asarray(weights, dtype=np.float32)
        if len(w) != len(base):
            raise ValueError(
                f"weights length {len(w)} != base dataset length {len(base)}"
            )
        self.weights = w

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img, cond = self.base[i]
        return img, cond, torch.tensor(float(self.weights[i]), dtype=torch.float32)


def _build_train_weights(
    train_subset: Subset,
    base_dataset: Dataset,
    synth_loss_weight: float,
) -> np.ndarray | None:
    """Return per-sample weights for the train subset, or None if no weighting
    is needed (every sample weighs 1.0).
    """
    if abs(float(synth_loss_weight) - 1.0) < 1e-9:
        return None
    if not hasattr(base_dataset, "manifest") or "source" not in base_dataset.manifest.columns:
        return None
    src = base_dataset.manifest["source"].astype(str).to_numpy()
    indices = np.asarray(train_subset.indices, dtype=np.int64)
    sub_src = src[indices]
    w = np.where(sub_src == "real", 1.0, float(synth_loss_weight)).astype(np.float32)
    return w


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def _make_criterion(name: str, beta: float) -> nn.Module:
    if name == "smooth_l1":
        return nn.SmoothL1Loss(beta=float(beta))
    if name == "mse":
        return nn.MSELoss()
    raise ValueError(f"unknown loss {name!r}")


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class PolicyTrainer:
    """Train a steering policy under one of the three Phase-5 configurations."""

    def __init__(
        self,
        mode: str,
        config: dict[str, Any],
        seed: int,
        repo_root: str,
        log_dir_override: str | None = None,
    ) -> None:
        self.cfg = {**DEFAULT_CFG, **(config or {})}
        if mode not in VALID_MODES:
            raise ValueError(f"unknown mode {mode!r}")
        self.mode = mode
        self.seed = int(seed)
        self.repo_root = repo_root

        if bool(self.cfg.get("seed_python", True)):
            _seed_everything(self.seed)

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_cuda = self.device.type == "cuda"
        self.amp = bool(self.cfg.get("amp", True)) and self.is_cuda

        # Dataset + split. The H1 fix only kicks in for real_plus_synth: pull
        # val from real frames only, and downweight synth in the train loss.
        self.dataset = _build_dataset(self.mode, self.cfg, repo_root=repo_root)
        real_only_val = bool(self.cfg.get("real_only_val", False)) and (self.mode == "real_plus_synth")
        synth_loss_weight = float(self.cfg.get("synth_loss_weight", 1.0)) if self.mode == "real_plus_synth" else 1.0
        self.real_only_val = real_only_val
        self.synth_loss_weight = synth_loss_weight

        train_subset, val_subset = _split_train_val(
            self.dataset,
            val_fraction=float(self.cfg["val_fraction"]),
            val_min_frames=int(self.cfg["val_min_frames"]),
            seed=self.seed,
            real_only_val=real_only_val,
        )
        self.train_subset = train_subset
        self.val_subset = val_subset

        # Per-sample weighting for the train subset (None == uniform).
        self._train_weights = _build_train_weights(
            train_subset=train_subset,
            base_dataset=self.dataset,
            synth_loss_weight=synth_loss_weight,
        )
        if self._train_weights is not None:
            train_dataset_for_loader: Dataset = _WeightedRangeDataset(train_subset, self._train_weights)
        else:
            train_dataset_for_loader = train_subset

        self.train_loader = DataLoader(
            train_dataset_for_loader,
            batch_size=int(self.cfg["batch_size"]),
            shuffle=True,
            num_workers=int(self.cfg["num_workers"]),
            pin_memory=self.is_cuda,
            drop_last=True,
            persistent_workers=int(self.cfg["num_workers"]) > 0,
        )
        self.val_loader = DataLoader(
            val_subset,
            batch_size=max(64, int(self.cfg["batch_size"])),
            shuffle=False,
            num_workers=int(self.cfg["num_workers"]),
            pin_memory=self.is_cuda,
            persistent_workers=int(self.cfg["num_workers"]) > 0,
        )

        # Model
        self.policy = build_policy(
            arch=str(self.cfg["arch"]),
            in_ch=int(self.cfg["in_ch"]),
            dropout=float(self.cfg["dropout"]),
            seed=self.seed,
        ).to(self.device)
        self.n_params = policy_param_count(self.policy)

        # Optim
        betas = tuple(float(b) for b in self.cfg["betas"])
        self.optimizer = optim.Adam(
            self.policy.parameters(),
            lr=float(self.cfg["lr"]),
            weight_decay=float(self.cfg["weight_decay"]),
            betas=betas,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.criterion = _make_criterion(str(self.cfg["loss"]),
                                          float(self.cfg["smooth_l1_beta"]))

        # Logging dir: log_dir_override > cfg.log_dir + suffix
        if log_dir_override:
            log_dir = log_dir_override
        else:
            base = str(self.cfg["log_dir"])
            log_dir = os.path.join(repo_root, f"{base}_{self.mode}_seed{self.seed}")
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir
        self.writer = SummaryWriter(self.log_dir)
        with open(os.path.join(self.log_dir, "config_snapshot.json"), "w") as f:
            json.dump({**self.cfg, "mode": self.mode, "seed": self.seed,
                       "n_train": len(self.train_subset),
                       "n_val": len(self.val_subset),
                       "n_params": self.n_params,
                       "device": str(self.device),
                       "real_only_val_active": bool(self.real_only_val),
                       "synth_loss_weight_active": float(self.synth_loss_weight)}, f, indent=2)

        self.history = PolicyTrainHistory()
        self.best_val_loss = math.inf
        self.best_epoch = -1

    # ---------------------------------------------------------------- step --
    def _train_one_epoch(self, epoch: int) -> dict[str, float]:
        self.policy.train()
        sum_loss, sum_vx, sum_om, n_batches = 0.0, 0.0, 0.0, 0
        log_every = int(self.cfg["log_every"])
        beta = float(self.cfg["smooth_l1_beta"])
        for batch_idx, batch in enumerate(self.train_loader, 1):
            if len(batch) == 3:
                imgs, conds, weights = batch
                weights = weights.to(self.device, non_blocking=True).float()
            else:
                imgs, conds = batch
                weights = None
            imgs = imgs.to(self.device, non_blocking=True)
            targets = conds.to(self.device, non_blocking=True).float()    # physical (vx, omega)

            self.optimizer.zero_grad(set_to_none=True)
            if self.amp:
                with torch.amp.autocast("cuda"):
                    preds = self.policy(imgs)
                    if weights is None:
                        loss = self.criterion(preds, targets)
                    else:
                        per_sample = F.smooth_l1_loss(
                            preds, targets, beta=beta, reduction="none"
                        ).mean(dim=1)                        # (B,) over (vx, omega)
                        wsum = weights.sum().clamp_min(1e-8)
                        loss = (per_sample * weights).sum() / wsum
                self.scaler.scale(loss).backward()
                if float(self.cfg["grad_clip_norm"]) > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.policy.parameters(),
                        max_norm=float(self.cfg["grad_clip_norm"]),
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                preds = self.policy(imgs)
                if weights is None:
                    loss = self.criterion(preds, targets)
                else:
                    per_sample = F.smooth_l1_loss(
                        preds, targets, beta=beta, reduction="none"
                    ).mean(dim=1)
                    wsum = weights.sum().clamp_min(1e-8)
                    loss = (per_sample * weights).sum() / wsum
                loss.backward()
                if float(self.cfg["grad_clip_norm"]) > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.policy.parameters(),
                        max_norm=float(self.cfg["grad_clip_norm"]),
                    )
                self.optimizer.step()

            with torch.no_grad():
                # Component-wise smooth-L1 (matches scripts/09_eval_offline.py).
                # NOTE: this is the unweighted batch mean for diagnostic logging
                # only; the gradient `loss` above already used weights.
                comp = F.smooth_l1_loss(preds.detach().float(),
                                         targets.float(),
                                         beta=beta,
                                         reduction="none").mean(dim=0)
            sum_loss += float(loss.item())
            sum_vx += float(comp[0].item())
            sum_om += float(comp[1].item())
            n_batches += 1

            if log_every > 0 and (batch_idx % log_every == 0):
                step = (epoch - 1) * len(self.train_loader) + batch_idx
                self.writer.add_scalar("Train/Batch_Loss", float(loss.item()), step)

        n = max(n_batches, 1)
        return {"loss": sum_loss / n,
                "vx_loss": sum_vx / n,
                "om_loss": sum_om / n,
                "n_batches": n}

    @torch.no_grad()
    def _validate(self) -> dict[str, float]:
        self.policy.eval()
        sum_loss, sum_vx, sum_om, n_samples = 0.0, 0.0, 0.0, 0
        for imgs, conds in self.val_loader:
            imgs = imgs.to(self.device, non_blocking=True)
            targets = conds.to(self.device, non_blocking=True).float()
            if self.amp:
                with torch.amp.autocast("cuda"):
                    preds = self.policy(imgs)
            else:
                preds = self.policy(imgs)
            comp = F.smooth_l1_loss(preds.float(), targets.float(),
                                     beta=float(self.cfg["smooth_l1_beta"]),
                                     reduction="none")
            n = imgs.size(0)
            sum_loss += float(comp.mean(dim=1).sum().item())
            sum_vx += float(comp[:, 0].sum().item())
            sum_om += float(comp[:, 1].sum().item())
            n_samples += int(n)
        n_safe = max(n_samples, 1)
        return {"loss": sum_loss / n_safe,
                "vx_loss": sum_vx / n_safe,
                "om_loss": sum_om / n_safe,
                "n_samples": n_samples}

    # ---------------------------------------------------------- checkpoints --
    def _save_checkpoint(self, tag: str, epoch: int, val_loss: float) -> str:
        path = os.path.join(self.log_dir, f"{tag}.pth")
        torch.save({
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict() if self.amp else None,
            "epoch": int(epoch),
            "val_loss": float(val_loss),
            "config": self.cfg,
            "mode": self.mode,
            "seed": int(self.seed),
            "n_params": int(self.n_params),
        }, path)
        return path

    # ----------------------------------------------------------- main loop --
    def train(self) -> dict[str, Any]:
        epochs = int(self.cfg["epochs"])
        patience = int(self.cfg["early_stopping_patience"])
        epochs_no_improve = 0

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            tr = self._train_one_epoch(epoch)
            val = self._validate()
            dt = time.time() - t0

            self.history.epochs.append(epoch)
            self.history.train_loss.append(float(tr["loss"]))
            self.history.val_loss.append(float(val["loss"]))
            self.history.train_vx_loss.append(float(tr["vx_loss"]))
            self.history.train_om_loss.append(float(tr["om_loss"]))
            self.history.val_vx_loss.append(float(val["vx_loss"]))
            self.history.val_om_loss.append(float(val["om_loss"]))
            self.history.learning_rate.append(float(self.optimizer.param_groups[0]["lr"]))
            self.history.seconds_per_epoch.append(float(dt))

            self.writer.add_scalar("Loss/Train", tr["loss"], epoch)
            self.writer.add_scalar("Loss/Val", val["loss"], epoch)
            self.writer.add_scalar("Loss/Train_vx", tr["vx_loss"], epoch)
            self.writer.add_scalar("Loss/Train_omega", tr["om_loss"], epoch)
            self.writer.add_scalar("Loss/Val_vx", val["vx_loss"], epoch)
            self.writer.add_scalar("Loss/Val_omega", val["om_loss"], epoch)
            self.writer.add_scalar("Time/Epoch_s", dt, epoch)

            print(f"[{self.mode} seed{self.seed}] epoch {epoch:>3d}/{epochs} "
                  f"  train {tr['loss']:.5f}  val {val['loss']:.5f}"
                  f"  vx_val {val['vx_loss']:.4f}  om_val {val['om_loss']:.4f}"
                  f"  ({dt:.1f}s)")

            if val["loss"] < self.best_val_loss:
                self.best_val_loss = float(val["loss"])
                self.best_epoch = int(epoch)
                self._save_checkpoint("best", epoch=epoch, val_loss=val["loss"])
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if patience > 0 and epochs_no_improve >= patience:
                    print(f"[{self.mode} seed{self.seed}] early stopping at epoch {epoch} "
                          f"(no val improvement for {patience} epochs)")
                    break

        # Final ckpt + history dump
        last_path = self._save_checkpoint(
            "last",
            epoch=self.history.epochs[-1] if self.history.epochs else 0,
            val_loss=self.history.val_loss[-1] if self.history.val_loss else float("nan"),
        )
        with open(os.path.join(self.log_dir, "history.json"), "w") as f:
            json.dump(self.history.to_dict(), f, indent=2)

        summary = {
            "mode": self.mode,
            "seed": int(self.seed),
            "arch": str(self.cfg["arch"]),
            "n_params": int(self.n_params),
            "n_train": len(self.train_subset),
            "n_val": len(self.val_subset),
            "real_only_val_active": bool(self.real_only_val),
            "synth_loss_weight_active": float(self.synth_loss_weight),
            "best_epoch": int(self.best_epoch),
            "best_val_loss": float(self.best_val_loss),
            "final_train_loss": float(self.history.train_loss[-1]) if self.history.train_loss else float("nan"),
            "final_val_loss": float(self.history.val_loss[-1]) if self.history.val_loss else float("nan"),
            "epochs_completed": int(self.history.epochs[-1]) if self.history.epochs else 0,
            "log_dir": self.log_dir,
            "best_ckpt": os.path.join(self.log_dir, "best.pth"),
            "last_ckpt": last_path,
            "device": str(self.device),
        }
        with open(os.path.join(self.log_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        self.writer.flush()
        self.writer.close()
        return summary


def train_one_run(
    mode: str,
    seed: int,
    config: dict[str, Any],
    repo_root: str,
    log_dir_override: str | None = None,
) -> dict[str, Any]:
    """Convenience entry point used by scripts/08_train_policy.py and tests."""
    trainer = PolicyTrainer(
        mode=mode, seed=int(seed), config=config,
        repo_root=repo_root, log_dir_override=log_dir_override,
    )
    return trainer.train()
