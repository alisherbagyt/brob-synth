"""CVAE-WGAN-GP trainer for Phase-3 (MASTER_PLAN section 9).

Implements the full Phase-3 contract:

    * Encoder/Decoder/Critic forward pass at 64x1024 in fp16 AMP, with the
      gradient penalty held in fp32 to avoid numerical issues.
    * KL warmup: β_kl(s) = kl_weight * min(1, s / kl_warmup_steps).
    * Diversity penalty L_div = -Var_z(decoder(z, cond)).
    * Validation MMD on a held-out slice every `val_every` steps.
    * Mode-collapse and posterior-collapse monitors with per-step alerts.
    * TensorBoard image grid: real / recon / sampled @ matched / sampled @ random.
    * Best-checkpoint tracking by the validation MMD curve.
    * 'Smoke' mode for quick end-to-end validation (set `total_iters` low and
      `val_every` low; the trainer uses the same code path as full training).

Multiplied alongside the v1 code we keep backward-compatible behaviour for
`recon_weight`, `kl_weight`, `n_critic`, and `gp_weight` (they keep their
configs/gan.yaml meaning), and we introduce three new keys with defaults:

    kl_warmup_steps : 5000
    diversity_weight : 0.05
    val_every : 1000
    val_frames : 256

Trainer is deterministic at the per-step level when `seed` is supplied.
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from brob.eval.mmd import image_mmd2
from brob.losses.diversity import diversity_loss
from brob.losses.kl import kl_divergence
from brob.losses.recon import reconstruction_loss
from brob.losses.wgan_gp import gradient_penalty
from brob.models.critic import Critic
from brob.models.decoder import Decoder
from brob.models.encoder import Encoder
from brob.train.callbacks import (
    KLCollapseMonitor,
    ModeCollapseMonitor,
    ValidationMMD,
    estimate_real_pixel_variance,
    kl_warmup,
)


# ---------------------------------------------------------------------------
# Default configuration. configs/gan.yaml overrides these.
# ---------------------------------------------------------------------------

DEFAULT_CFG: dict[str, Any] = {
    "batch_size": 8,
    "latent_dim": 128,
    "cond_dim": 2,
    "lr_G": 1e-4,
    "lr_C": 1e-4,
    "n_critic": 5,
    "gp_weight": 10.0,
    "recon_weight": 50.0,
    "kl_weight": 0.1,
    "kl_warmup_steps": 5000,
    "diversity_weight": 0.05,
    "diversity_n_z": 4,
    "total_iters": 30_000,
    "log_every": 50,
    "sample_every": 500,
    "ckpt_every": 2_000,
    "val_every": 1_000,
    "val_frames": 256,
    "log_dir": "runs/gan",
    "seed": 0,
    "kl_collapse_threshold": 0.1,
    "kl_collapse_consecutive": 3,
    "mode_collapse_min_ratio": 0.01,
    "mode_collapse_n_z": 16,
    "amp": True,
    "num_workers": 2,
}


@dataclass
class TrainHistory:
    """Lightweight in-memory history -- mirrored to TensorBoard but also
    serialised to `<log_dir>/history.json` so the diagnostics notebook can
    parse it without spinning up TensorBoard.
    """

    steps: list[int] = field(default_factory=list)
    loss_C: list[float] = field(default_factory=list)
    loss_G_adv: list[float] = field(default_factory=list)
    loss_recon: list[float] = field(default_factory=list)
    loss_kl: list[float] = field(default_factory=list)
    loss_div: list[float] = field(default_factory=list)
    beta_kl: list[float] = field(default_factory=list)
    val_mmd_steps: list[int] = field(default_factory=list)
    val_mmd_recon: list[float] = field(default_factory=list)
    val_mmd_sampled: list[float] = field(default_factory=list)
    mode_collapse_alerts: list[int] = field(default_factory=list)
    kl_collapse_alerts: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


# ---------------------------------------------------------------------------
# Determinism helpers
# ---------------------------------------------------------------------------

def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class GANTrainer:
    def __init__(
        self,
        dataloader: DataLoader,
        config: dict[str, Any],
        val_dataset: Dataset | None = None,
        val_bin_ids: list[int] | None = None,
    ) -> None:
        self.cfg = {**DEFAULT_CFG, **(config or {})}

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_cuda = self.device.type == "cuda"
        self.amp = bool(self.cfg.get("amp", True)) and self.is_cuda

        _seed_everything(int(self.cfg["seed"]))

        self.dl = dataloader
        self.val_dataset = val_dataset
        self._val_full_bin_ids = list(val_bin_ids) if val_bin_ids is not None else None
        # _build_val_loader subsets the dataset; we capture the matching bin
        # ids slice in self.val_bin_ids so the validation MMD lines up.
        self.val_bin_ids: list[int] | None = None
        self.val_loader = self._build_val_loader(val_dataset)

        # Models
        latent = int(self.cfg["latent_dim"])
        cond_dim = int(self.cfg["cond_dim"])
        self.encoder = Encoder(latent=latent).to(self.device)
        self.decoder = Decoder(latent=latent, cond_dim=cond_dim).to(self.device)
        self.critic = Critic(cond_dim=cond_dim).to(self.device)

        # Optimisers (Adam(0.5, 0.9) is the WGAN-GP default)
        self.opt_G = optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=float(self.cfg["lr_G"]), betas=(0.5, 0.9),
        )
        self.opt_C = optim.Adam(
            self.critic.parameters(),
            lr=float(self.cfg["lr_C"]), betas=(0.5, 0.9),
        )

        # AMP scalers (only used when self.amp is True)
        self.scaler_G = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.scaler_C = torch.amp.GradScaler("cuda", enabled=self.amp)

        # Logging
        self.log_dir = self.cfg["log_dir"]
        os.makedirs(self.log_dir, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir)
        self.history = TrainHistory()

        # Monitors
        self.kl_monitor = KLCollapseMonitor(
            threshold=float(self.cfg["kl_collapse_threshold"]),
            consecutive=int(self.cfg["kl_collapse_consecutive"]),
        )
        self.mode_monitor = ModeCollapseMonitor(
            n_z_samples=int(self.cfg["mode_collapse_n_z"]),
            min_ratio=float(self.cfg["mode_collapse_min_ratio"]),
        )
        self.val_mmd = ValidationMMD()

        self.best_val_mmd = math.inf
        self.best_step = -1

        # Save config snapshot
        with open(os.path.join(self.log_dir, "config_snapshot.json"), "w") as f:
            json.dump(self.cfg, f, indent=2)

    # ---------------------------------------------------------------- val --
    def _build_val_loader(self, ds: Dataset | None) -> DataLoader | None:
        if ds is None or len(ds) == 0:
            return None
        n_val = min(int(self.cfg.get("val_frames", 256)), len(ds))
        # Use a small fixed shuffle; we want reproducible val frames per seed.
        gen = torch.Generator().manual_seed(int(self.cfg["seed"]) + 99991)
        idx = torch.randperm(len(ds), generator=gen)[:n_val].tolist()
        subset = torch.utils.data.Subset(ds, idx)
        if self._val_full_bin_ids is not None:
            self.val_bin_ids = [int(self._val_full_bin_ids[i]) for i in idx]
        return DataLoader(
            subset,
            batch_size=min(64, n_val),
            shuffle=False,
            num_workers=0,
            pin_memory=self.is_cuda,
        )

    # -------------------------------------------------------------- helpers --
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def _autocast(self):
        if self.amp:
            return torch.amp.autocast("cuda")
        # Pass-through context manager when AMP is disabled (CPU smoke runs).
        return _NullCtx()

    def _train_modes(self) -> None:
        self.encoder.train()
        self.decoder.train()
        self.critic.train()

    def _eval_modes(self) -> None:
        self.encoder.eval()
        self.decoder.eval()
        self.critic.eval()

    # -------------------------------------------------------------- monitors --
    @torch.no_grad()
    def _initialize_mode_reference(self) -> None:
        """Estimate the training-data per-pixel variance once, on a small
        slice of the dataloader. This is the reference the mode-collapse
        monitor compares per-cond decoder variance to."""
        var = estimate_real_pixel_variance(self.dl, max_batches=10, device=self.device)
        self.mode_monitor.set_reference(var)
        self.writer.add_scalar("Reference/RealPixelVariance", var, 0)

    # --------------------------------------------------------------- step --
    def _critic_step(self, real_imgs: torch.Tensor, conds: torch.Tensor) -> float:
        loss_C_value = 0.0
        for _ in range(int(self.cfg["n_critic"])):
            self.opt_C.zero_grad(set_to_none=True)
            with self._autocast():
                with torch.no_grad():
                    mu, logvar = self.encoder(real_imgs)
                    z = self.reparameterize(mu, logvar)
                    fake_imgs = self.decoder(z, conds)
                real_score = self.critic(real_imgs, conds)
                fake_score = self.critic(fake_imgs, conds)
                loss_C_wasserstein = fake_score.mean() - real_score.mean()
            # GP runs in fp32 so the autograd graph stays stable.
            with torch.amp.autocast("cuda", enabled=False):
                gp = gradient_penalty(
                    self.critic,
                    real_imgs.float(),
                    fake_imgs.float(),
                    conds.float(),
                    self.device,
                )
            loss_C = loss_C_wasserstein + float(self.cfg["gp_weight"]) * gp
            self.scaler_C.scale(loss_C).backward()
            self.scaler_C.step(self.opt_C)
            self.scaler_C.update()
            loss_C_value = float(loss_C.item())
        return loss_C_value

    def _generator_step(
        self,
        real_imgs: torch.Tensor,
        conds: torch.Tensor,
        step: int,
    ) -> tuple[float, float, float, float, float, float]:
        beta_kl = kl_warmup(step, float(self.cfg["kl_weight"]),
                            int(self.cfg["kl_warmup_steps"]))
        beta_div = float(self.cfg["diversity_weight"])
        self.opt_G.zero_grad(set_to_none=True)
        with self._autocast():
            mu, logvar = self.encoder(real_imgs)
            z = self.reparameterize(mu, logvar)
            recon_imgs = self.decoder(z, conds)
            fake_score = self.critic(recon_imgs, conds)

            loss_G_adv = -fake_score.mean()
            loss_recon = reconstruction_loss(real_imgs, recon_imgs)
            loss_kl = kl_divergence(mu, logvar)
            loss_div = (
                diversity_loss(self.decoder, conds, int(self.cfg["latent_dim"]),
                               n_samples=int(self.cfg["diversity_n_z"]))
                if beta_div > 0
                else torch.tensor(0.0, device=self.device)
            )

            loss_G = (
                loss_G_adv
                + float(self.cfg["recon_weight"]) * loss_recon
                + beta_kl * loss_kl
                + beta_div * loss_div
            )

        self.scaler_G.scale(loss_G).backward()
        self.scaler_G.step(self.opt_G)
        self.scaler_G.update()

        return (
            float(loss_G.item()),
            float(loss_G_adv.item()),
            float(loss_recon.item()),
            float(loss_kl.item()),
            float(loss_div.item()),
            float(beta_kl),
        )

    # ----------------------------------------------------- validation hook --
    @torch.no_grad()
    def _validate(self, step: int) -> dict[str, Any]:
        if self.val_loader is None:
            return {}

        self._eval_modes()
        all_imgs, all_conds, all_bins = [], [], []
        for batch in self.val_loader:
            imgs, conds = batch
            all_imgs.append(imgs)
            all_conds.append(conds)
        real_imgs = torch.cat(all_imgs, dim=0).to(self.device)
        conds = torch.cat(all_conds, dim=0).to(self.device)
        bins = self.val_bin_ids

        result = self.val_mmd.compute(
            self.encoder, self.decoder,
            real_imgs, conds,
            bins,
            int(self.cfg["latent_dim"]),
            step,
            self.device,
        )

        self.writer.add_scalar("Val/Image_MMD2_recon", result["image_mmd2_recon"], step)
        self.writer.add_scalar("Val/Image_MMD2_sampled", result["image_mmd2_sampled"], step)
        for b, v in (result["per_bin_image_mmd2"] or {}).items():
            self.writer.add_scalar(f"Val_perbin/MMD2_bin_{int(b)}", float(v), step)

        self.history.val_mmd_steps.append(step)
        self.history.val_mmd_recon.append(float(result["image_mmd2_recon"]))
        self.history.val_mmd_sampled.append(float(result["image_mmd2_sampled"]))

        # Mode-collapse on a deterministic slice of conds.
        sub_conds = conds[: min(32, conds.size(0))]
        alert_mc, ratio = self.mode_monitor.check(
            self.decoder, sub_conds,
            latent_dim=int(self.cfg["latent_dim"]),
            step=step,
        )
        self.writer.add_scalar("Monitors/ModeCollapseRatio", ratio, step)
        if alert_mc:
            self.history.mode_collapse_alerts.append(step)
            self.writer.add_scalar("Monitors/ModeCollapseAlert", 1.0, step)

        # Save a small image panel: real / recon / sampled
        n_show = min(4, real_imgs.size(0))
        if n_show:
            mu, _logvar = self.encoder(real_imgs[:n_show])
            recon = self.decoder(mu, conds[:n_show])
            z = torch.randn(n_show, int(self.cfg["latent_dim"]),
                            device=self.device, dtype=real_imgs.dtype)
            sampled_matched = self.decoder(z, conds[:n_show])
            random_conds = torch.randn_like(conds[:n_show])
            sampled_random = self.decoder(z, random_conds)
            self.writer.add_images("1_Real", real_imgs[:n_show], step)
            self.writer.add_images("2_Recon", recon, step)
            self.writer.add_images("3_Sampled_matched", sampled_matched, step)
            self.writer.add_images("4_Sampled_random_cond", sampled_random, step)

        # Best ckpt tracking (lower MMD is better)
        cur = float(result["image_mmd2_sampled"])
        if cur < self.best_val_mmd:
            self.best_val_mmd = cur
            self.best_step = step
            self._save_checkpoint("best")

        self._train_modes()
        return result

    # ----------------------------------------------------------- checkpoints --
    def _save_checkpoint(self, tag: str) -> str:
        path = os.path.join(self.log_dir, f"{tag}.pth")
        torch.save({
            "encoder": self.encoder.state_dict(),
            "decoder": self.decoder.state_dict(),
            "critic": self.critic.state_dict(),
            "opt_G": self.opt_G.state_dict(),
            "opt_C": self.opt_C.state_dict(),
            "scaler_G": self.scaler_G.state_dict() if self.amp else None,
            "scaler_C": self.scaler_C.state_dict() if self.amp else None,
            "best_val_mmd": self.best_val_mmd,
            "best_step": self.best_step,
            "config": self.cfg,
        }, path)
        return path

    # ----------------------------------------------------------- main loop --
    def train(self) -> dict[str, Any]:
        self._train_modes()
        self._initialize_mode_reference()

        data_iter = iter(self.dl)
        pbar = tqdm(range(1, int(self.cfg["total_iters"]) + 1), dynamic_ncols=True)

        for step in pbar:
            try:
                real_imgs, conds = next(data_iter)
            except StopIteration:
                data_iter = iter(self.dl)
                real_imgs, conds = next(data_iter)

            real_imgs = real_imgs.to(self.device, non_blocking=True)
            conds = conds.to(self.device, non_blocking=True)

            loss_C = self._critic_step(real_imgs, conds)
            loss_G, loss_G_adv, loss_recon, loss_kl, loss_div, beta_kl = (
                self._generator_step(real_imgs, conds, step)
            )

            # KL collapse monitor (scalar update)
            if self.kl_monitor.update(loss_kl):
                self.history.kl_collapse_alerts.append(step)
                self.writer.add_scalar("Monitors/KLCollapseAlert", 1.0, step)

            if step % int(self.cfg["log_every"]) == 0:
                pbar.set_description(
                    f"step {step:>6} | "
                    f"C {loss_C:+.3f} | G {loss_G:+.3f} | "
                    f"L1 {loss_recon:.3f} | KL {loss_kl:.3f} | beta_kl {beta_kl:.3f}"
                )
                self._log_history(step, loss_C, loss_G_adv, loss_recon, loss_kl,
                                  loss_div, beta_kl)

            if step % int(self.cfg["sample_every"]) == 0:
                self._log_image_grid(step, real_imgs, conds)

            if (step % int(self.cfg["val_every"]) == 0) and self.val_loader is not None:
                self._validate(step)

            if step % int(self.cfg["ckpt_every"]) == 0:
                self._save_checkpoint(f"ckpt_{step}")

        # Final checkpoint + history dump
        last_path = self._save_checkpoint(f"ckpt_{int(self.cfg['total_iters'])}")
        with open(os.path.join(self.log_dir, "history.json"), "w") as f:
            json.dump(self.history.to_dict(), f, indent=2)
        self.writer.flush()
        self.writer.close()

        return {
            "last_ckpt": last_path,
            "best_step": self.best_step,
            "best_val_mmd": self.best_val_mmd,
            "n_mode_alerts": len(self.history.mode_collapse_alerts),
            "n_kl_alerts": len(self.history.kl_collapse_alerts),
            "history": self.history.to_dict(),
        }

    # ------------------------------------------------------ logging helpers --
    def _log_history(
        self, step: int,
        loss_C: float, loss_G_adv: float, loss_recon: float,
        loss_kl: float, loss_div: float, beta_kl: float,
    ) -> None:
        self.history.steps.append(step)
        self.history.loss_C.append(loss_C)
        self.history.loss_G_adv.append(loss_G_adv)
        self.history.loss_recon.append(loss_recon)
        self.history.loss_kl.append(loss_kl)
        self.history.loss_div.append(loss_div)
        self.history.beta_kl.append(beta_kl)
        self.writer.add_scalar("Loss/Critic", loss_C, step)
        self.writer.add_scalar("Loss/Generator_adv", loss_G_adv, step)
        self.writer.add_scalar("Metrics/Recon_L1", loss_recon, step)
        self.writer.add_scalar("Metrics/KL", loss_kl, step)
        self.writer.add_scalar("Metrics/Diversity", loss_div, step)
        self.writer.add_scalar("Schedule/beta_kl", beta_kl, step)

    @torch.no_grad()
    def _log_image_grid(
        self,
        step: int,
        real_imgs: torch.Tensor,
        conds: torch.Tensor,
    ) -> None:
        self._eval_modes()
        n_show = min(4, real_imgs.size(0))
        mu, _logvar = self.encoder(real_imgs[:n_show])
        recon = self.decoder(mu, conds[:n_show])
        z = torch.randn(n_show, int(self.cfg["latent_dim"]),
                        device=self.device, dtype=real_imgs.dtype)
        sampled = self.decoder(z, conds[:n_show])
        random_conds = torch.randn_like(conds[:n_show])
        sampled_random = self.decoder(z, random_conds)
        self.writer.add_images("1_Real", real_imgs[:n_show], step)
        self.writer.add_images("2_Recon", recon, step)
        self.writer.add_images("3_Sampled_matched", sampled, step)
        self.writer.add_images("4_Sampled_random_cond", sampled_random, step)
        self._train_modes()


class _NullCtx:
    """Trivial pass-through context manager (CPU smoke runs ignore AMP)."""

    def __enter__(self) -> "_NullCtx":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False
