import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os
from tqdm import tqdm

from brob.models.encoder import Encoder
from brob.models.decoder import Decoder
from brob.models.critic import Critic
from brob.losses.wgan_gp import gradient_penalty
from brob.losses.kl import kl_divergence
from brob.losses.recon import reconstruction_loss


class GANTrainer:
    def __init__(self, dataloader, config):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dl = dataloader
        self.cfg = config

        # Init Models
        self.encoder = Encoder(latent=self.cfg['latent_dim']).to(self.device)
        self.decoder = Decoder(latent=self.cfg['latent_dim'], cond_dim=self.cfg['cond_dim']).to(self.device)
        self.critic = Critic(cond_dim=self.cfg['cond_dim']).to(self.device)

        # Optimizers
        self.opt_G = optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=self.cfg['lr_G'], betas=(0.5, 0.9)
        )
        self.opt_C = optim.Adam(
            self.critic.parameters(),
            lr=self.cfg['lr_C'], betas=(0.5, 0.9)
        )

        # AMP Scalers
        self.scaler_G = torch.cuda.amp.GradScaler()
        self.scaler_C = torch.cuda.amp.GradScaler()

        # Logging
        os.makedirs(self.cfg['log_dir'], exist_ok=True)
        self.writer = SummaryWriter(self.cfg['log_dir'])

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def train(self):
        self.encoder.train()
        self.decoder.train()
        self.critic.train()

        data_iter = iter(self.dl)

        pbar = tqdm(range(1, self.cfg['total_iters'] + 1))
        for step in pbar:
            try:
                real_imgs, conds = next(data_iter)
            except StopIteration:
                data_iter = iter(self.dl)
                real_imgs, conds = next(data_iter)

            real_imgs = real_imgs.to(self.device)
            conds = conds.to(self.device)
            B = real_imgs.size(0)

            # ==========================================
            # 1. Train Critic
            # ==========================================
            for _ in range(self.cfg['n_critic']):
                self.opt_C.zero_grad()

                with torch.cuda.amp.autocast():
                    with torch.no_grad():
                        mu, logvar = self.encoder(real_imgs)
                        z = self.reparameterize(mu, logvar)
                        fake_imgs = self.decoder(z, conds)

                    real_score = self.critic(real_imgs, conds)
                    fake_score = self.critic(fake_imgs, conds)

                    # Wasserstein loss
                    loss_C_wasserstein = fake_score.mean() - real_score.mean()

                # GP must be outside autocast in fp32
                with torch.cuda.amp.autocast(enabled=False):
                    gp = gradient_penalty(
                        self.critic,
                        real_imgs.float(),
                        fake_imgs.float(),
                        conds.float(),
                        self.device
                    )

                loss_C = loss_C_wasserstein + self.cfg['gp_weight'] * gp

                self.scaler_C.scale(loss_C).backward()
                self.scaler_C.step(self.opt_C)
                self.scaler_C.update()

            # ==========================================
            # 2. Train Generator (Encoder + Decoder)
            # ==========================================
            self.opt_G.zero_grad()

            with torch.cuda.amp.autocast():
                mu, logvar = self.encoder(real_imgs)
                z = self.reparameterize(mu, logvar)
                recon_imgs = self.decoder(z, conds)

                fake_score = self.critic(recon_imgs, conds)

                loss_G_adv = -fake_score.mean()
                loss_recon = reconstruction_loss(real_imgs, recon_imgs)
                loss_kl = kl_divergence(mu, logvar)

                loss_G = loss_G_adv + (self.cfg['recon_weight'] * loss_recon) + (self.cfg['kl_weight'] * loss_kl)

            self.scaler_G.scale(loss_G).backward()
            self.scaler_G.step(self.opt_G)
            self.scaler_G.update()

            # ==========================================
            # 3. Logging & Checkpoints
            # ==========================================
            if step % 50 == 0:
                pbar.set_description(f"C: {loss_C.item():.3f} | G: {loss_G.item():.3f} | L1: {loss_recon.item():.3f}")
                self.writer.add_scalar("Loss/Critic", loss_C.item(), step)
                self.writer.add_scalar("Loss/Generator", loss_G.item(), step)
                self.writer.add_scalar("Metrics/Recon_L1", loss_recon.item(), step)
                self.writer.add_scalar("Metrics/KL", loss_kl.item(), step)

            if step % self.cfg['sample_every'] == 0:
                self.encoder.eval()
                self.decoder.eval()
                with torch.no_grad():
                    # Random sampling
                    z_rand = torch.randn(B, self.cfg['latent_dim']).to(self.device)
                    sampled_imgs = self.decoder(z_rand, conds)

                    self.writer.add_images("1_Real", real_imgs[:4], step)
                    self.writer.add_images("2_Recon", recon_imgs[:4], step)
                    self.writer.add_images("3_Sampled", sampled_imgs[:4], step)
                self.encoder.train()
                self.decoder.train()

            if step % self.cfg['ckpt_every'] == 0:
                ckpt_path = os.path.join(self.cfg['log_dir'], f"ckpt_{step}.pth")
                torch.save({
                    'encoder': self.encoder.state_dict(),
                    'decoder': self.decoder.state_dict(),
                    'critic': self.critic.state_dict()
                }, ckpt_path)