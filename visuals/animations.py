"""Animation helpers for latent/conditioning interpolations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from brob.data.normalizer import CondNormalizer
from brob.models.decoder import Decoder
from brob.models.encoder import Encoder

from .data import load_manifest, load_range_image, sample_rows
from .paths import figures_dir, repo_root
from .style import range_colormap


@dataclass(frozen=True)
class AnimationConfig:
    manifest_path: Path
    normalizer_path: Path
    gan_checkpoint: Path
    theme: str = "dark"
    n_frames: int = 120
    fps: int = 30


def _load_gan(ckpt_path: Path, device: str) -> tuple[Encoder, Decoder, dict]:
    blob = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = blob.get("config", {})
    latent = int(cfg.get("latent_dim", 128))
    cond_dim = int(cfg.get("cond_dim", 2))
    encoder = Encoder(latent=latent).to(device)
    decoder = Decoder(latent=latent, cond_dim=cond_dim).to(device)
    encoder.load_state_dict(blob["encoder"])
    decoder.load_state_dict(blob["decoder"])
    encoder.eval()
    decoder.eval()
    return encoder, decoder, cfg


def _render_frame(img: np.ndarray) -> np.ndarray:
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg", force=True)

    fig = plt.figure(figsize=(6.4, 2.0), dpi=160)
    ax = fig.add_subplot(111)
    ax.imshow(img, cmap=range_colormap(), vmin=0.0, vmax=1.0)
    ax.set_axis_off()
    fig.tight_layout(pad=0)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    frame = buf[..., :3].copy()
    plt.close(fig)
    return frame


def latent_interpolation(cfg: AnimationConfig) -> str:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, decoder, _ = _load_gan(cfg.gan_checkpoint, device)
    normalizer = CondNormalizer.load(str(cfg.normalizer_path))

    df = sample_rows(load_manifest(cfg.manifest_path), 1, seed=0)
    row = df.iloc[0]
    img = load_range_image(row["range_path"], normalize=True)
    img_t = torch.tensor(img, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        mu, _ = encoder(img_t)
        z0 = mu
        z1 = torch.randn_like(mu)
        cond = torch.tensor(normalizer.transform(row["vx"], row["omega"]), device=device)
        cond = cond.float().unsqueeze(0)

        frames = []
        for t in np.linspace(0, 1, cfg.n_frames):
            z = (1 - t) * z0 + t * z1
            out = decoder(z, cond).squeeze(0).squeeze(0).cpu().numpy()
            frames.append(_render_frame(out))

    out_path = figures_dir() / "animations" / "latent_interp.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(out_path, frames, fps=cfg.fps, codec="libx264", quality=8)
    return str(out_path)


def cond_interpolation(cfg: AnimationConfig) -> str:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, decoder, gan_cfg = _load_gan(cfg.gan_checkpoint, device)
    normalizer = CondNormalizer.load(str(cfg.normalizer_path))

    df = sample_rows(load_manifest(cfg.manifest_path), 2, seed=1)
    row_a, row_b = df.iloc[0], df.iloc[1]
    latent_dim = int(gan_cfg.get("latent_dim", 128))
    z = torch.randn(1, latent_dim, device=device)

    cond_a = torch.tensor(normalizer.transform(row_a["vx"], row_a["omega"]), device=device)
    cond_b = torch.tensor(normalizer.transform(row_b["vx"], row_b["omega"]), device=device)

    frames = []
    with torch.no_grad():
        for t in np.linspace(0, 1, cfg.n_frames):
            cond = (1 - t) * cond_a + t * cond_b
            out = decoder(z, cond.unsqueeze(0)).squeeze(0).squeeze(0).cpu().numpy()
            frames.append(_render_frame(out))

    out_path = figures_dir() / "animations" / "cond_interp.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(out_path, frames, fps=cfg.fps, codec="libx264", quality=8)
    return str(out_path)


def main() -> None:
    cfg = AnimationConfig(
        manifest_path=repo_root() / "data" / "processed" / "manifest.csv",
        normalizer_path=repo_root() / "data" / "processed" / "normalizer.json",
        gan_checkpoint=repo_root() / "runs" / "gan_seed0" / "best.pth",
    )
    print("latent:", latent_interpolation(cfg))
    print("cond:", cond_interpolation(cfg))


if __name__ == "__main__":
    main()

