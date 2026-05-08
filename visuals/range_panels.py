"""Range image comparison panels (real / recon / synth matched / synth random)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec
from tqdm import tqdm

from brob.data.dataset import RangeImageDataset
from brob.data.normalizer import CondNormalizer
from brob.models.decoder import Decoder
from brob.models.encoder import Encoder

from .data import default_manifests
from .paths import figures_dir, repo_root
from .style import figure_size, mpl_style, range_colormap, save_figure


@dataclass(frozen=True)
class PanelConfig:
    manifest_path: Path
    synth_manifest_path: Path
    normalizer_path: Path
    gan_checkpoint: Path
    theme: str = "light"
    n_panels: int = 6
    seed: int = 0
    zoom: bool = False


def _load_gan(ckpt_path: Path, device: str) -> tuple[Encoder, Decoder]:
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
    return encoder, decoder


def _denorm_cond(cond: np.ndarray, normalizer: CondNormalizer) -> tuple[float, float]:
    vx, om = normalizer.inverse(float(cond[0]), float(cond[1]))
    return float(vx), float(om)


def _format_cond(vx: float, omega: float) -> str:
    return f"vx={vx:+.2f} m/s, ω={omega:+.2f} rad/s"


def _render_panel(ax, img: np.ndarray, title: str, cmap) -> None:
    ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_title(title, pad=4)
    ax.set_xticks([])
    ax.set_yticks([])


def _crop_center(img: np.ndarray, frac: float = 0.45) -> np.ndarray:
    h, w = img.shape
    ch = int(h * frac)
    cw = int(w * frac)
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    return img[y0 : y0 + ch, x0 : x0 + cw]


def generate(cfg: PanelConfig) -> list[str]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, decoder = _load_gan(cfg.gan_checkpoint, device)
    normalizer = CondNormalizer.load(str(cfg.normalizer_path))

    ds = RangeImageDataset(
        str(cfg.manifest_path),
        split="gan_train",
        normalizer=str(cfg.normalizer_path),
        normalize_image=True,
    )

    synth_df = None
    if cfg.synth_manifest_path.exists():
        import pandas as pd

        synth_df = pd.read_csv(cfg.synth_manifest_path)

    rng = np.random.default_rng(cfg.seed)
    idx = rng.choice(len(ds), size=min(cfg.n_panels, len(ds)), replace=False)

    outputs: list[str] = []
    cmap = range_colormap()

    for k, i in enumerate(tqdm(idx, desc="range panels")):
        real_img, cond = ds[int(i)]
        cond = cond.to(device).unsqueeze(0)
        real_img = real_img.to(device).unsqueeze(0)

        if synth_df is not None and len(synth_df):
            row = synth_df.sample(n=1, random_state=int(cfg.seed) + k).iloc[0]
            synth_cond = torch.tensor(
                normalizer.transform(float(row["vx"]), float(row["omega"])),
                device=device,
            ).float().unsqueeze(0)
        else:
            synth_cond = torch.randn_like(cond)

        with torch.no_grad():
            mu, _ = encoder(real_img)
            recon = decoder(mu, cond)
            z = torch.randn_like(mu)
            sampled_matched = decoder(z, cond)
            sampled_random = decoder(z, synth_cond)

        real_np = real_img.squeeze(0).squeeze(0).cpu().numpy()
        recon_np = recon.squeeze(0).squeeze(0).cpu().numpy()
        matched_np = sampled_matched.squeeze(0).squeeze(0).cpu().numpy()
        random_np = sampled_random.squeeze(0).squeeze(0).cpu().numpy()

        if cfg.zoom:
            real_np = _crop_center(real_np)
            recon_np = _crop_center(recon_np)
            matched_np = _crop_center(matched_np)
            random_np = _crop_center(random_np)

        vx_raw, om_raw = _denorm_cond(cond.squeeze(0).cpu().numpy(), normalizer)
        cond_label = _format_cond(vx_raw, om_raw)

        with mpl_style(theme=cfg.theme):
            fig = plt.figure(figsize=figure_size("double", height_ratio=0.75))
            gs = GridSpec(2, 2, figure=fig, wspace=0.04, hspace=0.12)

            ax0 = fig.add_subplot(gs[0, 0])
            ax1 = fig.add_subplot(gs[0, 1])
            ax2 = fig.add_subplot(gs[1, 0])
            ax3 = fig.add_subplot(gs[1, 1])

            _render_panel(ax0, real_np, "Real", cmap)
            _render_panel(ax1, recon_np, "Reconstruction", cmap)
            _render_panel(ax2, matched_np, "Synth (matched cond)", cmap)
            _render_panel(ax3, random_np, "Synth (random cond)", cmap)

            fig.suptitle(cond_label, y=0.98)

            out_base = figures_dir() / "range_panels" / f"panel_{k:02d}"
            outputs.extend(save_figure(fig, str(out_base), formats=("png",)))
            plt.close(fig)

    return outputs


def main() -> None:
    manifests = default_manifests()
    cfg = PanelConfig(
        manifest_path=manifests.real,
        synth_manifest_path=manifests.synth,
        normalizer_path=repo_root() / "data" / "processed" / "normalizer.json",
        gan_checkpoint=repo_root() / "runs" / "gan_seed0" / "best.pth",
        n_panels=6,
    )
    outputs = generate(cfg)
    print("wrote:", ", ".join(outputs))


if __name__ == "__main__":
    main()

