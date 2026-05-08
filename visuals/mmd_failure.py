"""MMD failure visualization (geometry preserved, texture smoothed)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .data import load_manifest, load_range_image, sample_rows
from .paths import figures_dir, repo_root
from .style import figure_size, mpl_style, range_colormap, save_figure


@dataclass(frozen=True)
class MMDFailureConfig:
    real_manifest: Path
    synth_manifest: Path
    theme: str = "light"
    n_samples: int = 64
    crop_frac: float = 0.25


def _gradient_mag(img: np.ndarray) -> np.ndarray:
    gx, gy = np.gradient(img)
    return np.sqrt(gx * gx + gy * gy)


def _crop(img: np.ndarray, frac: float) -> np.ndarray:
    h, w = img.shape
    ch = int(h * frac)
    cw = int(w * frac)
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    return img[y0 : y0 + ch, x0 : x0 + cw]


def generate(cfg: MMDFailureConfig) -> list[str]:
    df_real = sample_rows(load_manifest(cfg.real_manifest), cfg.n_samples, seed=1)
    df_synth = sample_rows(load_manifest(cfg.synth_manifest), cfg.n_samples, seed=1)

    real_imgs = np.stack([load_range_image(p, normalize=True) for p in df_real["range_path"]])
    synth_imgs = np.stack([load_range_image(p, normalize=True) for p in df_synth["range_path"]])

    real_vals = real_imgs.reshape(-1)
    synth_vals = synth_imgs.reshape(-1)

    real_zero = (real_vals == 0).mean()
    synth_zero = (synth_vals == 0).mean()

    real_grad = _gradient_mag(real_imgs[0])
    synth_grad = _gradient_mag(synth_imgs[0])

    real_crop = _crop(real_imgs[0], cfg.crop_frac)
    synth_crop = _crop(synth_imgs[0], cfg.crop_frac)

    cmap = range_colormap()

    with mpl_style(theme=cfg.theme):
        fig = plt.figure(figsize=figure_size("double", height_ratio=0.68))
        gs = fig.add_gridspec(2, 3, wspace=0.25, hspace=0.3)

        ax0 = fig.add_subplot(gs[0, 0])
        ax0.hist(real_vals, bins=80, alpha=0.75, label="Real")
        ax0.hist(synth_vals, bins=80, alpha=0.75, label="Synth")
        ax0.set_title("Pixel value distribution")
        ax0.legend()

        ax1 = fig.add_subplot(gs[0, 1])
        ax1.bar([0, 1], [real_zero, synth_zero], color=["#4B5563", "#2563EB"])
        ax1.set_xticks([0, 1], ["Real", "Synth"])
        ax1.set_title("Zero-return ratio")
        ax1.set_ylim(0, max(real_zero, synth_zero) * 1.25)

        ax2 = fig.add_subplot(gs[0, 2])
        ax2.hist(real_grad.reshape(-1), bins=80, alpha=0.75, label="Real")
        ax2.hist(synth_grad.reshape(-1), bins=80, alpha=0.75, label="Synth")
        ax2.set_title("Gradient magnitude (texture)")
        ax2.legend()

        ax3 = fig.add_subplot(gs[1, 0])
        ax3.imshow(real_imgs[0], cmap=cmap, vmin=0.0, vmax=1.0)
        ax3.set_title("Real range image")
        ax3.set_xticks([])
        ax3.set_yticks([])

        ax4 = fig.add_subplot(gs[1, 1])
        ax4.imshow(synth_imgs[0], cmap=cmap, vmin=0.0, vmax=1.0)
        ax4.set_title("Synth range image")
        ax4.set_xticks([])
        ax4.set_yticks([])

        ax5 = fig.add_subplot(gs[1, 2])
        ax5.imshow(real_crop, cmap=cmap, vmin=0.0, vmax=1.0)
        ax5.imshow(synth_crop, cmap=cmap, vmin=0.0, vmax=1.0, alpha=0.55)
        ax5.set_title("Crop overlay (real vs synth)")
        ax5.set_xticks([])
        ax5.set_yticks([])

        fig.suptitle("MMD failure: geometry preserved, texture smoothed", y=0.98)

        out_base = figures_dir() / "mmd_failure"
        return save_figure(fig, str(out_base))


def main() -> None:
    cfg = MMDFailureConfig(
        real_manifest=repo_root() / "data" / "processed" / "manifest.csv",
        synth_manifest=repo_root() / "data" / "synthetic" / "manifest.csv",
    )
    outputs = generate(cfg)
    print("wrote:", ", ".join(outputs))


if __name__ == "__main__":
    main()

