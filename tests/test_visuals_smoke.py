from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from visuals.style import mpl_style, save_figure


def test_save_figure_smoke(tmp_path: Path) -> None:
    with mpl_style():
        fig, ax = plt.subplots(figsize=(2, 1))
        ax.plot([0, 1], [0, 1])
        out = tmp_path / "smoke"
        paths = save_figure(fig, str(out), formats=("png",))
        assert paths, "save_figure should return at least one output path"
        assert Path(paths[0]).exists()
        plt.close(fig)

