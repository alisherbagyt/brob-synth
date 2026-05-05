"""Top-level smoke tests. These must pass before any commit.

Phase-1 will replace `test_projection_smoke` with a real round-trip retention
test. For now we only assert the package wiring is correct.
"""

import importlib


def test_brob_package_importable():
    import brob  # noqa: F401


def test_data_modules_importable():
    importlib.import_module("brob.data.projection")
    importlib.import_module("brob.data.ingest")
    importlib.import_module("brob.data.conditioning")
    importlib.import_module("brob.data.dataset")


def test_models_importable():
    importlib.import_module("brob.models.encoder")
    importlib.import_module("brob.models.decoder")
    importlib.import_module("brob.models.critic")


def test_losses_importable():
    importlib.import_module("brob.losses.kl")
    importlib.import_module("brob.losses.recon")
    importlib.import_module("brob.losses.wgan_gp")


def test_projection_smoke():
    """Round-trip a synthetic dense cloud and confirm the function runs."""
    import numpy as np

    from brob.data.projection import back_project, project_to_range_image

    rng = np.random.default_rng(0)
    pts = rng.normal(size=(2000, 3)).astype(np.float32) * 5.0
    img = project_to_range_image(pts)
    # Phase-1 locks the default grid at 64 x 1024 (MASTER_PLAN section 4.2).
    assert img.shape == (64, 1024), f"expected Phase-1 default shape, got {img.shape}"
    back = back_project(img)
    assert back.ndim == 2 and back.shape[1] == 3
