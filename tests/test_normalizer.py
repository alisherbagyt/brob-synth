"""Phase-2 normalizer contract.

MASTER_PLAN section 8.5: `inverse(transform(x)) ≈ x`, plus mean / std are
saved exactly to JSON and can be reloaded.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from brob.data.normalizer import CondNormalizer


def _toy_train_pool(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "vx": rng.normal(loc=1.5, scale=0.8, size=n).astype(np.float32),
        "omega": rng.normal(loc=0.0, scale=0.6, size=n).astype(np.float32),
    })


def test_inverse_round_trip_scalar():
    df = _toy_train_pool()
    norm = CondNormalizer.fit(df)
    z = norm.transform(2.5, 0.4)
    v_back, o_back = norm.inverse(z[..., 0], z[..., 1])
    assert abs(float(v_back) - 2.5) < 1e-4
    assert abs(float(o_back) - 0.4) < 1e-4


def test_inverse_round_trip_vector():
    df = _toy_train_pool()
    norm = CondNormalizer.fit(df)
    vx_in = np.array([1.0, 2.5, -0.3, 0.0])
    om_in = np.array([0.4, -1.0, 0.0, 0.7])
    z = norm.transform(vx_in, om_in)
    v_back, o_back = norm.inverse(z[..., 0], z[..., 1])
    np.testing.assert_allclose(v_back, vx_in, atol=1e-4)
    np.testing.assert_allclose(o_back, om_in, atol=1e-4)


def test_z_score_has_unit_std_on_fit_data():
    df = _toy_train_pool(n=5000, seed=7)
    norm = CondNormalizer.fit(df)
    z = norm.transform(df["vx"].values, df["omega"].values)
    # Std on the FIT pool should be ~1 (population std, not sample, but close).
    assert abs(float(z[..., 0].std()) - 1.0) < 1e-3
    assert abs(float(z[..., 1].std()) - 1.0) < 1e-3
    assert abs(float(z[..., 0].mean())) < 1e-4
    assert abs(float(z[..., 1].mean())) < 1e-4


def test_save_load_round_trip(tmp_path):
    df = _toy_train_pool()
    norm = CondNormalizer.fit(df)
    path = str(tmp_path / "normalizer.json")
    norm.save(path)
    assert os.path.exists(path)
    reloaded = CondNormalizer.load(path)
    np.testing.assert_allclose(reloaded.mean, norm.mean, atol=1e-12)
    np.testing.assert_allclose(reloaded.std, norm.std, atol=1e-12)


def test_zero_std_protection():
    """If the column is constant, the normalizer must NOT divide by zero."""
    df = pd.DataFrame({"vx": np.zeros(20), "omega": np.full(20, 0.3)})
    norm = CondNormalizer.fit(df)
    z = norm.transform(0.0, 0.3)
    assert np.all(np.isfinite(z))


def test_apply_to_dataframe_adds_z_columns():
    df = _toy_train_pool()
    norm = CondNormalizer.fit(df)
    out = norm.apply_to_dataframe(df)
    assert "vx_z" in out.columns and "omega_z" in out.columns
    np.testing.assert_allclose(out["vx_z"].values,
                               (df["vx"].values - norm.mean[0]) / norm.std[0],
                               atol=1e-5)


def test_fit_rejects_nan():
    df = pd.DataFrame({"vx": [1.0, np.nan, 2.0], "omega": [0.0, 0.0, 0.0]})
    with pytest.raises(ValueError):
        CondNormalizer.fit(df)
