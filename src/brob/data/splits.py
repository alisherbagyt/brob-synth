"""Bin assignment + split assignment for the multi-trajectory pipeline.

Phase-2 contract (MASTER_PLAN sections 3.1, 8.3):

A frame's `(env, traj, vx, omega)` deterministically maps to:
- `bin_id`: an integer in `[0, n_bins_vx * n_bins_omega)` from a 12x12 grid
  defined in `configs/eval.yaml`.
- `split`: one of {`gan_train`, `tier1_test`, `tier2_test`}.
  - `tier2_test`: env from any trajectory whose role is `tier2_unseen_env`.
  - `tier1_test`: train-pool env, AND the bin is in `b_rare_bin_ids`.
  - `gan_train`: everything else (i.e. train-pool env, bin not in B_rare).

By construction Tier-1 ∩ GAN-train = empty, Tier-2 ∩ GAN-train = empty (since
the env differs), and Tier-1 ∩ Tier-2 = empty (envs differ). The
`test_dataset_splits.py` test enforces those.

Out-of-grid samples (clipped to the edge bins) are NOT silently dropped: we
clip to the grid since the audit-locked grid covers ~99% of the data; tail
points sit in the corner bins. This matches what the audit does in
`02_audit_data.py`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class BinSpec:
    """A 2-D rectangular bin grid for (vx, omega)."""

    n_bins_vx: int
    n_bins_omega: int
    vx_min: float
    vx_max: float
    omega_min: float
    omega_max: float

    @property
    def n_bins(self) -> int:
        return int(self.n_bins_vx * self.n_bins_omega)

    @property
    def vx_edges(self) -> np.ndarray:
        return np.linspace(self.vx_min, self.vx_max, self.n_bins_vx + 1)

    @property
    def omega_edges(self) -> np.ndarray:
        return np.linspace(self.omega_min, self.omega_max, self.n_bins_omega + 1)

    def assign(self, vx: np.ndarray, omega: np.ndarray) -> np.ndarray:
        """Vectorised bin assignment. Out-of-grid samples are clipped to the
        edge bin (NOT discarded).
        """
        v = np.clip(np.asarray(vx, dtype=np.float64),
                    self.vx_edges[0], self.vx_edges[-1] - 1e-9)
        o = np.clip(np.asarray(omega, dtype=np.float64),
                    self.omega_edges[0], self.omega_edges[-1] - 1e-9)
        iv = np.digitize(v, self.vx_edges) - 1
        io_ = np.digitize(o, self.omega_edges) - 1
        iv = np.clip(iv, 0, self.n_bins_vx - 1)
        io_ = np.clip(io_, 0, self.n_bins_omega - 1)
        return (iv * self.n_bins_omega + io_).astype(np.int64)

    @classmethod
    def from_eval_yaml(cls, eval_cfg: dict[str, Any]) -> "BinSpec":
        return cls(
            n_bins_vx=int(eval_cfg["n_bins_vx"]),
            n_bins_omega=int(eval_cfg["n_bins_omega"]),
            vx_min=float(eval_cfg["vx_min"]),
            vx_max=float(eval_cfg["vx_max"]),
            omega_min=float(eval_cfg["omega_min"]),
            omega_max=float(eval_cfg["omega_max"]),
        )


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_bin_spec(eval_yaml_path: str | None = None) -> BinSpec:
    if eval_yaml_path is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        eval_yaml_path = os.path.join(repo_root, "configs", "eval.yaml")
    return BinSpec.from_eval_yaml(_load_yaml(eval_yaml_path))


def load_b_rare(eval_yaml_path: str | None = None) -> set[int]:
    if eval_yaml_path is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        eval_yaml_path = os.path.join(repo_root, "configs", "eval.yaml")
    cfg = _load_yaml(eval_yaml_path)
    return {int(b) for b in cfg.get("b_rare_bin_ids", [])}


def load_trajectory_roles(data_yaml_path: str | None = None) -> dict[tuple[str, str], str]:
    """Returns {(env, traj): split_role}. Roles are 'train_pool' or 'tier2_unseen_env'."""
    if data_yaml_path is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        data_yaml_path = os.path.join(repo_root, "configs", "data.yaml")
    cfg = _load_yaml(data_yaml_path)
    out: dict[tuple[str, str], str] = {}
    for t in cfg.get("trajectories", []):
        out[(str(t["env"]), str(t["traj"]))] = str(t.get("split_role", ""))
    return out


SPLIT_GAN_TRAIN = "gan_train"
SPLIT_TIER1 = "tier1_test"
SPLIT_TIER2 = "tier2_test"


def assign_split(env: str, traj: str, bin_id: int,
                 roles: dict[tuple[str, str], str],
                 b_rare: set[int]) -> str:
    """Pure function: derive the split for one frame.

    Rules:
        role == 'tier2_unseen_env'              -> tier2_test
        role == 'train_pool' AND bin in B_rare  -> tier1_test
        role == 'train_pool' AND bin not in B_rare -> gan_train
        unknown role                            -> raise ValueError
    """
    role = roles.get((env, traj), "")
    if role == "tier2_unseen_env":
        return SPLIT_TIER2
    if role == "train_pool":
        return SPLIT_TIER1 if int(bin_id) in b_rare else SPLIT_GAN_TRAIN
    raise ValueError(f"unknown split_role for ({env!r}, {traj!r}); add it to configs/data.yaml")


def assign_splits_dataframe(df: pd.DataFrame,
                            roles: dict[tuple[str, str], str] | None = None,
                            b_rare: set[int] | None = None,
                            bin_spec: BinSpec | None = None) -> pd.DataFrame:
    """Add `bin_id` and `split` columns to a manifest dataframe.

    If `bin_spec`, `roles`, `b_rare` are not given they are loaded from
    configs/eval.yaml and configs/data.yaml.
    """
    if bin_spec is None:
        bin_spec = load_bin_spec()
    if roles is None:
        roles = load_trajectory_roles()
    if b_rare is None:
        b_rare = load_b_rare()

    if "vx" not in df.columns or "omega" not in df.columns:
        raise ValueError("manifest needs 'vx' and 'omega' columns")
    if "env" not in df.columns or "traj" not in df.columns:
        raise ValueError("manifest needs 'env' and 'traj' columns")

    out = df.copy()
    out["bin_id"] = bin_spec.assign(out["vx"].to_numpy(), out["omega"].to_numpy())

    splits: list[str] = []
    for env, traj, bid in zip(out["env"].astype(str), out["traj"].astype(str),
                              out["bin_id"].astype(int)):
        splits.append(assign_split(env, traj, bid, roles, b_rare))
    out["split"] = splits
    return out


def split_summary(df_manifest: pd.DataFrame) -> pd.DataFrame:
    """Small dataframe of per-split counts; nice for logging."""
    return (df_manifest.groupby("split", as_index=False)
            .size()
            .rename(columns={"size": "n_frames"})
            .sort_values("split")
            .reset_index(drop=True))
