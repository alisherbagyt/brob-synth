"""Deprecated. The Phase-3 trainer driver lives in scripts/04_train_gan.py.

This v1 script trained a GAN on the broken 12%-retention range images and is
kept here only as a compatibility shim so old shell aliases don't fail
silently. It now redirects to the new entry point.

MASTER_PLAN section 9 / decision D7 mandates retraining from scratch on the
Phase-2 corrected data, with a different config schema (cond_dim=2, KL warmup,
diversity loss, validation MMD).  Use scripts/04_train_gan.py instead.
"""

from __future__ import annotations

import os
import sys

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    new_script = os.path.join(here, "04_train_gan.py")
    print("scripts/02_train_gan.py is deprecated.")
    print(f"redirecting to {new_script}")
    print("(MASTER_PLAN section 9 / D7)")
    args = sys.argv[1:]
    os.execv(sys.executable, [sys.executable, new_script, *args])
