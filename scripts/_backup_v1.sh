#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for s in 0 1 2; do
  if [ -d "runs/policy_real_plus_synth_seed${s}" ] && [ ! -d "runs/policy_real_plus_synth_v1_seed${s}" ]; then
    mv "runs/policy_real_plus_synth_seed${s}" "runs/policy_real_plus_synth_v1_seed${s}"
    echo "moved policy_real_plus_synth_seed${s} -> policy_real_plus_synth_v1_seed${s}"
  fi
done
ls runs/ | grep real_plus_synth || true
