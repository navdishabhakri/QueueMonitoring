#!/usr/bin/env bash
# Reproduce every Phase 8 validation result and figure.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
for exp in sim_baseline sim_dropout sim_long_dropout sim_busy_noisy sim_strict_waiting; do
  python -m queue_analytics experiment --config "configs/experiments/${exp}.yaml" \
         --out outputs/queue_analytics --figures
done
