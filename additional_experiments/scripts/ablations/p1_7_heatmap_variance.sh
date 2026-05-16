#!/usr/bin/env bash
# P1.7 -- variance bars on the K x T heatmap (Fig fig:ablation).
# Re-runs the existing heatmap script across 3 seeds so each cell has a std.
# Aggregate in additional_experiments/visualization.ipynb (group by (K, T)).
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
export WANDB_PROJECT="${WANDB_PROJECT:-SimplexLoRA-ablations}"
export WANDB_TAGS="ablation_kt_variance"

HERE="$(dirname "$0")/.."
for seed in 18 52 1917; do
    SEED=$seed bash "$HERE/run_ablation_kt_heatmap.sh"
done
