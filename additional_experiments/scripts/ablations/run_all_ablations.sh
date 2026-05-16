#!/usr/bin/env bash
# Orchestrator: launches every ablation sequentially.
# Scripts that need code patches (P1.4 omega_init, P1.5 projection, P1.6 reinit)
# are listed but commented out -- enable after the corresponding flags are
# implemented in src/config.py + peft fork.
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
HERE="$(dirname "$0")"

bash "$HERE/p0_1_r0_sweep.sh"
bash "$HERE/p0_1b_r0_K_grid.sh"
bash "$HERE/p0_2_lambda_sweep.sh"
bash "$HERE/p0_3a_K_llama_mnli.sh"
bash "$HERE/p0_3b_K_qwen_gsm8k.sh"
# bash "$HERE/p1_4_omega_init.sh"      # needs --simplex_init flag
# bash "$HERE/p1_5_projection.sh"      # needs --simplex_projection flag
# bash "$HERE/p1_6_reinit.sh"          # needs --reinit_strategy flag
bash "$HERE/p1_7_heatmap_variance.sh"
bash "$HERE/p2_8_cost_accounting.sh"
bash "$HERE/p2_9_layer_type.sh"
bash "$HERE/p2_10_T_finer_grid.sh"
bash "$HERE/p2_11_seed_robustness.sh"
bash "$HERE/p2_12_param_parity.sh"
