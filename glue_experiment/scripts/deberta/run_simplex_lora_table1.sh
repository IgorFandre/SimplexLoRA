#!/usr/bin/env bash
# Table 1 reproduction: SimplexLoRA on DeBERTaV3-base, r=8, 7 GLUE tasks (out-of-the-box).
# Canonical K=5, T=10, lr_omega=5.
FT_STRATEGY=SimplexLoRA LORA_R=8 LEARNING_RATE=8e-4 \
EXTRA_ARGS="--learning_rate_w 5e0 --weight_decay_w 0 --simplex_t 10 --simplex_k 5 --lora_extension smart" \
    bash "$(dirname "$0")/_run_table1_method.sh"
