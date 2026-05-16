#!/usr/bin/env bash
# Table 1 reproduction: Full fine-tuning on DeBERTaV3-base, 7 GLUE tasks (out-of-the-box).
# --ft_strategy Full bypasses PEFT entirely.
FT_STRATEGY=Full LORA_R=8 LEARNING_RATE=8e-5 \
    bash "$(dirname "$0")/_run_table1_method.sh"
