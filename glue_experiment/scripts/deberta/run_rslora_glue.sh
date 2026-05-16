#!/usr/bin/env bash
# Table 1 reproduction: rsLoRA on DeBERTaV3-base, r=8, 7 GLUE tasks (out-of-the-box).
FT_STRATEGY=rsLoRA LORA_R=8 LEARNING_RATE=8e-4 \
    bash "$(dirname "$0")/_run_table1_method.sh"
