#!/usr/bin/env bash
# Table 1 reproduction: VERA on DeBERTaV3-base, r=1024, 7 GLUE tasks (out-of-the-box).
FT_STRATEGY=VERA LORA_R=1024 LEARNING_RATE=8e-3 \
    bash "$(dirname "$0")/_run_table1_method.sh"
