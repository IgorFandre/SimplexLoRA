#!/usr/bin/env bash
# Table 1 reproduction: LoHA on DeBERTaV3-base, r=8, 7 GLUE tasks (out-of-the-box).
FT_STRATEGY=LoHA LORA_R=8 LEARNING_RATE=8e-4 \
    bash "$(dirname "$0")/_run_table1_method.sh"
