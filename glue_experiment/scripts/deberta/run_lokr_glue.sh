#!/usr/bin/env bash
# Table 1 reproduction: Krona (Kronecker-factored LoRA == LoKR) on DeBERTaV3-base,
# r=32, 7 GLUE tasks (out-of-the-box). Paper notation: "Krona".
FT_STRATEGY=LoKR LORA_R=32 LEARNING_RATE=8e-4 \
    bash "$(dirname "$0")/_run_table1_method.sh"
