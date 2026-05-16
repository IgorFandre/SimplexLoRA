#!/usr/bin/env bash
# Reproduces every row of paper Table 1 (out-of-the-box DeBERTaV3-base on GLUE).
# Methods implemented in this repo: Full FT, LoRA, LoHA, Krona (=LoKR), VERA,
# rsLoRA, DoRA, AdaLoRA, SimplexLoRA. NormAL LoRA, ElaLoRA, FlexLoRA are not
# implemented here -- numbers reported in the paper are taken from the original works.
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
HERE="$(dirname "$0")"

run_method () {
    FT_STRATEGY="$1" LORA_R="$2" LEARNING_RATE="$3" \
        bash "$HERE/_run_table1_method.sh"
}

run_method Full     8    8e-5
run_method LoRA     8    8e-4
run_method LoHA     8    8e-4
run_method LoKR     32   8e-4
run_method VERA     1024 8e-3
run_method rsLoRA   8    8e-4
run_method DoRA     8    8e-4
run_method AdaLoRA  8    8e-4
bash "$HERE/run_simplex_lora_table1.sh"
