#!/usr/bin/env bash
# Helper sourced by per-method Table 1 scripts.
# Sets the hyperparameters fixed by paper Appendix Table tab:hp_out_of_box
# (out-of-the-box DeBERTaV3-base on 7 GLUE tasks).
#
# Required env vars: FT_STRATEGY, LORA_R, LEARNING_RATE.
# Optional: EXTRA_ARGS (additional flags appended to the python command).
set -euo pipefail

: "${FT_STRATEGY:?FT_STRATEGY must be set}"
: "${LORA_R:?LORA_R must be set}"
: "${LEARNING_RATE:=8e-4}"
: "${SEED:=18}"
: "${EXTRA_ARGS:=}"
: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

for task_name in mnli sst2 cola qqp qnli rte mrpc; do
    python ./glue_experiment/run_glue.py \
        --dataset_name glue \
        --task_name "$task_name" \
        --model_name_or_path microsoft/deberta-v3-base \
        --per_device_train_batch_size 32 \
        --per_device_eval_batch_size 32 \
        --gradient_accumulation_steps 6 \
        --learning_rate "$LEARNING_RATE" \
        --lr_scheduler_type linear \
        --warmup_steps 30 \
        --max_steps 512 \
        --eval_steps 64 \
        --save_strategy no \
        --target_modules "query_proj,key_proj,value_proj" \
        --ft_strategy "$FT_STRATEGY" \
        --lora_r "$LORA_R" \
        --lora_alpha 32 \
        --lora_dropout 0.05 \
        --seed "$SEED" \
        --do_eval true \
        --do_predict false \
        --report_to wandb \
        $EXTRA_ARGS
done
