#!/usr/bin/env bash
# P0.2 -- lambda (L2 reg on omega) sweep on MNLI/DeBERTa.
# Backs §2.1 claim that lambda=0 -> one-hot drift.
# Requires omega_entropy / omega_max metrics logged in run_glue.py (already added).
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
export WANDB_PROJECT="${WANDB_PROJECT:-SimplexLoRA-ablations}"
export WANDB_TAGS="ablation_lambda"

for wd in 0 0.01 0.1 1.0 10.0; do
    for seed in 18 52 1917; do
        python ./glue_experiment/run_glue.py \
            --dataset_name glue --task_name mnli \
            --model_name_or_path microsoft/deberta-v3-base \
            --per_device_train_batch_size 32 --per_device_eval_batch_size 32 \
            --gradient_accumulation_steps 6 \
            --learning_rate tuned --lr_scheduler_type linear --warmup_steps 30 \
            --num_train_epochs 7 --eval_strategy epoch --save_strategy no \
            --ft_strategy SimplexLoRA \
            --lora_r 8 --lora_alpha 32 --lora_dropout 0.05 \
            --simplex_t 10 --simplex_k 5 --lora_extension smart \
            --learning_rate_w 5e0 --weight_decay_w "$wd" \
            --seed "$seed" --do_eval --do_predict false \
            --report_to wandb
    done
done
