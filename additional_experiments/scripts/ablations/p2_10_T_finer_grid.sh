#!/usr/bin/env bash
# P2.10 -- finer T grid at fixed K=5 on MNLI/DeBERTa.
# Isolates T effect from K*T product.
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
export WANDB_PROJECT="${WANDB_PROJECT:-SimplexLoRA-ablations}"
export WANDB_TAGS="ablation_T_finer"

for T in 5 8 10 12 15 20; do
    for seed in 18 52 1917; do
        python ./glue_experiment/run_glue.py \
            --dataset_name glue --task_name mnli \
            --model_name_or_path microsoft/deberta-v3-base \
            --per_device_train_batch_size 32 --per_device_eval_batch_size 32 \
            --gradient_accumulation_steps 6 \
            --learning_rate tuned --lr_scheduler_type linear --warmup_steps 30 \
            --max_steps 2048 --eval_strategy steps --eval_steps 256 --save_strategy no \
            --ft_strategy SimplexLoRA \
            --lora_r 8 --lora_alpha 32 --lora_dropout 0.05 \
            --simplex_t "$T" --simplex_k 5 --lora_extension smart \
            --learning_rate_w 5e0 --weight_decay_w 1e-4 \
            --seed "$seed" --do_eval --do_predict false \
            --report_to wandb
    done
done
