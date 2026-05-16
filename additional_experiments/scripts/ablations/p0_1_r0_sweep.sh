#!/usr/bin/env bash
# P0.1 -- r_0 sweep on MNLI/DeBERTa.
# Validates "budget-preserving" claim + granularity tradeoff.
# Logs final ranks, val acc, trainable params. ~5 ranks x 3 seeds = 15 runs.
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
export WANDB_PROJECT="${WANDB_PROJECT:-SimplexLoRA-ablations}"
export WANDB_TAGS="ablation_r0_sweep"

for r in 2 4 8 16 32; do
    for seed in 18 52 1917; do
        python ./glue_experiment/run_glue.py \
            --dataset_name glue --task_name mnli \
            --model_name_or_path microsoft/deberta-v3-base \
            --per_device_train_batch_size 32 --per_device_eval_batch_size 32 \
            --gradient_accumulation_steps 6 \
            --learning_rate tuned --lr_scheduler_type linear --warmup_steps 30 \
            --num_train_epochs 7 --eval_strategy epoch --save_strategy no \
            --ft_strategy SimplexLoRA \
            --lora_r "$r" --lora_alpha 32 --lora_dropout 0.05 \
            --simplex_t 10 --simplex_k 5 --lora_extension smart \
            --learning_rate_w 5e0 --weight_decay_w 1e-4 \
            --seed "$seed" --do_eval --do_predict false \
            --report_to wandb

        # LoRA reference at same r (param-count parity, P2.12).
        python ./glue_experiment/run_glue.py \
            --dataset_name glue --task_name mnli \
            --model_name_or_path microsoft/deberta-v3-base \
            --per_device_train_batch_size 32 --per_device_eval_batch_size 32 \
            --gradient_accumulation_steps 6 \
            --learning_rate tuned --lr_scheduler_type linear --warmup_steps 30 \
            --num_train_epochs 7 --eval_strategy epoch --save_strategy no \
            --ft_strategy LoRA \
            --lora_r "$r" --lora_alpha 32 --lora_dropout 0.05 \
            --seed "$seed" --do_eval --do_predict false \
            --report_to wandb
    done
done
