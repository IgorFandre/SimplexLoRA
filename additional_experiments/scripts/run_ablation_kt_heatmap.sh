#!/usr/bin/env bash
# Reproduces the K x T ablation heatmap (paper Figure fig:ablation).
# For each (K, T), trains SimplexLoRA and LoRA on MNLI/DeBERTa for 2048 steps
# using the best configuration from the Table 2 setup. The reported heatmap
# cell value is val_acc(SimplexLoRA) - val_acc(LoRA).
#
# Output: wandb runs tagged "ablation_kt". Aggregate with
# additional_experiments/visualization.ipynb.
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

K_VALUES=(3 5 7 10 15)
T_VALUES=(5 10 15 20 30)
: "${SEED:=18}"
TASK=mnli
BUDGET=2048

# LoRA reference run (single, shared across all cells).
python ./glue_experiment/run_glue.py \
    --dataset_name glue \
    --task_name "$TASK" \
    --model_name_or_path microsoft/deberta-v3-base \
    --per_device_train_batch_size 32 \
    --per_device_eval_batch_size 32 \
    --gradient_accumulation_steps 6 \
    --learning_rate tuned \
    --lr_scheduler_type linear \
    --warmup_steps 100 \
    --max_steps "$BUDGET" \
    --eval_strategy steps \
    --eval_steps 256 \
    --save_strategy no \
    --ft_strategy LoRA \
    --lora_r 8 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --seed "$SEED" \
    --do_eval true \
    --do_predict false \
    --report_to wandb

for K in "${K_VALUES[@]}"; do
    for T in "${T_VALUES[@]}"; do
        python ./glue_experiment/run_glue.py \
            --dataset_name glue \
            --task_name "$TASK" \
            --model_name_or_path microsoft/deberta-v3-base \
            --per_device_train_batch_size 32 \
            --per_device_eval_batch_size 32 \
            --gradient_accumulation_steps 6 \
            --learning_rate tuned \
            --learning_rate_w 5e0 \
            --weight_decay_w 1e-4 \
            --lr_scheduler_type linear \
            --warmup_steps 30 \
            --max_steps "$BUDGET" \
            --eval_strategy steps \
            --eval_steps 256 \
            --save_strategy no \
            --ft_strategy SimplexLoRA \
            --lora_r 8 \
            --lora_alpha 32 \
            --lora_dropout 0.05 \
            --simplex_k "$K" \
            --simplex_t "$T" \
            --lora_extension smart \
            --seed "$SEED" \
            --do_eval true \
            --do_predict false \
            --report_to wandb
    done
done
