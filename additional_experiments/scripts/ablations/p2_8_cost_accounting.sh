#!/usr/bin/env bash
# P2.8 -- wall-clock + peak-memory comparison on MNLI/DeBERTa.
# train_runtime + train_memory_gb already logged by run_glue.py (see lines 138-139).
# Fix budget (max_steps 2048) so cost differences reflect algorithm not data.
# ElaLoRA / FlexLoRA not in repo -- numbers must come from their papers.
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
export WANDB_PROJECT="${WANDB_PROJECT:-SimplexLoRA-ablations}"
export WANDB_TAGS="ablation_cost"

for ft in LoRA AdaLoRA SimplexLoRA; do
    extra=""
    if [ "$ft" = "SimplexLoRA" ]; then
        extra="--simplex_t 10 --simplex_k 5 --lora_extension smart --learning_rate_w 5e0 --weight_decay_w 1e-4"
    fi
    python ./glue_experiment/run_glue.py \
        --dataset_name glue --task_name mnli \
        --model_name_or_path microsoft/deberta-v3-base \
        --per_device_train_batch_size 32 --per_device_eval_batch_size 32 \
        --gradient_accumulation_steps 6 \
        --learning_rate tuned --lr_scheduler_type linear --warmup_steps 30 \
        --max_steps 2048 --eval_strategy steps --eval_steps 512 --save_strategy no \
        --ft_strategy "$ft" --lora_r 8 --lora_alpha 32 --lora_dropout 0.05 \
        --seed 18 --do_eval --do_predict false \
        --report_to wandb \
        $extra
done
