#!/usr/bin/env bash
# P0.3a -- K sensitivity on Llama-3.1-8B / MNLI.
# Confirms K=5 default transfers across scale.
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
: "${HF_TOKEN:?HF_TOKEN must be set for meta-llama/Meta-Llama-3.1-8B}"
export WANDB_PROJECT="${WANDB_PROJECT:-SimplexLoRA-ablations}"
export WANDB_TAGS="ablation_K_llama"

for K in 3 5 7 10 15; do
    for seed in 18 52 1917; do
        python ./glue_experiment/run_glue.py \
            --dataset_name glue --task_name mnli \
            --model_name_or_path meta-llama/Meta-Llama-3.1-8B \
            --per_device_train_batch_size 16 --per_device_eval_batch_size 16 \
            --gradient_accumulation_steps 1 \
            --learning_rate tuned --lr_scheduler_type cosine \
            --max_seq_length 1024 --warmup_steps 50 --max_steps 1024 \
            --eval_strategy steps --eval_steps 256 --save_strategy no \
            --ft_strategy SimplexLoRA \
            --lora_r 8 --lora_alpha 32 --lora_dropout 0.05 \
            --simplex_t 10 --simplex_k "$K" --lora_extension smart \
            --learning_rate_w 5e0 --weight_decay_w 1e-4 \
            --seed "$seed" --bf16 true --do_eval --do_predict false \
            --report_to wandb
    done
done
