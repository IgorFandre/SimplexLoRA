#!/usr/bin/env bash
# P0.3b -- K sensitivity on Qwen3-8B / GSM8K.
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
export TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT="${WANDB_PROJECT:-SimplexLoRA-ablations}"
export WANDB_TAGS="ablation_K_qwen"

for K in 3 5 7 10 15; do
    for seed in 18 52 1917; do
        python ./run_experiment/run_experiment.py \
            --dataset gsm8k --model Qwen/Qwen3-8B \
            --padding_side left --optimizer adamw \
            --batch_size 4 --gradient_accumulation_steps 1 \
            --learning_rate 1e-4 --learning_rate_w 5e0 \
            --weight_decay 1e-4 --weight_decay_w 1e-4 \
            --lr_scheduler_type linear --warmup_ratio 0.1 \
            --max_train_steps 3500 --max_seq_length 512 --logging_steps 1 \
            --ft_strategy SimplexLoRA --lora_r 8 --lora_alpha 32 --lora_dropout 0.05 \
            --quantization_bit 4 --dtype bfloat16 --use_fast_tokenizer \
            --simplex_t 10 --simplex_k "$K" --extension smart \
            --max_eval_samples 1000 --eval_steps 250 \
            --seed "$seed" --wandb
    done
done
