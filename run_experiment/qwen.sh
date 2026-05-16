#!/usr/bin/env bash
# Table 3 reproduction: LoRA vs SimplexLoRA on Qwen3-8B, ranks {1,2,4,8},
# datasets {GSM8K, BoolQ, HellaSwag}, 3 seeds. Canonical K=5, T=10, lr_omega=5.
# Hyperparameters per paper Appendix Table tab:hp_qwen.
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
export TOKENIZERS_PARALLELISM=false

for dataset in gsm8k boolq hellaswag; do
    for ft in LoRA SimplexLoRA; do
        for r in 1 2 4 8; do
            for seed in 18 52 1917; do
                extra=""
                if [ "$ft" = "SimplexLoRA" ]; then
                    extra="--simplex_k 5 --simplex_t 10 --extension smart"
                fi
                python ./run_experiment/run_experiment.py \
                    --dataset "$dataset" \
                    --seed "$seed" \
                    --model Qwen/Qwen3-8B \
                    --padding_side left \
                    --optimizer adamw \
                    --batch_size 4 \
                    --gradient_accumulation_steps 1 \
                    --learning_rate 1e-4 \
                    --weight_decay 1e-4 \
                    --weight_decay_w 1e-4 \
                    --learning_rate_w 5e0 \
                    --lr_scheduler_type linear \
                    --warmup_ratio 0.1 \
                    --max_train_steps 3500 \
                    --max_seq_length 512 \
                    --logging_steps 1 \
                    --ft_strategy "$ft" \
                    --lora_r "$r" \
                    --lora_alpha 32 \
                    --lora_dropout 0.05 \
                    --quantization_bit 4 \
                    --dtype bfloat16 \
                    --use_fast_tokenizer \
                    --max_eval_samples 1000 \
                    --eval_steps 250 \
                    $extra \
                    --wandb
            done
        done
    done
done
