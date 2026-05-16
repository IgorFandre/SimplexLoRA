#!/usr/bin/env bash
# Reproduces SimplexLoRA rows of Table 2 (Llama 3.1 8B, ranks {1,2,4,8}, GLUE).
# Hyperparameters per paper Appendix Table tab:hp_llama.
# Canonical SimplexLoRA schedule: K=5, T=10, lr_omega=5, two-phase cosine scheduler.
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
: "${HF_TOKEN:?HF_TOKEN must be set for meta-llama/Meta-Llama-3.1-8B}"

for task_name in mnli sst2 cola qqp qnli rte mrpc; do
    case $task_name in
        rte)  batch_size=8 ;;
        *)    batch_size=16 ;;
    esac

    for r in 1 2 4 8; do
        for seed in 18 52 1917; do
            python ./glue_experiment/run_glue.py \
                --dataset_name glue \
                --task_name "$task_name" \
                --model_name_or_path meta-llama/Meta-Llama-3.1-8B \
                --per_device_train_batch_size "$batch_size" \
                --per_device_eval_batch_size "$batch_size" \
                --gradient_accumulation_steps 1 \
                --learning_rate tuned \
                --learning_rate_w 5e0 \
                --weight_decay_w 1e-4 \
                --lr_scheduler_type cosine \
                --max_seq_length 1024 \
                --warmup_steps 50 \
                --max_steps 1024 \
                --eval_strategy steps \
                --eval_steps 256 \
                --save_strategy no \
                --ft_strategy SimplexLoRA \
                --lora_r "$r" \
                --lora_alpha 32 \
                --lora_dropout 0.05 \
                --simplex_t 10 \
                --simplex_k 5 \
                --lora_extension smart \
                --seed "$seed" \
                --do_eval true \
                --do_predict false \
                --bf16 true \
                --report_to wandb
        done
    done
done
