#!/usr/bin/env bash
# P1.6 -- adapter reinit strategy at rank change.
#
# REQUIRES CODE PATCH:
#   * src/config.py: --reinit_strategy {kaiming_zero,full,svd_topk,zero}
#   * peft/src/peft/tuners/lora/layer.py rank-resize path: branch on strategy
#     - kaiming_zero (current): Kaiming uniform A, zero B
#     - full: Kaiming on both
#     - svd_topk: keep top-r singular components of old A*B
#     - zero: zero both
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
export WANDB_PROJECT="${WANDB_PROJECT:-SimplexLoRA-ablations}"
export WANDB_TAGS="ablation_reinit"

for strat in kaiming_zero full svd_topk zero; do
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
            --reinit_strategy "$strat" \
            --learning_rate_w 5e0 --weight_decay_w 1e-4 \
            --seed "$seed" --do_eval --do_predict false \
            --report_to wandb
    done
done
