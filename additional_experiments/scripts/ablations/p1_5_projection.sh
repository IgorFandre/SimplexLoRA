#!/usr/bin/env bash
# P1.5 -- projection method ablation: Euclidean (ours) vs softmax variants vs KL.
#
# REQUIRES CODE PATCH:
#   * src/optimizers.py: add proj_softmax(temperature) and proj_kl alongside proj_simplex_euclidean
#   * src/config.py: --simplex_projection {euclidean,softmax_05,softmax_2,kl}
#   * glue_experiment/run_glue.py: select proj fn based on flag before constructing SimplexAdamW
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
export WANDB_PROJECT="${WANDB_PROJECT:-SimplexLoRA-ablations}"
export WANDB_TAGS="ablation_projection"

for proj in euclidean softmax_05 softmax_2 kl; do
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
        --simplex_projection "$proj" \
        --learning_rate_w 5e0 --weight_decay_w 1e-4 \
        --seed 18 --do_eval --do_predict false \
        --report_to wandb
done
