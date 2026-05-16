#!/usr/bin/env bash
# P1.4 -- omega initialization ablation.
#
# REQUIRES CODE PATCH: add --simplex_init {ones,uniform,onehot,prior} flag.
#   * src/config.py: register field on TrainingArguments
#   * peft/src/peft/tuners/lora/layer.py update_layer:152 -- branch on init mode
#   * peft/src/peft/tuners/lora/config.py: forward simplex_init through LoraConfig
# Without the patch the runs below all behave identically (ones init).
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES
export WANDB_PROJECT="${WANDB_PROJECT:-SimplexLoRA-ablations}"
export WANDB_TAGS="ablation_omega_init"

for init in ones uniform onehot prior; do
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
            --simplex_init "$init" \
            --learning_rate_w 5e0 --weight_decay_w 1e-4 \
            --seed "$seed" --do_eval --do_predict false \
            --report_to wandb
    done
done
