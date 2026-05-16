#!/usr/bin/env bash
# Table 4 reproduction: LoRA on BART-large, ranks {1,2,4,8}, XSum + CNN/DailyMail, 3 seeds.
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

for dataset in xsum cnn_dailymail; do
    if [ "$dataset" = "cnn_dailymail" ]; then
        extra_ds_args="--dataset_config 3.0.0"
    else
        extra_ds_args=""
    fi
    for r in 1 2 4 8; do
        for seed in 18 52 1917; do
            python ./nlg_experiment/run_nlg.py \
                --dataset_name "$dataset" \
                $extra_ds_args \
                --model_name_or_path facebook/bart-large \
                --per_device_train_batch_size 8 \
                --per_device_eval_batch_size 32 \
                --gradient_accumulation_steps 16 \
                --learning_rate tuned \
                --lr_scheduler_type linear \
                --warmup_steps 50 \
                --weight_decay 1e-1 \
                --num_train_epochs 15 \
                --eval_strategy epoch \
                --save_strategy no \
                --ft_strategy LoRA \
                --lora_r "$r" \
                --lora_alpha 32 \
                --lora_dropout 0.05 \
                --seed "$seed" \
                --predict_with_generate true \
                --max_source_length 256 \
                --max_target_length 160 \
                --val_max_target_length 256 \
                --num_beams 8 \
                --do_eval true \
                --do_predict false \
                --report_to wandb
        done
    done
done
