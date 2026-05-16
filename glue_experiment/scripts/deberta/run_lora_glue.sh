#!/usr/bin/env bash
# Table 2 reproduction: LoRA on DeBERTaV3-base, ranks {1,2,4,8}, 7 GLUE tasks, 3 seeds.
# Hyperparameters per paper Appendix Table tab:hp_deberta (all linear layers).
set -euo pipefail

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

for task_name in mnli sst2 cola qqp qnli rte mrpc; do
    case $task_name in
        mnli)   num_train_epochs=7;  batch_size=32 ;;
        sst2)   num_train_epochs=10; batch_size=32 ;;
        qnli)   num_train_epochs=5;  batch_size=32 ;;
        qqp)    num_train_epochs=5;  batch_size=32 ;;
        cola)   num_train_epochs=15; batch_size=64 ;;
        rte)    num_train_epochs=50; batch_size=64 ;;
        mrpc)   num_train_epochs=30; batch_size=64 ;;
    esac

    for r in 1 2 4 8; do
        for seed in 18 52 1917; do
            python ./glue_experiment/run_glue.py \
                --dataset_name glue \
                --task_name "$task_name" \
                --model_name_or_path microsoft/deberta-v3-base \
                --per_device_train_batch_size "$batch_size" \
                --per_device_eval_batch_size "$batch_size" \
                --gradient_accumulation_steps 6 \
                --learning_rate tuned \
                --lr_scheduler_type linear \
                --warmup_steps 100 \
                --num_train_epochs "$num_train_epochs" \
                --eval_strategy epoch \
                --save_strategy no \
                --ft_strategy LoRA \
                --lora_r "$r" \
                --lora_alpha 32 \
                --lora_dropout 0.05 \
                --seed "$seed" \
                --do_eval true \
                --do_predict false \
                --report_to wandb
        done
    done
done
