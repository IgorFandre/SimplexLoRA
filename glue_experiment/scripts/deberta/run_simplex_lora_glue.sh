#!/usr/bin/env bash
# Reproduces SimplexLoRA rows of Table 2 (DeBERTaV3-base, ranks {1,2,4,8}, GLUE).
# Hyperparameters per paper Appendix Table tab:hp_deberta.
# Canonical SimplexLoRA schedule: K=5, T=10, lr_omega=5, two-phase linear scheduler.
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
                --learning_rate_w 5e0 \
                --weight_decay_w 1e-4 \
                --lr_scheduler_type linear \
                --warmup_steps 30 \
                --num_train_epochs "$num_train_epochs" \
                --eval_strategy epoch \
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
                --report_to wandb
        done
    done
done
