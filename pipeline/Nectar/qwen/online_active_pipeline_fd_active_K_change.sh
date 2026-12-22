#!/bin/bash
# FD-Active Pipeline — K_max Sweep (K_max = 2, 4)
#
# Runs the same FD-Active pipeline as online_active_pipeline_fd_active.sh
# but iterates over K_max ∈ {2, 4} to study the effect of the max
# assortment size on online RLHF performance.
#
# All other parameters (model, sketch size, lambda, epochs, …) are kept
# at their defaults and can still be overridden via environment variables.
#
# Usage:
#   bash pipeline/Nectar/qwen/online_active_pipeline_fd_active_K_change.sh
#
#   # With a different model size
#   MODEL_SIZE=3B bash pipeline/Nectar/qwen/online_active_pipeline_fd_active_K_change.sh

set -e

source "$(dirname "$0")/../../../env.sh"

# ---- K values to sweep ----
K_VALUES=(2 4)

# ---- Model size selection: 1.5B, 3B, or 7B ----
MODEL_SIZE=${MODEL_SIZE:-"7B"}

case ${MODEL_SIZE} in
    1.5B)
        PRETRAIN="${model_root}/Qwen2.5-1.5B-Instruct"
        DEFAULT_SKETCH_SIZE=384   # hidden_size=1536 / 4
        ;;
    3B)
        PRETRAIN="${model_root}/Qwen2.5-3B-Instruct"
        DEFAULT_SKETCH_SIZE=512   # hidden_size=2048 / 4
        ;;
    7B)
        PRETRAIN="${model_root}/Qwen2.5-7B-Instruct"
        DEFAULT_SKETCH_SIZE=896   # hidden_size=3584 / 4
        ;;
    *)
        echo "Error: MODEL_SIZE must be one of {1.5B, 3B, 7B}, got '${MODEL_SIZE}'"
        exit 1
        ;;
esac

# ---- Default parameters (aligned with Lee2025multiple Section 6.2) ----
SKETCH_SIZE=${SKETCH_SIZE:-${DEFAULT_SKETCH_SIZE}}
LAMBDA_REG=${LAMBDA_REG:-0.1}
MAX_SAMPLES=${MAX_SAMPLES:-5000}          # |X| = 5000 candidate prompts
MAX_SELECT_SAMPLES=${MAX_SELECT_SAMPLES:-20000}  # T = 20000 total rounds
MAX_EPOCHS=${MAX_EPOCHS:-4}              # 5000 × 4 = 20000
SEED=${SEED:-42}
DATASET=${DATASET:-"${data_root}/Nectar"}
WANDB_KEY=${WANDB_KEY:-"${wandb_key}"}

export WANDB_API_KEY=${WANDB_KEY}

echo "============================================"
echo " FD-Active: K_max Sweep"
echo " K values: ${K_VALUES[*]}"
echo " Model: Qwen2.5-${MODEL_SIZE}-Instruct (${PRETRAIN})"
echo " Dataset: ${DATASET}"
echo " Sketch size (m): ${SKETCH_SIZE}"
echo " Lambda: ${LAMBDA_REG}"
echo " |X| (candidate pool): ${MAX_SAMPLES}"
echo " T (total rounds): ${MAX_SELECT_SAMPLES}"
echo " Max epochs: ${MAX_EPOCHS}"
echo " Seed: ${SEED}"
echo "============================================"

for K_MAX in "${K_VALUES[@]}"; do
    echo ""
    echo "--------------------------------------------"
    echo " Running K_max = ${K_MAX}"
    echo "--------------------------------------------"

    python pipeline/Nectar/qwen/online_active_rlhf_pipeline.py \
        --method fd_active \
        --wandb_key "${WANDB_KEY}" \
        --sketch_size ${SKETCH_SIZE} \
        --lambda_reg ${LAMBDA_REG} \
        --K_max ${K_MAX} \
        --max_samples ${MAX_SAMPLES} \
        --max_select_samples ${MAX_SELECT_SAMPLES} \
        --max_epochs ${MAX_EPOCHS} \
        --pretrain "${PRETRAIN}" \
        --dataset "${DATASET}" \
        --seed ${SEED}

    echo "--------------------------------------------"
    echo " Finished K_max = ${K_MAX}"
    echo "--------------------------------------------"
done

echo ""
echo "============================================"
echo " K_max sweep complete! Ran K ∈ {${K_VALUES[*]}}"
echo "============================================"
