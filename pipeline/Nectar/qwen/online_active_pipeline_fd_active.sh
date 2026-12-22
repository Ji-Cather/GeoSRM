#!/bin/bash
# FD-Active Pipeline Script for Qwen2.5 Models
# Combines Algorithm 3 (FD sketch) + M-AUPO active context selection (Theorem G.2)
#
# Key idea:
#   - M-AUPO-style active context selection: x_t = argmax_x f_t(x, S_K(x))
#   - FD sketch-based Hessian approximation: ||z||^2_{H^{-1}} via sketch S (m×d)
#   - O(m²d) per solve instead of O(d³) for full Hessian
#
# Aligned with Lee2025multiple Section 6.2:
#   |X| = 5000 candidate prompts
#   T   = 20000 total rounds
#   K   = 7 responses per prompt
#
# For Nectar dataset (berkeley-nest/Nectar)
#
# Usage:
#   # Qwen2.5-7B-Instruct (default)
#   bash pipeline/Nectar/qwen/online_active_pipeline_fd_active.sh
#
#   # Qwen2.5-3B-Instruct
#   MODEL_SIZE=3B bash pipeline/Nectar/qwen/online_active_pipeline_fd_active.sh
#
#   # Qwen2.5-1.5B-Instruct
#   MODEL_SIZE=1.5B bash pipeline/Nectar/qwen/online_active_pipeline_fd_active.sh
#
# Variants (via environment variables):
#   MODEL_SIZE: Qwen2.5 model size, one of {1.5B, 3B, 7B}, default 7B
#   SKETCH_SIZE: FD sketch dimension (m), default = hidden_size / 4 per model
#       1.5B -> 384 (hidden_size=1536)
#       3B   -> 512 (hidden_size=2048)
#       7B   -> 896 (hidden_size=3584)
#   LAMBDA_REG: Regularization (lambda), default 0.1
#   K_MAX: Max assortment size, default 7
#   MAX_SAMPLES: Candidate pool |X|, default 5000
#   MAX_SELECT_SAMPLES: Total rounds T, default 20000
#   MAX_EPOCHS: Number of epochs, default 4

set -e

source "$(dirname "$0")/../../../env.sh"

# Model size selection: 1.5B, 3B, or 7B
MODEL_SIZE=${MODEL_SIZE:-"7B"}

# Map MODEL_SIZE to pretrain path and default sketch_size (= hidden_size / 4)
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

# Default parameters (aligned with Lee2025multiple Section 6.2)
SKETCH_SIZE=${SKETCH_SIZE:-${DEFAULT_SKETCH_SIZE}}
LAMBDA_REG=${LAMBDA_REG:-0.1}
K_MAX=${K_MAX:-7}
MAX_SAMPLES=${MAX_SAMPLES:-5000}          # |X| = 5000 candidate prompts
MAX_SELECT_SAMPLES=${MAX_SELECT_SAMPLES:-20000}  # T = 20000 total rounds
MAX_EPOCHS=${MAX_EPOCHS:-4}              # 5000 × 4 = 20000
SEED=${SEED:-42}
DATASET=${DATASET:-"${data_root}/Nectar"}
WANDB_KEY=${WANDB_KEY:-"${wandb_key}"}

# Set WANDB API key for online logging
export WANDB_API_KEY=${WANDB_KEY}

echo "============================================"
echo " FD-Active: Algorithm 3 + M-AUPO Selection"
echo " (FD sketch Mahalanobis + active context selection)"
echo " Model: Qwen2.5-${MODEL_SIZE}-Instruct (${PRETRAIN})"
echo " Dataset: ${DATASET}"
echo " K_max: ${K_MAX}"
echo " Sketch size (m): ${SKETCH_SIZE}"
echo " Lambda: ${LAMBDA_REG}"
echo " |X| (candidate pool): ${MAX_SAMPLES}"
echo " T (total rounds): ${MAX_SELECT_SAMPLES}"
echo " Max epochs: ${MAX_EPOCHS}"
echo " Seed: ${SEED}"
echo "============================================"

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
