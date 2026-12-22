#!/bin/bash
# M-AUPO Pipeline Script for Qwen2.5 Models (Theorem G.2: Active Learning Setting)
# From Lee2025multiple: "Preference-based Reinforcement Learning beyond
# Pairwise Comparisons: Benefits of Multiple Options"
#
# M-AUPO = Maximizing Average Uncertainty for Preference Optimization
# Exact OMD with full d×d Hessian — NO FD-sketch approximation.
#
# Key difference from fd_multiset (Algorithm 3):
#   - fd_multiset: processes all contexts in each batch passively, uses FD sketch
#   - M-AUPO (Theorem G.2): ACTIVELY selects context x_t = argmax_x f_t(x, S_K(x))
#                            with exact H^{-1} (no sketch)
#
# Aligned with Lee2025multiple Section 6.2:
#   |X| = 5000 candidate prompts
#   T   = 20000 total rounds (each prompt queried ~4 times on average)
#   K   = 7 responses per prompt
#
# For Nectar dataset (berkeley-nest/Nectar)
#
# Usage:
#   # Qwen2.5-7B-Instruct (default)
#   bash pipeline/Nectar/qwen/online_active_pipeline_maupo.sh
#
#   # Qwen2.5-3B-Instruct
#   MODEL_SIZE=3B bash pipeline/Nectar/qwen/online_active_pipeline_maupo.sh
#
#   # Qwen2.5-1.5B-Instruct
#   MODEL_SIZE=1.5B bash pipeline/Nectar/qwen/online_active_pipeline_maupo.sh
#
# Variants (via environment variables):
#   MODEL_SIZE: Qwen2.5 model size, one of {1.5B, 3B, 7B}, default 7B
#   LAMBDA_REG: Regularization (lambda), default 0.1
#   K_MAX: Max assortment size, default 7
#   MAX_SAMPLES: Candidate pool |X|, default 5000 (paper setting)
#   MAX_SELECT_SAMPLES: Total rounds T, default 20000 (paper setting)
#   MAX_EPOCHS: Number of epochs, default 4 (5000 × 4 = 20000)

set -e

source "$(dirname "$0")/../../../env.sh"

# Model size selection: 1.5B, 3B, or 7B
MODEL_SIZE=${MODEL_SIZE:-"7B"}

# Map MODEL_SIZE to pretrain path
case ${MODEL_SIZE} in
    1.5B)
        PRETRAIN="${model_root}/Qwen2.5-1.5B-Instruct"
        ;;
    3B)
        PRETRAIN="${model_root}/Qwen2.5-3B-Instruct"
        ;;
    7B)
        PRETRAIN="${model_root}/Qwen2.5-7B-Instruct"
        ;;
    *)
        echo "Error: MODEL_SIZE must be one of {1.5B, 3B, 7B}, got '${MODEL_SIZE}'"
        exit 1
        ;;
esac

# Default parameters (aligned with Lee2025multiple Section 6.2)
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
echo " M-AUPO: Active Context Selection (Thm G.2)"
echo " (Lee2025multiple Sec 6.2 aligned)"
echo " Exact OMD, no FD-sketch"
echo " Model: Qwen2.5-${MODEL_SIZE}-Instruct (${PRETRAIN})"
echo " Dataset: ${DATASET}"
echo " K_max: ${K_MAX}"
echo " Lambda: ${LAMBDA_REG}"
echo " |X| (candidate pool): ${MAX_SAMPLES}"
echo " T (total rounds): ${MAX_SELECT_SAMPLES}"
echo " Max epochs: ${MAX_EPOCHS}"
echo " Seed: ${SEED}"
echo "============================================"

python pipeline/Nectar/qwen/online_active_rlhf_pipeline.py \
    --method maupo \
    --wandb_key "${WANDB_KEY}" \
    --lambda_reg ${LAMBDA_REG} \
    --K_max ${K_MAX} \
    --max_samples ${MAX_SAMPLES} \
    --max_select_samples ${MAX_SELECT_SAMPLES} \
    --max_epochs ${MAX_EPOCHS} \
    --pretrain "${PRETRAIN}" \
    --dataset "${DATASET}" \
    --seed ${SEED}
