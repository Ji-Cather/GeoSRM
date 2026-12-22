#!/bin/bash
# Uniform-Context+GreedyMax Baseline (Ablation)
#
# Key idea (ablation of M-AUPO):
#   - Context:   x_t ~ Uniform(batch)                      (random, no active scoring)
#   - Assortment: same exact-Hessian GreedyMax as M-AUPO   (Eq. 11-12, RB loss)
#   - Update:    same exact full-Hessian OMD-RB as M-AUPO  (Procedure 2)
#
# Compared to M-AUPO, the ONLY algorithmic difference is context selection.
# This isolates the effect of active context selection.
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
#   bash pipeline/Nectar/qwen/online_active_pipeline_uniform.sh
#
#   # Qwen2.5-3B-Instruct
#   MODEL_SIZE=3B bash pipeline/Nectar/qwen/online_active_pipeline_uniform.sh
#
#   # Qwen2.5-1.5B-Instruct
#   MODEL_SIZE=1.5B bash pipeline/Nectar/qwen/online_active_pipeline_uniform.sh
#
# Variants (via environment variables):
#   MODEL_SIZE: Qwen2.5 model size, one of {1.5B, 3B, 7B}, default 7B
#   LAMBDA_REG: Regularization (lambda), default 0.1
#   K_MAX: Max assortment size, default 7
#   MAX_SAMPLES: Candidate pool |X|, default 5000
#   MAX_SELECT_SAMPLES: Total rounds T, default 20000
#   MAX_EPOCHS: Number of epochs, default 4
#
# Note: NO sketch_size parameter — Uniform uses full d×d Hessian (no FD).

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
echo " Uniform-Context+GreedyMax Baseline (Ablation)"
echo " Random context + exact-Hessian GreedyMax assortment"
echo " Same OMD-RB update as M-AUPO"
echo " Model: Qwen2.5-${MODEL_SIZE}-Instruct (${PRETRAIN})"
echo " Dataset: ${DATASET}"
echo " K_max: ${K_MAX}"
echo " Lambda: ${LAMBDA_REG}"
echo " |X| (candidate pool): ${MAX_SAMPLES}"
echo " T (total rounds): ${MAX_SELECT_SAMPLES}"
echo " Max epochs: ${MAX_EPOCHS}"
echo " Seed: ${SEED}"
echo " (No FD sketch — full d×d Hessian)"
echo "============================================"

python pipeline/Nectar/qwen/online_active_rlhf_pipeline.py \
    --method uniform \
    --wandb_key "${WANDB_KEY}" \
    --lambda_reg ${LAMBDA_REG} \
    --K_max ${K_MAX} \
    --max_samples ${MAX_SAMPLES} \
    --max_select_samples ${MAX_SELECT_SAMPLES} \
    --max_epochs ${MAX_EPOCHS} \
    --pretrain "${PRETRAIN}" \
    --dataset "${DATASET}" \
    --seed ${SEED}
