#!/bin/bash
# Deployment-time adaptation with FD (Finite Difference) for Qwen2.5 reward model
#
# Usage:
#   # Qwen2.5-7B (default)
#   bash pipeline/Ultrafeedback/qwen/online_deployment_fd.sh
#
#   # Qwen2.5-3B
#   MODEL_SIZE=3B bash pipeline/Ultrafeedback/qwen/online_deployment_fd.sh
#
#   # Qwen2.5-1.5B
#   MODEL_SIZE=1.5B bash pipeline/Ultrafeedback/qwen/online_deployment_fd.sh
#
# Variants (via environment variables):
#   MODEL_SIZE: Qwen2.5 RM size, one of {1.5B, 3B, 7B}, default 7B
#     Sketch size (m) is set automatically per model:
#       1.5B -> 384 (hidden_size=1536 / 4)
#       3B   -> 512 (hidden_size=2048 / 4)
#       7B   -> 896 (hidden_size=3584 / 4)
#
#   FD_SKETCH_SIZE: override the FD sketch size (optional)
#     Example (7B, hidden_size=3584):
#       FD_SKETCH_SIZE=448  # 1/8  hidden size
#       FD_SKETCH_SIZE=224  # 1/16 hidden size
#       FD_SKETCH_SIZE=112  # 1/32 hidden size
#     When set, checkpoints go to a separate ckpt_dir with a _d{m} suffix.
#
#   RM_STRATEGY: sampling strategy, one of {best_quartile, best_worst, best_second, random}, default best_quartile

source "$(dirname "$0")/../../../env.sh"

# # Workaround for NVML driver/library mismatch on shared GPU nodes
# # Kernel module is 580.173.02 but user-space library is 580.178;
# # disabling NCCL P2P avoids the nvmlInit_v2() call that triggers the mismatch error.
# export NCCL_P2P_DISABLE=1

# Model size selection: 1.5B, 3B, or 7B
MODEL_SIZE=${MODEL_SIZE:-"7B"}
RM_STRATEGY=${RM_STRATEGY:-"best_quartile"}
FD_SKETCH_SIZE=${FD_SKETCH_SIZE:-""}
INIT_VALUE_HEAD=${INIT_VALUE_HEAD:-"1"}

# Optional FD sketch size override
SKETCH_ARGS=""
if [ -n "$FD_SKETCH_SIZE" ]; then
    SKETCH_ARGS="--fd_sketch_size $FD_SKETCH_SIZE"
fi

# Optional: preserve the trained value head across iterations (opt-in, default off)
HEAD_ARGS=()
if [[ "${PRESERVE_RM_HEAD:-0}" == "1" ]]; then
    HEAD_ARGS+=(--preserve_rm_head)
fi

# Optional: skip value head re-initialization (default on, set INIT_VALUE_HEAD=0 to skip)
if [[ "${INIT_VALUE_HEAD}" == "0" ]]; then
    HEAD_ARGS+=(--no_init_value_head)
fi

# Map MODEL_SIZE to rm_size (lowercase) for the python script
case ${MODEL_SIZE} in
    1.5B) RM_SIZE="1.5b" ;;
    3B)   RM_SIZE="3b"   ;;
    7B)   RM_SIZE="7b"   ;;
    *)
        echo "Error: MODEL_SIZE must be one of {1.5B, 3B, 7B}, got '${MODEL_SIZE}'"
        exit 1
        ;;
esac

LOG_DIR="./logs/ultrafeedback/qwen"
mkdir -p $LOG_DIR
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/online_deployment_fd_qwen2.5-${RM_SIZE}_${TIMESTAMP}.log"

echo "============================================"
echo " Deployment FD: Qwen2.5-${MODEL_SIZE} Reward Model"
if [ -n "$FD_SKETCH_SIZE" ]; then
    echo " Sketch size: ${FD_SKETCH_SIZE} (override)"
else
    echo " Sketch size will be auto-selected by python"
fi
if [[ "${PRESERVE_RM_HEAD:-0}" == "1" ]]; then
    echo " Value head: preserved across iterations (headkeep)"
fi
if [[ "${INIT_VALUE_HEAD}" == "0" ]]; then
    echo " Value head: skip re-initialization (loaded from checkpoint)"
fi
echo "============================================"
echo "Starting deployment at $(date)" | tee -a $LOG_FILE
echo "Log file: $LOG_FILE" | tee -a $LOG_FILE

python pipeline/Ultrafeedback/qwen/online_deployment_ultrafeedback_qwen.py \
    --method ppo \
    --rm_type fd \
    --rm_size ${RM_SIZE} \
    --rm_strategy ${RM_STRATEGY} \
    ${SKETCH_ARGS} \
    "${HEAD_ARGS[@]}" \
    --total_T 20 \
    --start_t 0 \
    --stop_t 20 2>&1 | tee -a $LOG_FILE

echo "Finished deployment at $(date)" | tee -a $LOG_FILE
