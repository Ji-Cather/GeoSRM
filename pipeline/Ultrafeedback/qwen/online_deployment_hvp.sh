#!/bin/bash
# Deployment-time adaptation with HVP (论文Section 5.3) for Qwen2.5 reward model
# 参数设置依据论文Appendix G.1
#
# Usage:
#   # Qwen2.5-7B (default)
#   bash pipeline/Ultrafeedback/qwen/online_deployment_hvp.sh
#
#   # Qwen2.5-3B
#   MODEL_SIZE=3B bash pipeline/Ultrafeedback/qwen/online_deployment_hvp.sh
#
#   # Qwen2.5-1.5B
#   MODEL_SIZE=1.5B bash pipeline/Ultrafeedback/qwen/online_deployment_hvp.sh
#
# Variants (via environment variables):
#   MODEL_SIZE: Qwen2.5 RM size, one of {1.5B, 3B, 7B}, default 7B

#   RM_STRATEGY: sampling strategy, one of {best_quartile, best_worst, best_second, random}, default best_quartile

source "$(dirname "$0")/../../../env.sh"

# Model size selection: 1.5B, 3B, or 7B
MODEL_SIZE=${MODEL_SIZE:-"7B"}
RM_STRATEGY=${RM_STRATEGY:-"best_quartile"}
INIT_VALUE_HEAD=${INIT_VALUE_HEAD:-"1"}

# Optional: skip value head re-initialization (pass --no_init_value_head to python)
HEAD_INIT_ARGS=""
if [[ "${INIT_VALUE_HEAD}" == "0" ]]; then
    HEAD_INIT_ARGS="--no_init_value_head"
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
LOG_FILE="$LOG_DIR/online_deployment_hvp_qwen2.5-${RM_SIZE}_${TIMESTAMP}.log"

echo "============================================"
echo " Deployment HVP: Qwen2.5-${MODEL_SIZE} Reward Model"
if [[ "${INIT_VALUE_HEAD}" == "0" ]]; then
    echo " Value head: skip re-initialization (loaded from checkpoint)"
fi
echo "============================================"
echo "Starting deployment at $(date)" | tee -a $LOG_FILE
echo "Log file: $LOG_FILE" | tee -a $LOG_FILE

python pipeline/Ultrafeedback/qwen/online_deployment_ultrafeedback_qwen.py \
    --method ppo \
    --rm_type hvp \
    --rm_size ${RM_SIZE} \
    --rm_strategy ${RM_STRATEGY} \
    ${HEAD_INIT_ARGS} \
    --total_T 20 \
    --start_t 0 \
    --stop_t 20 2>&1 | tee -a $LOG_FILE

echo "Finished deployment at $(date)" | tee -a $LOG_FILE
