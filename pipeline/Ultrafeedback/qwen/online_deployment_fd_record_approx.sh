#!/bin/bash
# =============================================================================
# Deployment-time adaptation with FD + matrix approximation error recording
# (Task 2 diagnostic: measure FD sketch approximation quality)
#
# Usage:
#   # Default: Qwen2.5-7B, with approx error recording
#   bash pipeline/Ultrafeedback/qwen/online_deployment_fd_record_approx.sh
#
#   # Choose model size
#   MODEL_SIZE=3B bash pipeline/Ultrafeedback/qwen/online_deployment_fd_record_approx.sh
#
# Environment variables:
#   MODEL_SIZE        : Qwen2.5 RM size, one of {1.5B, 3B, 7B}, default 7B
#   STOP_T            : number of deployment iterations, default 1 (diagnostic only needs t=0)
# =============================================================================

source "$(dirname "$0")/../../../env.sh"

# Model size selection: 1.5B, 3B, or 7B
MODEL_SIZE=${MODEL_SIZE:-"7B"}
STOP_T=${STOP_T:-1}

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

LOG_DIR="./logs/ultrafeedback/qwen/approx_error"
mkdir -p $LOG_DIR
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/online_deployment_fd_record_approx_qwen2.5-${RM_SIZE}_${TIMESTAMP}.log"

echo "============================================"
echo " Deployment FD + Approx Error Recording"
echo " Model:   Qwen2.5-${MODEL_SIZE}"
echo " stop_t:  ${STOP_T}"
echo "============================================"
echo "Starting deployment at $(date)" | tee -a $LOG_FILE
echo "Log file: $LOG_FILE" | tee -a $LOG_FILE

python pipeline/Ultrafeedback/qwen/online_deployment_ultrafeedback_qwen.py \
    --method ppo \
    --rm_type fd \
    --rm_size ${RM_SIZE} \
    --rm_strategy best_quartile \
    --record_approx_error \
    --total_T ${STOP_T} \
    --start_t 0 \
    --stop_t ${STOP_T} 2>&1 | tee -a $LOG_FILE

echo "Finished deployment at $(date)" | tee -a $LOG_FILE
