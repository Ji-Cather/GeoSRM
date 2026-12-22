#!/bin/bash
# =============================================================================
# Deployment-time adaptation with HVP + matrix approximation error recording
# (Task 2 diagnostic: measure HVP approximation quality with different f functions)
#
# Usage:
#   # Default: Qwen2.5-7B, damping_strategy=linear, with approx error recording
#   bash pipeline/Ultrafeedback/qwen/online_deployment_hvp_record_approx.sh
#
#   # Choose damping strategy (linear | log | square | cosine | constant)
#   DAMPING_STRATEGY=log bash pipeline/Ultrafeedback/qwen/online_deployment_hvp_record_approx.sh
#
#   # Choose model size
#   MODEL_SIZE=3B DAMPING_STRATEGY=cosine bash pipeline/Ultrafeedback/qwen/online_deployment_hvp_record_approx.sh
#
# Environment variables:
#   MODEL_SIZE        : Qwen2.5 RM size, one of {1.5B, 3B, 7B}, default 7B
#   DAMPING_STRATEGY  : f(t/T) function, one of {linear, log, square, cosine, constant}, default linear
#   STOP_T            : number of deployment iterations, default 1 (diagnostic only needs t=0)
# =============================================================================

source "$(dirname "$0")/../../../env.sh"

# Model size selection: 1.5B, 3B, or 7B
MODEL_SIZE=${MODEL_SIZE:-"7B"}
DAMPING_STRATEGY=${DAMPING_STRATEGY:-"linear"}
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

# Validate damping strategy
case ${DAMPING_STRATEGY} in
    linear|log|square|cosine|constant) ;;
    *)
        echo "Error: DAMPING_STRATEGY must be one of {linear, log, square, cosine, constant}, got '${DAMPING_STRATEGY}'"
        exit 1
        ;;
esac

LOG_DIR="./logs/ultrafeedback/qwen/approx_error"
mkdir -p $LOG_DIR
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/online_deployment_hvp_record_approx_qwen2.5-${RM_SIZE}_${DAMPING_STRATEGY}_${TIMESTAMP}.log"

echo "============================================"
echo " Deployment HVP + Approx Error Recording"
echo " Model:   Qwen2.5-${MODEL_SIZE}"
echo " f func:  ${DAMPING_STRATEGY}"
echo " stop_t:  ${STOP_T}"
echo "============================================"
echo "Starting deployment at $(date)" | tee -a $LOG_FILE
echo "Log file: $LOG_FILE" | tee -a $LOG_FILE

python pipeline/Ultrafeedback/qwen/online_deployment_ultrafeedback_qwen.py \
    --method ppo \
    --rm_type hvp \
    --rm_size ${RM_SIZE} \
    --rm_strategy best_quartile \
    --rm_damping_strategy ${DAMPING_STRATEGY} \
    --record_approx_error \
    --total_T ${STOP_T} \
    --start_t 0 \
    --stop_t ${STOP_T} 2>&1 | tee -a $LOG_FILE

echo "Finished deployment at $(date)" | tee -a $LOG_FILE
