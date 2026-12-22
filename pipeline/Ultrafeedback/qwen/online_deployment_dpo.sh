#!/bin/bash
# Deployment-time baseline with iterative DPO for the Qwen2.5 experiment series
#
# Usage:
#   # Qwen2.5-7B task series (default)
#   bash pipeline/Ultrafeedback/qwen/online_deployment_dpo.sh
#
#   # Qwen2.5-3B / 1.5B task series
#   MODEL_SIZE=3B bash pipeline/Ultrafeedback/qwen/online_deployment_dpo.sh
#   MODEL_SIZE=1.5B bash pipeline/Ultrafeedback/qwen/online_deployment_dpo.sh
#
# Notes:
#   - DPO recipe trains NO online reward model: preferences are labeled by the
#     oracle RM (Llama-3-OffsetBias-RM-8B), policy stays Llama-3.2-1B-Instruct.
#     This is the no-online-RM baseline against the PPO + online RM runs.
#   - MODEL_SIZE only selects the task series for checkpoint naming
#     (checkpoint_online_ultraFB_qwen2.5-{rm_size}_dpo_{strategy}).
#   - RM_STRATEGY: sampling strategy for preference pairs,
#     one of {best_quartile, best_worst, best_second, random}, default best_quartile

source "$(dirname "$0")/../../../env.sh"

# Model size selection: 1.5B, 3B, or 7B
MODEL_SIZE=${MODEL_SIZE:-"7B"}
RM_STRATEGY=${RM_STRATEGY:-"best_quartile"}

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
LOG_FILE="$LOG_DIR/online_deployment_dpo_qwen2.5-${RM_SIZE}_${TIMESTAMP}.log"

echo "============================================"
echo " Deployment DPO baseline: Qwen2.5-${MODEL_SIZE} task series"
echo " Strategy: ${RM_STRATEGY}"
echo " (no online RM; oracle RM labels preferences)"
echo "============================================"
echo "Starting deployment at $(date)" | tee -a $LOG_FILE
echo "Log file: $LOG_FILE" | tee -a $LOG_FILE

python pipeline/Ultrafeedback/qwen/online_deployment_ultrafeedback_qwen.py \
    --method dpo \
    --rm_size ${RM_SIZE} \
    --rm_strategy ${RM_STRATEGY} \
    --total_T 20 \
    --start_t 0 \
    --stop_t 20 2>&1 | tee -a $LOG_FILE

echo "Finished deployment at $(date)" | tee -a $LOG_FILE
