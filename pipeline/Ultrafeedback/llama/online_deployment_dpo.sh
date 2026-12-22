#!/bin/bash
# Deployment-time baseline with iterative DPO for the Llama experiment series
#
# Usage:
#   # Llama-3.2-3B (default) / 1B
#   bash pipeline/Ultrafeedback/llama/online_deployment_dpo.sh
#   MODEL_SIZE=3B bash pipeline/Ultrafeedback/llama/online_deployment_dpo.sh
#   MODEL_SIZE=1B bash pipeline/Ultrafeedback/llama/online_deployment_dpo.sh
#
# Notes:
#   - DPO recipe trains NO online reward model: preferences are labeled by the
#     oracle RM, policy stays as the corresponding Llama SFT checkpoint.
#     This is the no-online-RM baseline against the PPO + online RM runs.
#   - MODEL_SIZE only selects the task series for checkpoint naming
#     (checkpoint_online_ultraFB_llama_{rm_size}_dpo_{strategy}).
#   - RM_STRATEGY: sampling strategy for preference pairs,
#     one of {best_quartile, best_worst, best_second, random}, default best_quartile

source "$(dirname "$0")/../../../env.sh"

# Model size selection: 1B or 3B
MODEL_SIZE=${MODEL_SIZE:-"3B"}
RM_STRATEGY=${RM_STRATEGY:-"best_quartile"}

# Map MODEL_SIZE to rm_size (lowercase) for the python script
case ${MODEL_SIZE} in
    1B) RM_SIZE="1b" ;;
    3B) RM_SIZE="3b" ;;
    *)
        echo "Error: MODEL_SIZE must be one of {1B, 3B}, got '${MODEL_SIZE}'"
        exit 1
        ;;
esac

LOG_DIR="./logs/ultrafeedback/llama"
mkdir -p $LOG_DIR
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/online_deployment_dpo_llama-${RM_SIZE}_${TIMESTAMP}.log"

echo "============================================"
echo " Deployment DPO baseline: Llama-${MODEL_SIZE} task series"
echo " Strategy: ${RM_STRATEGY}"
echo " (no online RM; oracle RM labels preferences)"
echo "============================================"
echo "Starting deployment at $(date)" | tee -a $LOG_FILE
echo "Log file: $LOG_FILE" | tee -a $LOG_FILE

python pipeline/Ultrafeedback/llama/online_deployment_ultrafeedback_llama.py \
    --wandb_key "${wandb_key}" \
    --method dpo \
    --rm_size ${RM_SIZE} \
    --rm_strategy ${RM_STRATEGY} \
    --total_T 20 \
    --start_t 0 \
    --stop_t 20 2>&1 | tee -a $LOG_FILE

echo "Finished deployment at $(date)" | tee -a $LOG_FILE
