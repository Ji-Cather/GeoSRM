#!/bin/bash
# Deployment-time adaptation with FD (Finite Difference) for Llama reward model
#
# Usage:
#   # Llama-3.2-3B (default)
#   bash pipeline/Ultrafeedback/llama/online_deployment_fd.sh
#   MODEL_SIZE=3B bash pipeline/Ultrafeedback/llama/online_deployment_fd.sh
#
#   # Llama-3.2-1B
#   MODEL_SIZE=1B bash pipeline/Ultrafeedback/llama/online_deployment_fd.sh
#
# Variants (via environment variables):
#   MODEL_SIZE: Llama RM size, one of {1B, 3B}, default 3B
#     Sketch size (m) is set automatically by python script

source "$(dirname "$0")/../../../env.sh"

# Model size selection: 1B or 3B
MODEL_SIZE=${MODEL_SIZE:-"3B"}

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
LOG_FILE="$LOG_DIR/online_deployment_fd_llama-${RM_SIZE}_${TIMESTAMP}.log"

echo "============================================"
echo " Deployment FD: Llama-${MODEL_SIZE} Reward Model"
echo " Sketch size will be auto-selected by python"
echo "============================================"
echo "Starting deployment at $(date)" | tee -a $LOG_FILE
echo "Log file: $LOG_FILE" | tee -a $LOG_FILE

python pipeline/Ultrafeedback/llama/online_deployment_ultrafeedback_llama.py \
    --wandb_key "${wandb_key}" \
    --method ppo \
    --rm_type fd \
    --rm_size ${RM_SIZE} \
    --rm_strategy best_quartile \
    --total_T 20 \
    --start_t 0 \
    --stop_t 20 2>&1 | tee -a $LOG_FILE

echo "Finished deployment at $(date)" | tee -a $LOG_FILE
