#!/bin/bash
# Deployment-time adaptation with HVP (论文Section 5.3) for Llama reward model
# 参数设置依据论文Appendix G.1
#
# Usage:
#   # Llama-3.2-3B (default)
#   bash pipeline/Ultrafeedback/llama/online_deployment_hvp.sh
#   MODEL_SIZE=3B bash pipeline/Ultrafeedback/llama/online_deployment_hvp.sh
#
#   # Llama-3.2-1B
#   MODEL_SIZE=1B bash pipeline/Ultrafeedback/llama/online_deployment_hvp.sh
#
# Variants (via environment variables):
#   MODEL_SIZE: Llama RM size, one of {1B, 3B}, default 3B
#   HVP_VARIANT: HVP variant, one of {hvp, hvp_always_cg, hvp_no_mix}, default hvp
#     hvp         : legacy (damping-based gradient mixing, damping schedule may disable CG)
#     hvp_always_cg: CG always used (bypass damping schedule), legacy mixing
#     hvp_no_mix  : CG always used, NO gradient mixing (pure CG output), matrix damping=0.8

source "$(dirname "$0")/../../../env.sh"

# Model size selection: 1B or 3B
MODEL_SIZE=${MODEL_SIZE:-"3B"}

# HVP variant selection (opt-in, default: hvp = legacy behavior)
HVP_VARIANT=${HVP_VARIANT:-hvp}
case "$HVP_VARIANT" in
    hvp|hvp_always_cg|hvp_no_mix) ;;
    *)
        echo "Error: HVP_VARIANT must be one of {hvp, hvp_always_cg, hvp_no_mix}, got '${HVP_VARIANT}'"
        exit 1
        ;;
esac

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
LOG_FILE="$LOG_DIR/online_deployment_${HVP_VARIANT}_llama-${RM_SIZE}_${TIMESTAMP}.log"

echo "============================================"
echo " Deployment ${HVP_VARIANT}: Llama-${MODEL_SIZE} Reward Model"
echo "============================================"
echo "Starting deployment at $(date)" | tee -a $LOG_FILE
echo "Log file: $LOG_FILE" | tee -a $LOG_FILE

python pipeline/Ultrafeedback/llama/online_deployment_ultrafeedback_llama.py \
    --wandb_key "${wandb_key}" \
    --method ppo \
    --rm_type "${HVP_VARIANT}" \
    --rm_size ${RM_SIZE} \
    --rm_strategy best_quartile \
    --total_T 20 \
    --start_t 0 \
    --stop_t 20 2>&1 | tee -a $LOG_FILE

echo "Finished deployment at $(date)" | tee -a $LOG_FILE
