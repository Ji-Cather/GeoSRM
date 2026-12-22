#!/bin/bash
# =============================================================================
# FD Approximation Error Queue - Compare FD sketch quality across model sizes
# (Task 2 diagnostic: measure how well the FD sketch S^T S ≈ H_cum)
#
# This script runs 3 experiments comparing:
#   - Qwen2.5-1.5B (sketch_size=384)
#   - Qwen2.5-3B   (sketch_size=512)
#   - Qwen2.5-7B   (sketch_size=896)
#
# Metrics recorded (per training step at t=0):
#   - E_rel_fro     : Relative Frobenius norm error  ‖S^T S - H_cum‖_F / ‖H_true‖_F
#   - E_sol         : Solution vector error            ‖x_fd - x_true‖ / ‖x_true‖
#   - cosine_sim    : Cosine similarity between FD and true solutions
#   - trace_ratio   : tr(S^T S) / tr(H_cum + λI)
#   - fd_residual   : FD solve residual  ‖g - H_fd · x_fd‖
#
# Usage:
#   bash pipeline/Ultrafeedback/qwen/run_deployment_fd_approx_error_queue.sh
#
#   # Custom GPU (set in env.sh or override)
#   gpu_nodes=4,5,6,7 bash pipeline/Ultrafeedback/qwen/run_deployment_fd_approx_error_queue.sh
#
# Logs: logs/ultrafeedback/qwen/approx_error/
# =============================================================================

set -e
cd "$(dirname "$0")/../../.."
source env.sh

# ======================== 配置区域 ========================
# Task format: "model_size:log_file"
TASKS=(
    # "1.5B:logs/ultrafeedback/qwen/approx_error/1.5b-fd-approx-error.txt"
    # "3B:logs/ultrafeedback/qwen/approx_error/3b-fd-approx-error.txt"
    "7B:logs/ultrafeedback/qwen/approx_error/7b-fd-approx-error.txt"
)

PIPELINE_SCRIPT="pipeline/Ultrafeedback/qwen/online_deployment_fd_record_approx.sh"

# Whether to continue on failure (true=continue, false=stop)
SKIP_ON_FAILURE=true

# Wait time between tasks (seconds)
WAIT_BETWEEN_TASKS=2

# ======================== 执行逻辑 ========================
TOTAL=${#TASKS[@]}
SUCCESS_COUNT=0
FAIL_COUNT=0
SKIPPED_COUNT=0
FAILED_TASKS=()

echo "=============================================="
echo "  FD Approx Error Queue - Qwen2.5"
echo "  Comparing 3 model sizes (sketch sizes)"
echo "  Total tasks: $TOTAL"
echo "  Pipeline:    $PIPELINE_SCRIPT"
echo "  gpu_nodes:   $gpu_nodes"
echo "  data_root:   $data_root"
echo "  model_root:  $model_root"
echo "  Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
echo ""

for i in "${!TASKS[@]}"; do
    TASK="${TASKS[$i]}"
    TASK_NUM=$((i + 1))

    # Parse task parameters
    IFS=':' read -r MODEL_SIZE LOG_FILE <<< "$TASK"

    echo "----------------------------------------------"
    echo "  [$TASK_NUM/$TOTAL] Starting task"
    echo "  Model:       Qwen2.5-${MODEL_SIZE}"
    echo "  Pipeline:    $PIPELINE_SCRIPT"
    echo "  Log File:    $LOG_FILE"
    echo "  Start Time:  $(date '+%Y-%m-%d %H:%M:%S')"
    echo "----------------------------------------------"

    # Check if pipeline script exists
    if [ ! -f "$PIPELINE_SCRIPT" ]; then
        echo "  ❌ Pipeline script not found: $PIPELINE_SCRIPT"
        FAIL_COUNT=$((FAIL_COUNT + 1))
        FAILED_TASKS+=("fd/$MODEL_SIZE (script missing)")
        if [ "$SKIP_ON_FAILURE" = false ]; then
            echo "  ⚠️  SKIP_ON_FAILURE=false, stopping execution"
            break
        fi
        echo "  ⏭️  Skipping to next task..."
        echo ""
        continue
    fi

    # Ensure log directory exists
    mkdir -p "$(dirname "$LOG_FILE")"

    # Record start time
    START_TIME=$(date +%s)

    # Execute task: pass model size via env var
    # STOP_T=5: record metrics for 5 iterations of RM training
    set +e
    rm -f "$LOG_FILE"
    MODEL_SIZE="$MODEL_SIZE" STOP_T=5 bash "$PIPELINE_SCRIPT" >> "$LOG_FILE" 2>&1
    EXIT_CODE=$?
    set -e

    # Calculate duration
    END_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))
    MINUTES=$((DURATION / 60))
    SECONDS=$((DURATION % 60))

    # Handle result
    if [ $EXIT_CODE -eq 0 ]; then
        echo "  ✅ Task succeeded! Duration: ${MINUTES}m${SECONDS}s"
        SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
    else
        echo "  ❌ Task failed! (exit code: $EXIT_CODE) Duration: ${MINUTES}m${SECONDS}s"
        echo "     Log tail:"
        tail -n 5 "$LOG_FILE" 2>/dev/null | sed 's/^/       /'
        FAIL_COUNT=$((FAIL_COUNT + 1))
        FAILED_TASKS+=("fd/$MODEL_SIZE")

        if [ "$SKIP_ON_FAILURE" = false ]; then
            echo ""
            echo "  ⚠️  SKIP_ON_FAILURE=false, stopping execution"
            break
        else
            echo "  ⏭️  Skipping to next task..."
        fi
    fi

    # Wait between tasks
    if [ $TASK_NUM -lt $TOTAL ]; then
        echo "  ⏳ Waiting ${WAIT_BETWEEN_TASKS}s before next task..."
        sleep $WAIT_BETWEEN_TASKS
    fi
    echo ""
done

# ======================== 汇总报告 ========================
echo "=============================================="
echo "  FD Approx Error Queue Complete"
echo "  Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
echo "  Total:   $TOTAL"
echo "  Success: $SUCCESS_COUNT ✅"
echo "  Failed:  $FAIL_COUNT ❌"
echo "=============================================="

if [ ${#FAILED_TASKS[@]} -gt 0 ]; then
    echo "  Failed tasks:"
    for T in "${FAILED_TASKS[@]}"; do
        echo "    - $T"
    done
    echo "=============================================="
fi

echo ""
echo "Metrics recorded (in wandb under train/):"
echo "  - E_rel_fro:      Relative Frobenius norm error (primary)"
echo "  - E_sol:          Solution vector error"
echo "  - cosine_sim:     Cosine similarity (FD vs true solution)"
echo "  - trace_ratio:    tr(S^T S) / tr(H_cum + λI)"
echo "  - fd_residual:    FD solve residual norm"
echo ""
echo "Check wandb project: online_openrlhf_RM_ultraFB_fd"
echo "Run names: train_reward_model_fd_d{sketch_size}"
echo "=============================================="

# Exit with error code if any tasks failed
if [ $FAIL_COUNT -gt 0 ]; then
    exit 1
fi

exit 0
