#!/bin/bash
# =============================================================================
# UltraFeedback FD (Frequent Directions) Spectral Analysis - Single Iteration
# 只运行第一个 iteration (current_t=0) 的 RM 训练，收集 spectral 数据
#
# 用法:
#   bash pipeline/Ultrafeedback/qwen/run_deployment_spectral_fd_queue.sh
#
# 日志位置: logs/ultrafeedback/qwen/
# =============================================================================

set -e
cd "$(dirname "$0")/../../.."
source env.sh

# ======================== 配置区域 ========================
# 任务格式: "model_size:log_file"
TASKS=(
    "1.5B:logs/ultrafeedback/qwen/1.5b-fd-spectral.txt"
    "3B:logs/ultrafeedback/qwen/3b-fd-spectral.txt"
    "7B:logs/ultrafeedback/qwen/7b-fd-spectral.txt"
)

PIPELINE_SCRIPT="pipeline/Ultrafeedback/qwen/online_deployment_ultrafeedback_qwen.py"

# 失败后是否继续执行下一个任务
SKIP_ON_FAILURE=true
WAIT_BETWEEN_TASKS=2

# ======================== 执行逻辑 ========================
TOTAL=${#TASKS[@]}
SUCCESS_COUNT=0
FAIL_COUNT=0
FAILED_TASKS=()

echo "=============================================="
echo "  UltraFeedback FD Spectral Analysis"
echo "  Single Iteration (current_t=0)"
echo "  共 $TOTAL 个任务"
echo "  Pipeline:    $PIPELINE_SCRIPT"
echo "  gpu_nodes:   $gpu_nodes"
echo "  时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
echo ""

for i in "${!TASKS[@]}"; do
    TASK="${TASKS[$i]}"
    TASK_NUM=$((i + 1))

    IFS=':' read -r MODEL_SIZE LOG_FILE <<< "$TASK"

    echo "----------------------------------------------"
    echo "  [$TASK_NUM/$TOTAL] 开始任务"
    echo "  Method:      fd"
    echo "  Model Size:  $MODEL_SIZE"
    echo "  Iteration:   0 (single iteration)"
    echo "  Log File:    $LOG_FILE"
    echo "----------------------------------------------"

    if [ ! -f "$PIPELINE_SCRIPT" ]; then
        echo "  ❌ Pipeline 脚本不存在: $PIPELINE_SCRIPT"
        FAIL_COUNT=$((FAIL_COUNT + 1))
        FAILED_TASKS+=("fd/$MODEL_SIZE (script missing)")
        if [ "$SKIP_ON_FAILURE" = false ]; then
            break
        fi
        echo "  ⏭️  跳过，继续下一个任务..."
        echo ""
        continue
    fi

    mkdir -p "$(dirname "$LOG_FILE")"
    START_TIME=$(date +%s)

    set +e
    rm -f "$LOG_FILE"

    # 运行 pipeline，只运行第一个 iteration (start_t=0, stop_t=1)
    MODEL_SIZE="$MODEL_SIZE" python "$PIPELINE_SCRIPT" \
        --rm_type fd \
        --rm_size "${MODEL_SIZE,,}" \
        --start_t 0 \
        --stop_t 1 \
        >> "$LOG_FILE" 2>&1

    EXIT_CODE=$?
    set -e

    END_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))
    MINUTES=$((DURATION / 60))
    SECONDS=$((DURATION % 60))

    if [ $EXIT_CODE -eq 0 ]; then
        echo "  ✅ 任务成功! 耗时: ${MINUTES}分${SECONDS}秒"
        SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
    else
        echo "  ❌ 任务失败! (退出码: $EXIT_CODE) 耗时: ${MINUTES}分${SECONDS}秒"
        echo "     日志尾部:"
        tail -n 5 "$LOG_FILE" 2>/dev/null | sed 's/^/       /'
        FAIL_COUNT=$((FAIL_COUNT + 1))
        FAILED_TASKS+=("fd/$MODEL_SIZE")

        if [ "$SKIP_ON_FAILURE" = false ]; then
            break
        else
            echo "  ⏭️  跳过，继续下一个任务..."
        fi
    fi

    if [ $TASK_NUM -lt $TOTAL ]; then
        echo "  ⏳ 等待 ${WAIT_BETWEEN_TASKS} 秒后开始下一个任务..."
        sleep $WAIT_BETWEEN_TASKS
    fi
    echo ""
done

echo "=============================================="
echo "  UltraFeedback FD Spectral Analysis 完成"
echo "  时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
echo "  总计:   $TOTAL"
echo "  成功:   $SUCCESS_COUNT ✅"
echo "  失败:   $FAIL_COUNT ❌"
echo "=============================================="

if [ ${#FAILED_TASKS[@]} -gt 0 ]; then
    echo "  失败的任务:"
    for T in "${FAILED_TASKS[@]}"; do
        echo "    - $T"
    done
    echo "=============================================="
fi

if [ $FAIL_COUNT -gt 0 ]; then
    exit 1
fi

exit 0
