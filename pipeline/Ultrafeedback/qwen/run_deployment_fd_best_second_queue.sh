#!/bin/bash
# =============================================================================
# UltraFeedback FD (Finite Difference) 任务队列 - best_second 策略
# 覆盖 FD 方法 × Qwen2.5 三个尺寸 (1.5B / 3B / 7B), 共 3 个任务
#
# 用法:
#   bash pipeline/Ultrafeedback/qwen/run_deployment_fd_best_second_queue.sh
#
#   # 自定义 GPU: 在 env.sh 中设 gpu_nodes, 或命令行覆盖
#   gpu_nodes=4,5,6,7 bash pipeline/Ultrafeedback/qwen/run_deployment_fd_best_second_queue.sh
#
# 日志位置: logs/ultrafeedback/qwen/
# =============================================================================

set -e
cd "$(dirname "$0")/../../.."
source env.sh

# ======================== 配置区域 ========================
# 任务格式: "model_size:log_file"
TASKS=(
    # "1.5B:logs/ultrafeedback/qwen/1.5b-fd-best_second.txt"
    # "3B:logs/ultrafeedback/qwen/3b-fd-best_second.txt"
    "7B:logs/ultrafeedback/qwen/7b-fd-best_second.txt"
)

PIPELINE_SCRIPT="pipeline/Ultrafeedback/qwen/online_deployment_fd.sh"
RM_STRATEGY="best_second"

# 失败后是否继续执行下一个任务 (true=继续, false=停止)
SKIP_ON_FAILURE=true

# 任务间的等待时间(秒)
WAIT_BETWEEN_TASKS=2

# ======================== 执行逻辑 ========================
TOTAL=${#TASKS[@]}
SUCCESS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0
FAILED_TASKS=()

echo "=============================================="
echo "  UltraFeedback FD [best_second] 任务队列启动"
echo "  共 $TOTAL 个任务"
echo "  Pipeline:    $PIPELINE_SCRIPT"
echo "  RM_STRATEGY: $RM_STRATEGY"
echo "  gpu_nodes:   $gpu_nodes"
echo "  data_root:   $data_root"
echo "  model_root:  $model_root"
echo "  时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
echo ""

for i in "${!TASKS[@]}"; do
    TASK="${TASKS[$i]}"
    TASK_NUM=$((i + 1))

    # 解析任务参数
    IFS=':' read -r MODEL_SIZE LOG_FILE <<< "$TASK"

    echo "----------------------------------------------"
    echo "  [$TASK_NUM/$TOTAL] 开始任务"
    echo "  Method:      fd"
    echo "  Strategy:    $RM_STRATEGY"
    echo "  Model Size:  $MODEL_SIZE"
    echo "  Pipeline:    $PIPELINE_SCRIPT"
    echo "  Log File:    $LOG_FILE"
    echo "  开始时间:    $(date '+%Y-%m-%d %H:%M:%S')"
    echo "----------------------------------------------"

    # 检查 pipeline 脚本是否存在
    if [ ! -f "$PIPELINE_SCRIPT" ]; then
        echo "  ❌ Pipeline 脚本不存在: $PIPELINE_SCRIPT"
        FAIL_COUNT=$((FAIL_COUNT + 1))
        FAILED_TASKS+=("fd-best_second/$MODEL_SIZE (script missing)")
        if [ "$SKIP_ON_FAILURE" = false ]; then
            echo "  ⚠️  SKIP_ON_FAILURE=false, 停止执行后续任务"
            break
        fi
        echo "  ⏭️  跳过，继续下一个任务..."
        echo ""
        continue
    fi

    # 确保日志目录存在
    mkdir -p "$(dirname "$LOG_FILE")"

    # 记录开始时间
    START_TIME=$(date +%s)

    # 执行任务: 通过 MODEL_SIZE 和 RM_STRATEGY 环境变量选择模型和策略, 输出重定向到日志
    set +e
    rm -f "$LOG_FILE"
    MODEL_SIZE="$MODEL_SIZE" RM_STRATEGY="$RM_STRATEGY" bash "$PIPELINE_SCRIPT" >> "$LOG_FILE" 2>&1
    EXIT_CODE=$?
    set -e

    # 计算耗时
    END_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))
    MINUTES=$((DURATION / 60))
    SECONDS=$((DURATION % 60))

    # 处理结果
    if [ $EXIT_CODE -eq 0 ]; then
        echo "  ✅ 任务成功! 耗时: ${MINUTES}分${SECONDS}秒"
        SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
    else
        echo "  ❌ 任务失败! (退出码: $EXIT_CODE) 耗时: ${MINUTES}分${SECONDS}秒"
        echo "     日志尾部:"
        tail -n 5 "$LOG_FILE" 2>/dev/null | sed 's/^/       /'
        FAIL_COUNT=$((FAIL_COUNT + 1))
        FAILED_TASKS+=("fd-best_second/$MODEL_SIZE")

        if [ "$SKIP_ON_FAILURE" = false ]; then
            echo ""
            echo "  ⚠️  SKIP_ON_FAILURE=false, 停止执行后续任务"
            break
        else
            echo "  ⏭️  跳过，继续下一个任务..."
        fi
    fi

    # 任务间等待
    if [ $TASK_NUM -lt $TOTAL ]; then
        echo "  ⏳ 等待 ${WAIT_BETWEEN_TASKS} 秒后开始下一个任务..."
        sleep $WAIT_BETWEEN_TASKS
    fi
    echo ""
done

# ======================== 汇总报告 ========================
echo "=============================================="
echo "  UltraFeedback FD [best_second] 任务队列完成"
echo "  时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="
echo "  总计:   $TOTAL"
echo "  成功:   $SUCCESS_COUNT ✅"
echo "  失败:   $FAIL_COUNT "
echo "=============================================="

if [ ${#FAILED_TASKS[@]} -gt 0 ]; then
    echo "  失败的任务:"
    for T in "${FAILED_TASKS[@]}"; do
        echo "    - $T"
    done
    echo "=============================================="
fi

# 如果有失败任务，以非零退出码退出
if [ $FAIL_COUNT -gt 0 ]; then
    exit 1
fi

exit 0
