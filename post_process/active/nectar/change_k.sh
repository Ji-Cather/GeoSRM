#!/bin/bash
# =============================================================================
#  Nectar Active — K 值对比图绘制
#  指标:
#    1. eval/acc_mean         —— 折线图 (line chart)
#    2. train/time_algo_total —— 柱状图 (bar chart, step 平均)
#  按 K 的不同取值进行对比
# =============================================================================

set -e
# cd "$(dirname "$0")/../../.."

# ======================== 配置区域 ========================
# W&B entity 从环境变量读取，避免在仓库中硬编码账号。
: "${WANDB_ENTITY:?Set WANDB_ENTITY before running this script}"
: "${WANDB_CHANGE_K_RUN_IDS:?Set WANDB_CHANGE_K_RUN_IDS to three comma-separated run IDs}"
PROJECT_PATH="${WANDB_ENTITY}/openrlhf_RM_nectar_qwen2.5-7b-instruct_active"

# 输出目录
OUTPUT_DIR="figures_active/nectar"
# =============================================================================

mkdir -p "${OUTPUT_DIR}"

# ======================== Python 绘图 ========================
python3 - "${PROJECT_PATH}" "${OUTPUT_DIR}" "${WANDB_CHANGE_K_RUN_IDS}" <<'PYTHON_SCRIPT'
import sys
import wandb
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

PROJECT_PATH = sys.argv[1]
OUTPUT_DIR   = sys.argv[2]

# 三个 run ID 由环境变量传入，避免在仓库中保存实验标识。
RUN_IDS = [run_id.strip() for run_id in sys.argv[3].split(",") if run_id.strip()]
if len(RUN_IDS) != 3:
    raise ValueError("WANDB_CHANGE_K_RUN_IDS must contain exactly three comma-separated run IDs")

# --- 颜色方案 (3 条线/柱) ---
COLORS = ["#EA8379", "#7DAEE0", "#B395BD"]
MARKERS = ["o", "s", "^"]

# ======================== 数据获取 ========================
def fetch_wandb_data(run_id, project_path):
    """从 wandb 获取 run 的 history 和 config"""
    api = wandb.Api()
    run_path = f"{project_path}/{run_id}"
    try:
        print(f"获取: {run_path}")
        run = api.run(run_path)
        history = list(run.scan_history())
        df = pd.DataFrame(history)

        # 读取 K 值: 优先从 config 读取 K_max, 其次 K, 否则用 run.name
        config = run.config
        k_val = config.get("K_max", config.get("K", None))
        run_name = run.name or run_id

        print(f"  成功: {len(history)} 条记录, K={k_val}, name={run_name}")
        return df, k_val, run_name
    except Exception as e:
        print(f"  获取失败: {e}")
        return None, None, run_id


def filter_valid(data):
    """过滤 NaN 和 None"""
    return [(i, v) for i, v in enumerate(data)
            if v is not None and not (isinstance(v, float) and np.isnan(v))]


# ======================== 主流程 ========================
def main():
    # 1. 获取所有 run 数据
    all_data = {}   # run_id -> DataFrame
    k_values = {}   # run_id -> K value (int or str)
    run_names = {}  # run_id -> display name

    for run_id in RUN_IDS:
        df, k_val, name = fetch_wandb_data(run_id, PROJECT_PATH)
        if df is not None:
            all_data[run_id] = df
            # K 值: 如果 config 里有就用, 否则用 run_id 作为标签
            k_values[run_id] = k_val if k_val is not None else name
            run_names[run_id] = f"K={k_val}" if k_val is not None else name

    if not all_data:
        print("错误: 无法从 wandb 获取任何 run 数据")
        sys.exit(1)

    # 按 K 值排序, 使图例有序
    sorted_runs = sorted(all_data.keys(),
                         key=lambda r: (int(k_values[r]) if isinstance(k_values[r], (int, float)) else k_values[r]))

    print(f"\n可用 runs: {[(run_names[r], k_values[r]) for r in sorted_runs]}")

    # ======================================
    # 2. eval/acc_mean —— 折线图 (Line Chart)
    # ======================================
    fig, ax = plt.subplots(figsize=(10, 6))

    has_eval = False
    for idx, run_id in enumerate(sorted_runs):
        df = all_data[run_id]
        if "eval/acc_mean" not in df.columns:
            print(f"  警告: {run_id} 缺少 eval/acc_mean")
            continue
        acc = df["eval/acc_mean"].tolist()
        valid = filter_valid(acc)
        if not valid:
            continue
        has_eval = True
        steps, values = zip(*valid)
        label = run_names[run_id]
        ax.plot(steps, values,
                label=label,
                color=COLORS[idx % len(COLORS)],
                marker=MARKERS[idx % len(MARKERS)],
                markersize=8,
                linewidth=3,
                alpha=0.9)

    if has_eval:
        ax.set_xlabel("Step", fontsize=15)
        ax.set_ylabel("Eval Accuracy Mean", fontsize=15)
        ax.legend(fontsize=15, loc="lower right")
        ax.tick_params(labelsize=13)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        ax.text(0.5, 0.5, "No eval/acc_mean data available",
                ha="center", va="center", transform=ax.transAxes, fontsize=14)

    plt.tight_layout()
    eval_path = os.path.join(OUTPUT_DIR, "change_k_eval_acc_mean.pdf")
    plt.savefig(eval_path, dpi=200, bbox_inches="tight")
    print(f"\n保存: {eval_path}")
    plt.close()

    # ==================================================
    # 3. train/time_algo_total —— 柱状图 (Bar Chart, step 平均)
    # ==================================================
    fig, ax = plt.subplots(figsize=(9, 6))

    bar_labels = []
    bar_values = []
    bar_colors = []

    for idx, run_id in enumerate(sorted_runs):
        df = all_data[run_id]
        if "train/time_algo_total" not in df.columns:
            print(f"  警告: {run_id} 缺少 train/time_algo_total")
            continue
        time_vals = df["train/time_algo_total"].dropna()
        if time_vals.empty:
            continue
        mean_time = time_vals.mean()
        bar_labels.append(run_names[run_id])
        bar_values.append(mean_time)
        bar_colors.append(COLORS[idx % len(COLORS)])
        print(f"  {run_names[run_id]}: mean(time_algo_total) = {mean_time:.3f}s  (n={len(time_vals)} steps)")

    if bar_values:
        bars = ax.bar(bar_labels, bar_values, color=bar_colors, alpha=0.8, edgecolor="black", linewidth=0.5)
        # 在柱子上方标注数值
        for bar, val in zip(bars, bar_values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(bar_values) * 0.01,
                    f"{val:.2f}s", ha="center", va="bottom", fontsize=15, fontweight="bold")

        ax.set_ylabel("Mean Time Algo Total (s)", fontsize=15)
        ax.tick_params(labelsize=13)
        ax.grid(True, alpha=0.3, axis="y", linestyle="--")
    else:
        ax.text(0.5, 0.5, "No train/time_algo_total data available",
                ha="center", va="center", transform=ax.transAxes, fontsize=14)

    plt.tight_layout()
    time_path = os.path.join(OUTPUT_DIR, "change_k_time_algo_total.pdf")
    plt.savefig(time_path, dpi=200, bbox_inches="tight")
    print(f"保存: {time_path}")
    plt.close()

    print(f"\n完成! 输出目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
PYTHON_SCRIPT

echo ""
echo "============================================"
echo " 绘图完成"
echo " 输出目录: ${OUTPUT_DIR}"
echo "   - change_k_eval_acc_mean.pdf   (eval/acc_mean 折线图)"
echo "   - change_k_time_algo_total.pdf (train/time_algo_total 柱状图)"
echo "============================================"
