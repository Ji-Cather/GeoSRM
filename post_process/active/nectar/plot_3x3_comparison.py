import wandb
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from itertools import product

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42

# ============== 配置 ==============
OUTPUT_DIR = "figures_active/nectar"
os.makedirs(OUTPUT_DIR, exist_ok=True)
WANDB_ENTITY = os.environ.get("WANDB_ENTITY")
if not WANDB_ENTITY:
    raise RuntimeError("Set WANDB_ENTITY before running this script")


def required_run_id(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Set {name} before running this script")
    return value

# 3 方法 × 3 模型 size，共 9 条 run
# 每个 size 对应一个独立的 wandb project
RUNS = {
    # method -> { size -> (project, run_id) }
    "maupo": {
        "1.5b": ("openrlhf_RM_nectar_qwen2.5-1.5b-instruct_active", required_run_id("WANDB_RUN_MAUPO_1_5B")),
        "3b":   ("openrlhf_RM_nectar_qwen2.5-3b-instruct_active",   required_run_id("WANDB_RUN_MAUPO_3B")),
        "7b":   ("openrlhf_RM_nectar_qwen2.5-7b-instruct_active",   required_run_id("WANDB_RUN_MAUPO_7B")),
    },
    "uniform": {
        "1.5b": ("openrlhf_RM_nectar_qwen2.5-1.5b-instruct_active", required_run_id("WANDB_RUN_UNIFORM_1_5B")),
        "3b":   ("openrlhf_RM_nectar_qwen2.5-3b-instruct_active",   required_run_id("WANDB_RUN_UNIFORM_3B")),
        "7b":   ("openrlhf_RM_nectar_qwen2.5-7b-instruct_active",   required_run_id("WANDB_RUN_UNIFORM_7B")),
    },
    "fd": {
        "1.5b": ("openrlhf_RM_nectar_qwen2.5-1.5b-instruct_active", required_run_id("WANDB_RUN_FD_1_5B")),
        "3b":   ("openrlhf_RM_nectar_qwen2.5-3b-instruct_active",   required_run_id("WANDB_RUN_FD_3B")),
        "7b":   ("openrlhf_RM_nectar_qwen2.5-7b-instruct_active",   required_run_id("WANDB_RUN_FD_7B")),
    },
}

METHODS = ["maupo", "uniform", "fd"]
SIZES   = ["1.5b", "3b", "7b"]

# 显示名称
METHOD_NAMES = {"maupo": "Maupo", "uniform": "Uniform", "fd": "FD"}
SIZE_NAMES   = {"1.5b": "1.5B", "3b": "3B", "7b": "7B"}

# 颜色 (方法) — 色盲友好
METHOD_COLORS = {
    "maupo":   "#299D8F",
    "uniform": "#E9C46A",
    "fd":      "#D87659",
}

# 线型 / 标记 (模型 size)
SIZE_LINESTYLES = {"1.5b": "-",  "3b": "--", "7b": "-."}
SIZE_MARKERS    = {"1.5b": "o", "3b": "s",  "7b": "^"}


# ============== 数据加载 ==============
def fetch_run_data(project, run_id):
    """从 wandb 拉取单条 run 的 eval/acc_mean 和 train/time_algo_total"""
    api = wandb.Api()
    run_path = f"{WANDB_ENTITY}/{project}/{run_id}"
    print(f"  获取: {run_path}")
    run = api.run(run_path)
    history = list(run.scan_history())
    print(f"    {len(history)} 条记录")

    result = {"eval_acc_mean": {"steps": [], "values": []},
              "time_algo_total": {"steps": [], "values": []}}

    for row in history:
        step = row.get("_step")
        if step is None:
            continue

        acc = row.get("eval/acc_mean")
        if acc is not None and not (isinstance(acc, float) and np.isnan(acc)):
            result["eval_acc_mean"]["steps"].append(step)
            result["eval_acc_mean"]["values"].append(float(acc))

        t = row.get("train/time_algo_total")
        if t is not None and not (isinstance(t, float) and np.isnan(t)):
            result["time_algo_total"]["steps"].append(step)
            result["time_algo_total"]["values"].append(float(t))

    return result


def load_all_data():
    """拉取全部 9 条 run"""
    data = {}
    for method, size in product(METHODS, SIZES):
        project, run_id = RUNS[method][size]
        print(f"[{METHOD_NAMES[method]}-{SIZE_NAMES[size]}]")
        data[(method, size)] = fetch_run_data(project, run_id)
    return data


# ============== 绘图 ==============
def plot_eval_acc_mean(data):
    """eval/acc_mean 折线图 — 1×3 子图并排 (每列一个 model size, 每子图 3 条线: 3 methods)
    三子图共享 y 轴"""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), sharey=True)

    # 三个 size 各占一列
    for ax, size in zip(axes, SIZES):
        for method in METHODS:
            d = data[(method, size)]
            steps  = d["eval_acc_mean"]["steps"]
            values = d["eval_acc_mean"]["values"]
            if not steps:
                print(f"  跳过 {METHOD_NAMES[method]}-{SIZE_NAMES[size]}: 无 eval/acc_mean 数据")
                continue
            ax.plot(
                steps, values,
                label=METHOD_NAMES[method],
                color=METHOD_COLORS[method],
                linewidth=3,
                marker=SIZE_MARKERS[size],
                markersize=9,
                alpha=0.9,
            )

        ax.set_xlabel("Step", fontsize=15)
        ax.set_title(f"{SIZE_NAMES[size]}", fontsize=18, fontweight="bold")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.tick_params(labelsize=13)

    # Legend at bottom center of the whole figure
    handles, labels = axes[0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(unique.values(), unique.keys(), fontsize=15, loc="lower center",
               bbox_to_anchor=(0.5, -0.07), ncol=len(unique))

    # 只有最左侧子图保留 y 轴 label (因为 sharey=True)
    axes[0].set_ylabel("Eval Accuracy (Mean)", fontsize=16)
    # sharey=True 会让右侧子图隐藏 y tick label, 显式调大字号
    for ax in axes:
        for label in ax.get_yticklabels():
            label.set_fontsize(13)

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "eval_acc_mean_3x3.pdf")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"已保存: {out_path}")
    plt.close()


def plot_time_algo_total(data):
    """train/time_algo_total 柱状图 — step 平均, 按 size 分组, 每组 3 根柱 (方法)"""
    fig, ax = plt.subplots(figsize=(10, 6))

    # 计算每个 (method, size) 的平均值
    avg_times = {}
    for method, size in product(METHODS, SIZES):
        vals = data[(method, size)]["time_algo_total"]["values"]
        avg_times[(method, size)] = np.mean(vals) if vals else 0.0

    # 分组柱状图: x = model size, 每组 3 根柱 (methods)
    x = np.arange(len(SIZES))
    bar_width = 0.22
    offsets = [-bar_width, 0, bar_width]

    for i, method in enumerate(METHODS):
        bar_vals = [avg_times[(method, size)] for size in SIZES]
        bars = ax.bar(
            x + offsets[i],
            bar_vals,
            width=bar_width,
            label=METHOD_NAMES[method],
            color=METHOD_COLORS[method],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.8,
        )
        # 柱顶标注数值
        for bar, val in zip(bars, bar_vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}s",
                ha="center",
                va="bottom",
                fontsize=13,
                color=METHOD_COLORS[method],
                fontweight="bold",
            )

    # ax.set_xlabel("Model Size", fontsize=13)
    ax.set_ylabel("Avg Time per Step (s)", fontsize=13)
    # ax.set_title("train/time_algo_total — Step Average (3 Methods × 3 Model Sizes)",
    #              fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([SIZE_NAMES[s] for s in SIZES],  fontsize=15, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    ax.tick_params(labelsize=13)
    ax.legend(loc="upper left", fontsize=15, framealpha=0.9, edgecolor="#cccccc")

    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "time_algo_total_3x3.pdf")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"已保存: {out_path}")
    plt.close()


def plot_eval_acc_mean_per_size(data):
    """按 model size 分组，每个 size 一张 eval/acc_mean 折线图 (3 条线: 3 methods)"""
    for size in SIZES:
        fig, ax = plt.subplots(figsize=(8, 5))
        for method in METHODS:
            d = data[(method, size)]
            steps  = d["eval_acc_mean"]["steps"]
            values = d["eval_acc_mean"]["values"]
            if not steps:
                print(f"  跳过 {METHOD_NAMES[method]}-{SIZE_NAMES[size]}: 无 eval/acc_mean 数据")
                continue
            ax.plot(
                steps, values,
                label=METHOD_NAMES[method],
                color=METHOD_COLORS[method],
                linewidth=2.5,
                marker=SIZE_MARKERS[size],
                markersize=7,
                alpha=0.9,
            )
        ax.set_xlabel("Step", fontsize=13)
        ax.set_ylabel("Eval Accuracy (Mean)", fontsize=13)
        ax.set_title(f"eval/acc_mean — {SIZE_NAMES[size]} Model", fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.tick_params(labelsize=11)
        ax.legend(fontsize=11, framealpha=0.9, edgecolor="#cccccc")
        plt.tight_layout()
        out_path = os.path.join(OUTPUT_DIR, f"eval_acc_mean_{size}.pdf")
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"已保存: {out_path}")
        plt.close()


def plot_time_algo_total_per_size(data):
    """按 model size 分组，每个 size 一张 train/time_algo_total 柱状图 (3 根柱: 3 methods)"""
    for size in SIZES:
        fig, ax = plt.subplots(figsize=(6, 5))
        methods_for_plot = []
        bar_vals_for_plot = []
        colors_for_plot = []
        for method in METHODS:
            vals = data[(method, size)]["time_algo_total"]["values"]
            avg = np.mean(vals) if vals else 0.0
            methods_for_plot.append(METHOD_NAMES[method])
            bar_vals_for_plot.append(avg)
            colors_for_plot.append(METHOD_COLORS[method])

        bars = ax.bar(
            np.arange(len(methods_for_plot)),
            bar_vals_for_plot,
            width=0.5,
            color=colors_for_plot,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, val in zip(bars, bar_vals_for_plot):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}s",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax.set_xlabel("Method", fontsize=13)
        ax.set_ylabel("Avg Time per Step (s)", fontsize=13)
        ax.set_title(f"train/time_algo_total — {SIZE_NAMES[size]} Model", fontsize=14, fontweight="bold")
        ax.set_xticks(np.arange(len(methods_for_plot)))
        ax.set_xticklabels(methods_for_plot, fontsize=12)
        ax.grid(True, axis="y", alpha=0.3, linestyle="--")
        ax.tick_params(labelsize=11)
        plt.tight_layout()
        out_path = os.path.join(OUTPUT_DIR, f"time_algo_total_{size}.pdf")
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"已保存: {out_path}")
        plt.close()


# ============== main ==============
def main():
    print("=" * 60)
    print("3 方法 × 3 模型 size 对比图绘制 (Nectar)")
    print("=" * 60)

    data = load_all_data()
    print(f"已加载 {len(data)} 组数据\n")

    # --- eval/acc_mean 摘要 ---
    print("--- eval/acc_mean 摘要 ---")
    for method in METHODS:
        for size in SIZES:
            vals = data[(method, size)]["eval_acc_mean"]["values"]
            if vals:
                print(f"  {METHOD_NAMES[method]:>8s}-{SIZE_NAMES[size]:>3s}: "
                      f"{vals[0]:.4f} → {vals[-1]:.4f}  ({len(vals)} pts)")
            else:
                print(f"  {METHOD_NAMES[method]:>8s}-{SIZE_NAMES[size]:>3s}: 无数据")

    # --- time_algo_total 摘要 ---
    print("\n--- time_algo_total 摘要 (step 平均) ---")
    for method in METHODS:
        for size in SIZES:
            vals = data[(method, size)]["time_algo_total"]["values"]
            if vals:
                print(f"  {METHOD_NAMES[method]:>8s}-{SIZE_NAMES[size]:>3s}: "
                      f"avg={np.mean(vals):.4f}s  ({len(vals)} pts)")
            else:
                print(f"  {METHOD_NAMES[method]:>8s}-{SIZE_NAMES[size]:>3s}: 无数据")

    print("\n" + "=" * 60)
    print("绘制对比图...")
    print("=" * 60)

    # 9 条线合在一起的大图
    print("\n--- 9 线合图 ---")
    plot_eval_acc_mean(data)
    plot_time_algo_total(data)

    # 按 model size 分组的 6 张图
    print("\n--- 按 model size 分组 ---")
    plot_eval_acc_mean_per_size(data)
    plot_time_algo_total_per_size(data)

    print(f"\n所有图绘制完成！输出目录: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
