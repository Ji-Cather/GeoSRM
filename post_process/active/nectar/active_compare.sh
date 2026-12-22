#!/bin/bash
# 绘制 3方法×3模型size 对比图
# eval/acc_mean (折线图) + train/time_algo_total (柱状图, step平均)

set -e
# cd "$(dirname "$0")"

python3 post_process/active/nectar/plot_3x3_comparison.py
