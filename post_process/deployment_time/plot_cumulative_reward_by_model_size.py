#!/usr/bin/env python3
"""
FD vs HVP average cumulative reward comparison across three model sizes.

One figure: 1 row × 3 cols (one subplot per model size: 1.5B, 3B, 7B).
Each subplot has 2 lines: FD (teal) and HVP (steel blue).
Lines show cumulative average reward over 20 iterations.
Style matches figures_active/nectar/eval_acc_mean_3x3.pdf.

Data layout (per method × model size):
  checkpoint_online_ultraFB_qwen2.5_{model_size}_ppo_{rm_type}_best_quartile/
      llama3.2-1b-ppo_current_t={t}_output_PPO_dataset.json   (t = 0..19, JSONL)

Usage:
  python post_process/deployment_time/plot_cumulative_reward_by_model_size.py
"""

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Paths & config
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
CKPT_ROOT = ROOT
FIG_DIR = ROOT / "figures_online_deployment" / "method_comparison"

MODEL_SIZES = ["1.5b", "3b", "7b"]
SIZE_DISPLAY = {"1.5b": "1.5B", "3b": "3B", "7b": "7B"}

# Methods: FD and HVP only (no Newton)
METHODS = {
    "fd": {
        "rm_type": "fd",
        "display": "GeoSRM-D",
        "color": "#48C0AA",   # teal (matches win_rate plots)
        "marker": "o",
    },
    "hvp": {
        "rm_type": "hvp",
        "display": "OMD-HVP",
        "color": "#456990",   # steel blue (matches win_rate plots)
        "marker": "D",
    },
}

STRATEGY = "best_quartile"
TOTAL_T = 20
SCORE_SCALE = "half"  # 0.5 * (chosen + rejected)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def get_iteration_file(model_size: str, rm_type: str, t: int) -> Path:
    d = CKPT_ROOT / f"checkpoint_online_ultraFB_qwen2.5_{model_size}_ppo_{rm_type}_{STRATEGY}"
    return d / f"llama3.2-1b-ppo_current_t={t}_output_PPO_dataset.json"


def compute_iter_reward(path: Path, score_scale: str = "half"):
    """Return (avg_pair_reward, std_pair_reward, n_samples) for one iteration."""
    data = load_jsonl(path)
    if not data:
        return 0.0, 0.0, 0
    rewards = []
    for item in data:
        s = item["chosen_score"] + item["rejected_score"]
        rewards.append(0.5 * s if score_scale == "half" else s)
    return float(np.mean(rewards)), float(np.std(rewards)), len(rewards)


def collect_reward_curves(model_size: str) -> Dict[str, List[float]]:
    """Return {method_label: [avg_reward_t0, ..., avg_reward_t19]}."""
    curves = {}
    for method_label, cfg in METHODS.items():
        rm_type = cfg["rm_type"]
        vals = []
        for t in range(TOTAL_T):
            fpath = get_iteration_file(model_size, rm_type, t)
            avg, _, _ = compute_iter_reward(fpath, SCORE_SCALE)
            vals.append(avg)
        curves[method_label] = vals
    return curves


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_cumulative_reward(
    all_curves: Dict[str, Dict[str, List[float]]],
    out_dir: Path,
) -> None:
    """Three separate figures (one per model size), each with its own legend.

    `all_curves`: {model_size: {method_label: [avg_reward_t0..t19]}}
    """
    for model_size in MODEL_SIZES:
        fig, ax = plt.subplots(figsize=(7, 5))
        curves = all_curves[model_size]

        for method_label, cfg in METHODS.items():
            vals = np.array(curves[method_label])
            cumavg = np.cumsum(vals) / np.arange(1, len(vals) + 1)
            xs = np.arange(1, len(vals) + 1)  # iteration 1..20
            ax.plot(
                xs, cumavg,
                label=cfg["display"],
                color=cfg["color"],
                linewidth=3,
                marker=cfg["marker"],
                markersize=9,
                alpha=0.9,
            )

        ax.set_xlabel("Iteration", fontsize=15)
        ax.set_ylabel("Average Cumulative Reward", fontsize=16)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.tick_params(labelsize=13)
        for label in ax.get_yticklabels():
            label.set_fontsize(13)

        ax.legend(fontsize=20, loc="lower right",
                  frameon=True, fancybox=True, framealpha=0.9)

        plt.tight_layout()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"avg_cumulative_reward_{model_size}.pdf"
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[Info] Strategy: {STRATEGY}")
    print(f"[Info] Model sizes: {MODEL_SIZES}")
    print(f"[Info] Methods: {list(METHODS.keys())}")

    # Collect reward curves per model size
    all_curves: Dict[str, Dict[str, List[float]]] = {}
    for model_size in MODEL_SIZES:
        print(f"\n--- Model size: {model_size} ---")
        curves = collect_reward_curves(model_size)
        all_curves[model_size] = curves
        for m, vals in curves.items():
            cumavg = np.cumsum(vals) / np.arange(1, len(vals) + 1)
            print(f"  {METHODS[m]['display']:6s}: final avg_reward={vals[-1]:.4f}, "
                  f"final cumavg={cumavg[-1]:.4f}")

    plot_cumulative_reward(all_curves, FIG_DIR)
    print(f"\nAll figures saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()
