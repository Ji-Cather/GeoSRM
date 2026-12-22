#!/usr/bin/env python3
"""
HVP vs FD win-rate comparison across three sampling strategies (Qwen2.5-7B).

One figure: 6 bars in 3 groups (one per strategy). Each group has 2 bars:
FD (teal) and HVP (steel blue). Win rate is computed at the prompt level:
for each (iteration, prompt), the method with the higher pair reward wins;
ties are split evenly.  FD + HVP = 100 % within every group.

Data layout (per method × strategy):
  checkpoint_online_ultraFB_qwen2.5_7b_ppo_{rm_type}_{strategy}/
      llama3.2-1b-ppo_current_t={t}_output_PPO_dataset.json   (t = 0..19, JSONL)

Usage:
  python post_process/deployment_time/plot_hvp_fd_win_rate_by_strategy.py
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Paths & config
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
CKPT_ROOT = ROOT
FIG_DIR = ROOT / "figures_online_deployment" / "method_comparison"

MODEL_SIZE = "7b"

STRATEGIES = ["best_quartile", "best_second", "random"]
STRATEGY_DISPLAY = {
    "best_quartile": "Ours",
    "best_second":   "Best Second",
    "random":        "Random",
}

METHODS = {
    "fd": {
        "rm_type": "fd",
        "display": "GeoSRM-D",
        "color": "#48C0AA",   # teal
        "edgecolor": "#2E8B7A",
        "hatch": "",
    },
    "hvp": {
        "rm_type": "hvp",
        "display": "OMD-HVP",
        "color": "#456990",   # steel blue
        "edgecolor": "#2C4A66",
        "hatch": "",
    },
}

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


def get_iteration_file(rm_type: str, strategy: str, t: int) -> Path:
    d = CKPT_ROOT / f"checkpoint_online_ultraFB_qwen2.5_{MODEL_SIZE}_ppo_{rm_type}_{strategy}"
    return d / f"llama3.2-1b-ppo_current_t={t}_output_PPO_dataset.json"


def collect_prompt_level_data(
    rm_type: str, strategy: str,
) -> Dict[Tuple[int, str], float]:
    """Return {(t, prompt): avg_pair_reward} across all iterations."""
    prompt_rewards = {}
    for t in range(TOTAL_T):
        fpath = get_iteration_file(rm_type, strategy, t)
        data = load_jsonl(fpath)
        for item in data:
            s = item["chosen_score"] + item["rejected_score"]
            r = 0.5 * s if SCORE_SCALE == "half" else s
            prompt_rewards[(t, item["prompt"])] = r
    return prompt_rewards


def compute_pairwise_win_rates(
    prompt_data_a: Dict[Tuple[int, str], float],
    prompt_data_b: Dict[Tuple[int, str], float],
) -> Tuple[float, float]:
    """Return (win_rate_a%, win_rate_b%) via prompt-level pairwise comparison."""
    common_keys = set(prompt_data_a.keys()) & set(prompt_data_b.keys())
    if not common_keys:
        return 0.0, 0.0
    wins_a, wins_b = 0.0, 0.0
    for key in common_keys:
        sa, sb = prompt_data_a[key], prompt_data_b[key]
        if sa > sb:
            wins_a += 1
        elif sb > sa:
            wins_b += 1
        else:
            wins_a += 0.5
            wins_b += 0.5
    total = len(common_keys)
    return wins_a / total * 100, wins_b / total * 100


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_win_rate_comparison(
    win_rates: Dict[str, Tuple[float, float]],   # strategy -> (fd%, hvp%)
    out_dir: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))

    n_groups = len(STRATEGIES)
    n_bars = 2                          # FD, HVP
    group_width = 0.65                  # total width occupied by one group
    bar_width = group_width / n_bars    # width of each bar
    group_centers = np.arange(n_groups) * 1.0

    method_keys = ["fd", "hvp"]
    offsets = [(-bar_width / 2), (bar_width / 2)]

    bars_list = []
    for idx, mk in enumerate(method_keys):
        cfg = METHODS[mk]
        xs = group_centers + offsets[idx]
        heights = [win_rates[s][idx] for s in STRATEGIES]
        bars = ax.bar(
            xs, heights,
            width=bar_width * 0.92,
            color=cfg["color"],
            edgecolor=cfg["edgecolor"],
            linewidth=1.2,
            label=cfg["display"],
            zorder=3,
        )
        bars_list.append(bars)

        # Value labels on top of each bar
        for bar, h in zip(bars, heights):
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 5), textcoords="offset points",
                ha="center", va="bottom",
                fontsize=12, fontweight="bold", color="#333333",
            )

    # X-axis: strategy labels
    ax.set_xticks(group_centers)
    ax.set_xticklabels(
        [STRATEGY_DISPLAY[s] for s in STRATEGIES],
        fontsize=13, ha="center",
    )

    # Y-axis
    ax.set_ylim(45, 55)
    ax.set_ylabel("Win Rate (%)", fontsize=15)
    ax.set_yticks([45, 47.5, 50, 52.5, 55])
    ax.tick_params(axis="y", labelsize=12)
    ax.axhline(y=50, color="gray", linestyle="--", linewidth=0.8, alpha=0.6, zorder=1)

    # Grid
    ax.grid(True, alpha=0.25, axis="y", zorder=0)
    ax.set_axisbelow(True)

    # Legend (top-left, does not obscure bars)
    ax.legend(
        fontsize=20, loc="upper left", ncol=2,
        frameon=True, fancybox=True, framealpha=0.9, edgecolor="#cccccc",
    )

    # Spine cleanup
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "hvp_fd_win_rate_by_strategy.pdf"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[Info] Model: Qwen2.5-{MODEL_SIZE.upper()}")
    print(f"[Info] Strategies: {STRATEGIES}")
    print(f"[Info] Methods: {list(METHODS.keys())}")

    win_rates: Dict[str, Tuple[float, float]] = {}

    for strategy in STRATEGIES:
        print(f"\n--- Strategy: {strategy} ---")
        prompt_data_fd  = collect_prompt_level_data("fd",  strategy)
        prompt_data_hvp = collect_prompt_level_data("hvp", strategy)
        print(f"  FD  prompt-keys: {len(prompt_data_fd)}")
        print(f"  HVP prompt-keys: {len(prompt_data_hvp)}")

        fd_pct, hvp_pct = compute_pairwise_win_rates(prompt_data_fd, prompt_data_hvp)
        win_rates[strategy] = (fd_pct, hvp_pct)
        print(f"  FD  win rate: {fd_pct:.2f}%")
        print(f"  HVP win rate: {hvp_pct:.2f}%")

    print("\nSummary (FD% / HVP%):")
    for s in STRATEGIES:
        fd_pct, hvp_pct = win_rates[s]
        print(f"  {strategy_display(s):20s}  FD={fd_pct:5.2f}%  HVP={hvp_pct:5.2f}%")

    plot_win_rate_comparison(win_rates, FIG_DIR)
    print(f"\nAll figures saved to: {FIG_DIR}")


def strategy_display(s: str) -> str:
    return STRATEGY_DISPLAY[s].replace("\n", " ")


if __name__ == "__main__":
    main()
