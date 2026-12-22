#!/usr/bin/env python3
"""Plot the retained relative-Frobenius approximation-error comparison."""

import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = ROOT / "logs" / "ultrafeedback" / "qwen" / "approx_error"
FIG_DIR = ROOT / "figures_online_deployment" / "approx_error"

METHODS = {
    "fd": {
        "log_file": "7b-fd-approx-error.txt",
        "display": "GeoSRM",
        "color": "#48C0AA",
        "marker": "^",
        "linestyle": "-",
    },
    "hvp_linear": {
        "log_file": "7b-hvp-linear.txt",
        "display": r"OMD-HVP ($f(t)=t$)",
        "color": "#EF767A",
        "marker": "o",
        "linestyle": "--",
    },
    "hvp_log": {
        "log_file": "7b-hvp-log.txt",
        "display": r"OMD-HVP ($f(t)=1+\log(1+t)$)",
        "color": "#456990",
        "marker": "D",
        "linestyle": "-.",
    },
    "hvp_square": {
        "log_file": "7b-hvp-square.txt",
        "display": r"OMD-HVP ($f(t)=1+t^2$)",
        "color": "#F4A742",
        "marker": "s",
        "linestyle": ":",
    },
    "hvp_cosine": {
        "log_file": "7b-hvp-cosine.txt",
        "display": r"OMD-HVP ($f(t)=2-\cos(\pi t)$)",
        "color": "#9C528B",
        "marker": "v",
        "linestyle": "--",
    },
}


def parse_e_rel_fro(log_file: Path):
    """Return the last E_rel_fro value for every step in each training session."""
    if not log_file.exists():
        print(f"  Warning: log file not found: {log_file}")
        return {}

    session_entries = {}
    session_id = 0
    previous_line = -10

    with log_file.open("r", encoding="utf-8", errors="ignore") as handle:
        for line_number, line in enumerate(handle):
            if "Train step of epoch 0:" not in line:
                continue
            if line_number - previous_line > 100:
                session_id += 1
            previous_line = line_number

            progress = re.search(r"(\d+)/(\d+)\s*\[", line)
            value_match = re.search(r"E_rel_fro=([\d.eE+-]+|nan)", line)
            if not progress or not value_match or value_match.group(1).lower() == "nan":
                continue
            session_entries[(session_id, int(progress.group(1)))] = float(value_match.group(1))

    sessions = defaultdict(dict)
    for (session, step), value in session_entries.items():
        sessions[session][step] = value
    return dict(sessions)


def load_session_data(target_session: int = 2):
    data = {}
    for method, config in METHODS.items():
        sessions = parse_e_rel_fro(LOG_DIR / config["log_file"])
        values = sorted(sessions.get(target_session, {}).items())
        if values:
            data[method] = values
            print(f"  Loaded {method}: {len(values)} steps")
        else:
            print(f"  No session {target_session} data for {method}")
    return data


def plot_e_rel_fro(data):
    """Generate approx_error_comparison_E_rel_fro.pdf and no extra artifacts."""
    fig, ax = plt.subplots(figsize=(8, 6))
    hvp_data = {}

    for method, values in data.items():
        config = METHODS[method]
        xs, ys = zip(*values)
        ax.plot(
            xs,
            ys,
            marker=config["marker"],
            markersize=7 if method == "fd" else 5,
            linewidth=2.5 if method == "fd" else 1.8,
            color=config["color"],
            linestyle=config["linestyle"],
            label=config["display"],
            zorder=10 if method == "fd" else 5,
        )
        if method.startswith("hvp"):
            hvp_data[method] = (xs, ys)

    ax.set_xlabel("Step", fontsize=16)
    ax.set_ylabel("Relative Frobenius Error", fontsize=16)
    ax.legend(fontsize=17, loc="lower right", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="both", labelsize=14)
    ax.set_yscale("log")
    ax.set_xlim(0, 49)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)

    axins = ax.inset_axes([0.55, 0.68, 0.40, 0.25])
    inset_start, inset_end = 10, 49
    for method, (xs, ys) in hvp_data.items():
        config = METHODS[method]
        filtered = [(x, y) for x, y in zip(xs, ys) if inset_start <= x < inset_end]
        if not filtered:
            continue
        inset_xs, inset_ys = zip(*filtered)
        axins.plot(
            inset_xs,
            inset_ys,
            marker=config["marker"],
            markersize=3,
            linewidth=1.5,
            color=config["color"],
            linestyle=config["linestyle"],
        )

    axins.tick_params(axis="both", labelsize=9)
    axins.set_xticks([10, 20, 30, 40])
    axins.get_yaxis().set_major_formatter(plt.FormatStrFormatter("%.1f"))
    axins.spines["right"].set_visible(False)
    axins.spines["top"].set_visible(False)
    axins.set_zorder(100)

    _, ymax = ax.get_ylim()
    rect_bottom = ymax * 0.1
    ax.add_patch(
        Rectangle(
            (inset_start, rect_bottom),
            inset_end - inset_start,
            ymax - rect_bottom,
            linewidth=1.5,
            edgecolor="gray",
            facecolor="none",
            alpha=0.8,
            zorder=20,
        )
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    output = FIG_DIR / "approx_error_comparison_E_rel_fro.pdf"
    fig.savefig(output, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {output}")


def main():
    data = load_session_data(target_session=2)
    if not data:
        print("No approximation-error data found.")
        sys.exit(1)
    plot_e_rel_fro(data)


if __name__ == "__main__":
    main()
