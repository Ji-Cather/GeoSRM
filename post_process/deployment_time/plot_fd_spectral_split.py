#!/usr/bin/env python3
"""
UltraFeedback FD Spectral Analysis — Intrinsic Dimension & Spectral Mass
Two publication-quality PDF figures (split from the combined summary).

Figure 1: Intrinsic Dimension bar chart (1.5B, 3B, 7B)
Figure 2: Spectral Mass heatmap (3 models × 6 K values)

Data source:
  checkpoint_online_ultraFB_qwen2.5_{size}_ppo_fd_best_worst/
      qwen2.5-{size}-rm/spectral_metrics.json

Usage:
  python post_process/deployment_time/plot_fd_spectral_split.py
"""

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "figures_online_deployment" / "fd_spectral"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "1.5B": {
        "path": ROOT / "checkpoint_spectra"
                      / "checkpoint_online_ultraFB_qwen2.5_1.5b_ppo_fd_best_worst"
                      / "qwen2.5-1.5b-rm" / "spectral_metrics.json",
        "display": "1.5B",
        "color": "#2a78d6",          # categorical slot 1 — blue
    },
    "3B": {
        "path": ROOT / "checkpoint_spectra"
                      / "checkpoint_online_ultraFB_qwen2.5_3b_ppo_fd_best_worst"
                      / "qwen2.5-3b-rm" / "spectral_metrics.json",
        "display": "3B",
        "color": "#eb6834",          # categorical slot 2 — orange
    },
    "7B": {
        "path": ROOT / "checkpoint_spectra"
                      / "checkpoint_online_ultraFB_qwen2.5_7b_ppo_fd_best_worst"
                      / "qwen2.5-7b-rm" / "spectral_metrics.json",
        "display": "7B",
        "color": "#1baf7a",          # categorical slot 3 — aqua
    },
}

KS = [8, 16, 32, 64, 128, 256]

# ---------------------------------------------------------------------------
# Global style — paper-quality defaults
# ---------------------------------------------------------------------------
# Use a clean sans-serif stack; the default is fine for academic papers
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Helvetica", "Arial", "DejaVu Sans", "Nimbus Sans",
        "system-ui", "sans-serif",
    ],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.labelweight": "bold",
    "axes.titlepad": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.major.pad": 6,
    "ytick.major.pad": 6,
    "legend.fontsize": 10,
    "legend.frameon": False,
    "legend.columnspacing": 2.0,
    "legend.handletextpad": 0.6,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.15,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.35,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Chrome colors (light surface)
SURFACE       = "#fcfcfb"
INK_PRIMARY   = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED     = "#898781"
GRIDLINE      = "#e1e0d9"
BASELINE      = "#c3c2b7"

# Sequential red ramp for heatmap (light → dark)
RED_RAMP = ["#fbd5d5", "#f49c9c", "#ec6d6d", "#e34948", "#c72c2c", "#a01515"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_data() -> dict:
    """Return {model_name: last-step entry}."""
    out = {}
    for name, cfg in MODELS.items():
        with open(cfg["path"]) as f:
            raw = json.load(f)
        entry = dict(raw["history"][-1])
        out[name] = entry
    return out


def _recess_spines(ax):
    """Make spines thin, hairline, recessive."""
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color(BASELINE)


def _hairline_grid(ax):
    """Add solid hairline grid in the recessive gray."""
    ax.grid(True, which="major", axis="y", color=GRIDLINE, linewidth=0.5, alpha=0.5)
    ax.grid(True, which="major", axis="x", color=GRIDLINE, linewidth=0.5, alpha=0.5)


# ---------------------------------------------------------------------------
# Figure 1 — Intrinsic Dimension bar chart
# ---------------------------------------------------------------------------
def plot_intrinsic_dim(models_data: dict) -> None:
    names = list(MODELS.keys())
    displays = [MODELS[n]["display"] for n in names]
    colors = [MODELS[n]["color"] for n in names]
    values = [models_data[n]["intrinsic_dim"] for n in names]

    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # Bar specs: cap at ~24px effective width, 4px rounded data-end, 2px gap
    n = len(names)
    x = np.arange(n)
    bar_width = 0.55          # relative slot width — leaves generous air
    round_cap = 0.04          # fraction of bar height for rounded top

    bars = ax.bar(x, values, width=bar_width, color=colors, alpha=0.88,
                  zorder=3,
                  edgecolor="none",          # no border — surface gap separates
                  )

    # Round the top corners of each bar
    for bar, val in zip(bars, values):
        rect = FancyBboxPatch(
            (bar.get_x(), bar.get_height() - round_cap * val),
            bar.get_width(), round_cap * val,
            boxstyle=f"round,pad=0.005",
            facecolor=bar.get_facecolor(),
            edgecolor="none",
            transform=ax.transData,
            zorder=4,
        )
        ax.add_patch(rect)

    # Direct labels above each bar (text in ink, NOT in data color)
    for xv, val in zip(x, values):
        ax.text(xv, val + 0.035, f"{val:.3f}",
                ha="center", va="bottom",
                fontsize=14, fontweight="bold", color=INK_PRIMARY)

    # Axis labels — text tokens
    ax.set_xticks(x)
    ax.set_xticklabels(displays, color=INK_SECONDARY, fontsize=13)
    ax.set_ylabel("Intrinsic Dimension", color=INK_SECONDARY, fontsize=13)

    # Hairline grid, recessive
    _hairline_grid(ax)
    _recess_spines(ax)

    # Y-axis limits — generous headroom for labels + annotation
    y_max = max(values) * 1.35
    ax.set_ylim(0, y_max)
    # Extend xlim to the right so annotation text fits inside the axes
    ax.set_xlim(-0.5, n - 0.5 + 0.9)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(5, min_n_ticks=4))
    ax.tick_params(axis="y", colors=INK_MUTED, labelsize=11)
    ax.tick_params(axis="x", colors=INK_SECONDARY, labelsize=12)

    # Subtle baseline
    ax.axhline(y=0, color=BASELINE, linewidth=0.8, zorder=0)

    # Annotation — pointing to the 7B bar, text placed in the right margin
    ax.annotate(
        "more low-rank\n  in larger models",
        xy=(x[-1], values[-1] * 0.45),
        xytext=(n - 0.5 + 0.3, values[-1] * 0.75),
        fontsize=13, color=INK_MUTED, fontstyle="italic",
        arrowprops=dict(arrowstyle="->", color=INK_MUTED, lw=1.0,
                        connectionstyle="arc3,rad=0.12"),
        ha="left", va="center",
        clip_on=False,       # do NOT clip to axes — text sits in margin
    )

    plt.tight_layout()
    path = FIG_DIR / "fd_intrinsic_dimension.pdf"
    fig.savefig(path, facecolor=SURFACE, edgecolor="none")
    plt.close(fig)
    print(f"  saved: {path}")


# ---------------------------------------------------------------------------
# Figure 2 — Spectral Mass heatmap
# ---------------------------------------------------------------------------
def plot_spectral_mass_heatmap(models_data: dict) -> None:
    names = list(MODELS.keys())
    displays = [MODELS[n]["display"] for n in names]
    n_rows = len(names)
    n_cols = len(KS)

    mass_matrix = np.array(
        [[models_data[n][f"spectral_mass_{k}"] for k in KS] for n in names]
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # Build sequential blue colormap from the validated ramp
    cmap = LinearSegmentedColormap.from_list(
        "fd_sequential_red", RED_RAMP, N=256,
    )

    # Clamp range for visual contrast
    vmin, vmax = 0.35, 1.0

    im = ax.imshow(mass_matrix, cmap=cmap, aspect="auto",
                   vmin=vmin, vmax=vmax, zorder=2)

    # Cell text — light text on dark cells, dark text on light cells
    threshold = 0.70   # above this → white text
    for i in range(n_rows):
        for j in range(n_cols):
            val = mass_matrix[i, j]
            text_color = "#ffffff" if val > threshold else INK_PRIMARY
            ax.text(j, i, f"{val:.3f}",
                    ha="center", va="center",
                    fontsize=13, fontweight="medium",
                    color=text_color, zorder=3)

    # Axes labels
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([f"K = {k}" for k in KS], color=INK_SECONDARY, fontsize=12)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(displays, color=INK_SECONDARY, fontsize=12)

    # X-axis top label
    ax.set_xlabel("Top-K Singular Vectors", color=INK_SECONDARY, fontsize=13)

    _recess_spines(ax)
    ax.tick_params(length=0)   # no tick marks — heatmap doesn't need them

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02, aspect=18)
    cbar.set_label("Spectral Mass Fraction", color=INK_SECONDARY, fontsize=12)
    cbar.ax.tick_params(colors=INK_MUTED, labelsize=10)
    cbar.outline.set_linewidth(0.5)
    cbar.outline.set_color(BASELINE)
    cbar.ax.yaxis.set_major_locator(ticker.MaxNLocator(5))

    plt.tight_layout()
    path = FIG_DIR / "fd_spectral_mass_heatmap.pdf"
    fig.savefig(path, facecolor=SURFACE, edgecolor="none")
    plt.close(fig)
    print(f"  saved: {path}")


# ---------------------------------------------------------------------------
# Figure 3 — Trace(H) & Max Eigenvalue grouped bar chart (subplot b)
# ---------------------------------------------------------------------------
def plot_trace_max_eig(models_data: dict) -> None:
    names = list(MODELS.keys())
    displays = [MODELS[n]["display"] for n in names]
    n = len(names)
    x = np.arange(n)
    width = 0.32              # bar width — leaves 2px-equivalent gap between groups

    traces   = [models_data[n]["trace_H"]   for n in names]
    max_eigs = [models_data[n]["max_eig_H"] for n in names]

    # Colors: trace = solid red, max_eig = lighter red ramp step
    color_trace  = "#e34948"
    color_maxeig = "#f49c9c"   # step 250 of the sequential red ramp

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    bars1 = ax.bar(x - width / 2 - 0.02, traces, width,
                   label="Trace(H)",
                   color=color_trace, alpha=0.88,
                   edgecolor="none", zorder=3)
    bars2 = ax.bar(x + width / 2 + 0.02, max_eigs, width,
                   label="Max Eigenvalue",
                   color=color_maxeig, alpha=0.95,
                   edgecolor="none", zorder=3)

    # Round the top corners
    for bar_set, vals in [(bars1, traces), (bars2, max_eigs)]:
        for bar, val in zip(bar_set, vals):
            rect = FancyBboxPatch(
                (bar.get_x(), bar.get_height() - 0.03 * val),
                bar.get_width(), 0.03 * val,
                boxstyle="round,pad=0.003",
                facecolor=bar.get_facecolor(),
                edgecolor="none",
                transform=ax.transData,
                zorder=4,
            )
            ax.add_patch(rect)

    # Value labels above each bar — text in ink color, NOT data color
    for xv, val in zip(x - width / 2 - 0.02, traces):
        ax.text(xv, val + max(traces) * 0.02,
                f"{val:.0f}",
                ha="center", va="bottom",
                fontsize=12, fontweight="bold", color=INK_PRIMARY)
    for xv, val in zip(x + width / 2 + 0.02, max_eigs):
        ax.text(xv, val + max(traces) * 0.02,
                f"{val:.0f}",
                ha="center", va="bottom",
                fontsize=12, fontweight="bold", color=INK_PRIMARY)

    # X-axis
    ax.set_xticks(x)
    ax.set_xticklabels(displays, color=INK_SECONDARY, fontsize=13)

    # Y-axis
    ax.set_ylabel("Value", color=INK_SECONDARY, fontsize=13)
    y_max = max(traces) * 1.15
    ax.set_ylim(0, y_max)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(6, min_n_ticks=4))

    _hairline_grid(ax)
    _recess_spines(ax)
    ax.tick_params(axis="y", colors=INK_MUTED, labelsize=11)
    ax.tick_params(axis="x", colors=INK_SECONDARY, labelsize=12)
    ax.axhline(y=0, color=BASELINE, linewidth=0.8, zorder=0)

    # Legend — at top-center, no frame
    ax.legend(loc="upper left", fontsize=12,
              handlelength=1.5, handletextpad=0.5,
              bbox_to_anchor=(0.0, 1.02),
              ncol=2)

    plt.tight_layout()
    path = FIG_DIR / "fd_trace_max_eigenvalue.pdf"
    fig.savefig(path, facecolor=SURFACE, edgecolor="none")
    plt.close(fig)
    print(f"  saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Loading FD spectral data...")
    models_data = load_data()
    for name, d in models_data.items():
        print(f"  [OK] {name}: trace={d['trace_H']:.2f}, "
              f"max_eig={d['max_eig_H']:.2f}, "
              f"intrinsic_dim={d['intrinsic_dim']:.4f}")

    if not models_data:
        print("Error: no data loaded.")
        return

    print("\nPlotting...")
    plot_intrinsic_dim(models_data)
    plot_spectral_mass_heatmap(models_data)
    plot_trace_max_eig(models_data)

    print(f"\nFigures saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()
