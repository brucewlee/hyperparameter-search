"""Plot HP sweep results following Bruce's publication style guide."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "plotters-clean" / "claude-plotting-guidelines"))
from style_helpers import setup_rcparams, setup_axes, save_figure, build_width_ratios, COL_GRID

# ============================================================================
# CONFIGURATION
# ============================================================================

setup_rcparams()

RESULTS_DIR = Path(__file__).parent / "sweep_results"
OUTPUT_DIR = Path(__file__).parent / "figures"

MODELS = [
    "Qwen3-4B-Instruct-2507",
    "Llama-3.1-8B-Instruct",
    "Qwen3-8B",
    "Llama-3.3-70B-Instruct",
    "Qwen3-30B-A3B",
    "Qwen3-32B",
    "DeepSeek-V3.1",
]

MODEL_SHORT = {
    "Qwen3-4B-Instruct-2507": "Qwen3-4B",
    "Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "Qwen3-8B": "Qwen3-8B",
    "Llama-3.3-70B-Instruct": "Llama-3.3-70B",
    "Qwen3-30B-A3B": "Qwen3-30B",
    "Qwen3-32B": "Qwen3-32B",
    "DeepSeek-V3.1": "DeepSeek-V3.1",
}

try:
    import cmcrameri.cm as cmc
    COLORS = [cmc.batlow(p) for p in np.linspace(0.10, 0.85, len(MODELS))]
    COLOR_128 = cmc.batlow(0.30)
    COLOR_32 = cmc.batlow(0.75)
    HEATMAP_CMAP = cmc.batlow_r
except ImportError:
    COLORS = ["#0f3c5f", "#30685c", "#4a7548", "#6c7c3c", "#99882c", "#f29d6d", "#fdafa7"]
    COLOR_128 = "#30685c"
    COLOR_32 = "#f29d6d"
    HEATMAP_CMAP = "viridis_r"

MARKERS = ["o", "D", "p", "h", "^", "s", "v"]
MARKER_SIZES = [10, 9, 12, 12, 10, 10, 10]

LRS = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3]
LR_LABELS = ["3e-5", "1e-4", "3e-4", "1e-3", "3e-3"]
LR_TICK_LABELS = [r"$3{\times}10^{-5}$", r"$1{\times}10^{-4}$", r"$3{\times}10^{-4}$",
                  r"$1{\times}10^{-3}$", r"$3{\times}10^{-3}$"]

BATCHES = [32, 128]
BATCH_LABELS = ["32", "128"]

# ============================================================================
# DATA LOADING
# ============================================================================

def load_all_results():
    data = []
    for m in MODELS:
        mdir = RESULTS_DIR / m
        if not mdir.exists():
            continue
        for d in sorted(mdir.iterdir()):
            if not d.is_dir():
                continue
            mf = d / "metrics.jsonl"
            if not mf.exists():
                continue
            last = json.loads(mf.read_text().strip().split("\n")[-1])
            name = d.name
            parts = name.split("_")
            lr = float(parts[0].split("=")[1])
            rank = int(parts[1].split("=")[1])
            batch = int(parts[2].split("=")[1]) if len(parts) > 2 else 128
            data.append({
                "model": m,
                "lr": lr,
                "rank": rank,
                "batch": batch,
                "train_nll": last.get("train_mean_nll"),
                "val_nll": last.get("test/nll"),
            })
    return data

# ============================================================================
# FIGURE 1: Three-panel summary (LR sweep, batch comparison, rank scatter)
# ============================================================================

def plot_three_panel(data):
    ratios = build_width_ratios([3.2, 3.2, 3.2], [0.8, 0.8])
    fig = plt.figure(figsize=(12, 3.8))
    gs = fig.add_gridspec(1, len(ratios), width_ratios=ratios, wspace=0)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[0, 4])

    # --- Panel (a): LR sweep (batch=128, rank=16) ---
    setup_axes(ax1)
    for i, m in enumerate(MODELS):
        subset = sorted([d for d in data if d["model"] == m and d["batch"] == 128 and d["rank"] == 16],
                        key=lambda x: x["lr"])
        if not subset:
            continue
        lrs = [d["lr"] for d in subset]
        nlls = [d["val_nll"] for d in subset]
        ax1.plot(lrs, nlls, marker=MARKERS[i], ms=MARKER_SIZES[i], color=COLORS[i],
                 markeredgecolor="white", markeredgewidth=1.5, lw=1.5,
                 label=MODEL_SHORT[m], zorder=6)

    ax1.set_xscale("log")
    ax1.set_xticks(LRS)
    ax1.set_xticklabels(LR_TICK_LABELS, fontsize=10)
    ax1.set_xlabel("Learning Rate")
    ax1.set_ylabel("Validation Cross-Entropy Loss")
    ax1.set_title("(a) Val CE Loss vs Learning Rate", fontweight="bold", pad=10)

    # Better arrow
    xlim = ax1.get_xlim()
    ylim = ax1.get_ylim()
    x_pos = xlim[1] * 0.7
    y_top = ylim[1] - (ylim[1] - ylim[0]) * 0.05
    y_bot = y_top - (ylim[1] - ylim[0]) * 0.15
    ax1.annotate("", xy=(x_pos, y_bot), xytext=(x_pos, y_top),
                 arrowprops=dict(arrowstyle="-|>", color="black", lw=2))
    ax1.text(x_pos * 0.6, (y_top + y_bot) / 2, "Better",
             fontsize=12, fontstyle="italic", ha="right", va="center")

    # --- Panel (b): Batch comparison ---
    setup_axes(ax2)
    models_with_both = []
    b128_best = []
    b32_best = []
    for m in MODELS:
        s128 = [d for d in data if d["model"] == m and d["batch"] == 128]
        s32 = [d for d in data if d["model"] == m and d["batch"] == 32]
        if s128 and s32:
            models_with_both.append(MODEL_SHORT[m])
            b128_best.append(min(d["val_nll"] for d in s128))
            b32_best.append(min(d["val_nll"] for d in s32))

    y = np.arange(len(models_with_both))
    bar_h = 0.35
    ax2.barh(y - bar_h / 2, b128_best, bar_h, label="batch=128 (3 steps)",
             color=COLOR_128, edgecolor="white", linewidth=1.5)
    ax2.barh(y + bar_h / 2, b32_best, bar_h, label="batch=32 (15 steps)",
             color=COLOR_32, edgecolor="white", linewidth=1.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels(models_with_both, fontsize=10)
    ax2.invert_yaxis()
    ax2.set_xlabel("Best Validation Cross-Entropy Loss")
    ax2.set_title("(b) Batch Size Comparison", fontweight="bold", pad=10)
    ax2.legend(fontsize=9, loc="lower right", frameon=True, fancybox=True, framealpha=0.95)
    ax2.set_xlim(0.5, max(max(b128_best), max(b32_best)) + 0.05)

    # --- Panel (c): Rank scatter ---
    setup_axes(ax3, show_all_spines=True)
    for i, m in enumerate(MODELS):
        for batch in [32, 128]:
            for lr in LRS:
                r16 = [d for d in data if d["model"] == m and d["batch"] == batch
                       and d["rank"] == 16 and d["lr"] == lr]
                r64 = [d for d in data if d["model"] == m and d["batch"] == batch
                       and d["rank"] == 64 and d["lr"] == lr]
                if r16 and r64:
                    ax3.scatter(r16[0]["val_nll"], r64[0]["val_nll"],
                                s=50, color=COLORS[i], edgecolors="white", linewidth=0.8,
                                marker=MARKERS[i], zorder=6)

    lims = [ax3.get_xlim(), ax3.get_ylim()]
    lo = min(lims[0][0], lims[1][0])
    hi = max(lims[0][1], lims[1][1])
    ax3.plot([lo, hi], [lo, hi], "k--", alpha=0.3, lw=1, zorder=2)
    ax3.set_xlim(lo, hi)
    ax3.set_ylim(lo, hi)
    ax3.set_aspect("equal")
    ax3.set_xlabel("Val CE Loss (rank=16)")
    ax3.set_ylabel("Val CE Loss (rank=64)")
    ax3.set_title("(c) LoRA Rank 16 vs 64", fontweight="bold", pad=10)

    # Shared legend above figure
    handles = [Line2D([0], [0], marker=MARKERS[i], color="w",
                       markerfacecolor=COLORS[i], markersize=8,
                       markeredgecolor="white", markeredgewidth=1.0,
                       label=MODEL_SHORT[m]) for i, m in enumerate(MODELS)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.06),
               ncol=len(MODELS), frameon=True, fancybox=True, framealpha=0.95, fontsize=10)
    fig.subplots_adjust(top=0.82)

    save_figure(fig, "hp_sweep_summary", output_dir=str(OUTPUT_DIR))

# ============================================================================
# FIGURE 2: Heatmaps — Val CE Loss by (LR x batch) for rank=16 and rank=64
# ============================================================================

def plot_heatmaps(data):
    n_models = len(MODELS)
    ratios = build_width_ratios([3.0] * n_models, [0.3] * (n_models - 1))
    fig = plt.figure(figsize=(3.0 * n_models + 0.3 * (n_models - 1) + 1.5, 7.5))

    # Two rows: rank=16 on top, rank=64 on bottom
    gs = fig.add_gridspec(2, len(ratios) + 1,
                          width_ratios=ratios + [0.4],
                          height_ratios=[1, 1],
                          hspace=0.35, wspace=0)

    # Build LR x batch grid labels
    lr_labels = LR_TICK_LABELS
    batch_labels = [str(b) for b in BATCHES]

    # Collect global min/max for consistent colorbar
    all_vals = []
    for d in data:
        if d["val_nll"] is not None:
            all_vals.append(d["val_nll"])
    vmin = min(all_vals) - 0.02
    vmax = min(max(all_vals), 1.8)  # cap for readability

    for row_idx, rank in enumerate([16, 64]):
        for col_idx, m in enumerate(MODELS):
            ax = fig.add_subplot(gs[row_idx, col_idx * 2])

            # Build matrix: rows=LR, cols=batch
            matrix = np.full((len(LRS), len(BATCHES)), np.nan)
            for li, lr in enumerate(LRS):
                for bi, batch in enumerate(BATCHES):
                    matches = [d for d in data if d["model"] == m and d["rank"] == rank
                               and abs(d["lr"] - lr) / lr < 0.01 and d["batch"] == batch]
                    if matches:
                        matrix[li, bi] = matches[0]["val_nll"]

            im = ax.imshow(matrix, cmap=HEATMAP_CMAP, aspect="auto", vmin=vmin, vmax=vmax)

            # Annotate cells
            for li in range(len(LRS)):
                for bi in range(len(BATCHES)):
                    val = matrix[li, bi]
                    if not np.isnan(val):
                        text_color = "white" if val > (vmin + vmax) / 2 else "black"
                        ax.text(bi, li, f"{val:.3f}", ha="center", va="center",
                                fontsize=9, color=text_color, fontweight="bold")
                    else:
                        ax.text(bi, li, "—", ha="center", va="center",
                                fontsize=9, color="#888888")

            # Axes
            ax.set_xticks(range(len(BATCHES)))
            ax.set_xticklabels(batch_labels, fontsize=10)
            ax.set_yticks(range(len(LRS)))
            if col_idx == 0:
                ax.set_yticklabels(lr_labels, fontsize=9)
                ax.set_ylabel("Learning Rate", fontsize=12)
            else:
                ax.set_yticklabels([])

            if row_idx == 1:
                ax.set_xlabel("Batch Size", fontsize=10)
            else:
                ax.set_xticklabels([])

            ax.set_title(MODEL_SHORT[m], fontsize=11, fontweight="bold", pad=6)

        # Row label
        row_label_ax = fig.add_subplot(gs[row_idx, -1])
        row_label_ax.axis("off")
        row_label_ax.text(0.5, 0.5, f"rank={rank}", fontsize=14, fontweight="bold",
                          rotation=270, ha="center", va="center", transform=row_label_ax.transAxes)

    # Colorbar
    cbar_ax = fig.add_axes([0.15, 0.02, 0.7, 0.015])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Validation Cross-Entropy Loss", fontsize=12)

    fig.suptitle("Hyperparameter Sweep. Validation Cross-Entropy Loss by Learning Rate and Batch Size",
                 fontsize=14, fontweight="bold", y=0.98)

    save_figure(fig, "hp_sweep_heatmaps", output_dir=str(OUTPUT_DIR))

# ============================================================================
# MAIN
# ============================================================================

def main():
    data = load_all_results()
    print(f"Loaded {len(data)} results")
    plot_three_panel(data)
    plot_heatmaps(data)

if __name__ == "__main__":
    main()
