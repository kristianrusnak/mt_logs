"""
Draws the figures of thesis section 3.1 from docs/line_properties_measurement.json.

Usage (from the repo root):
    uv run --with matplotlib python -m src.help_functions.plot_line_properties --output_dir ../paper/Diplomovka/images
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
WIDTH = 6.1  # inches, the text width of the thesis
HDFS_MAX_LENGTH = 50  # longer blocks are rare and are given as a number in the plot

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "mathtext.fontset": "cm",
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def hdfs_block_length(data: dict):
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    histograms = data["hdfs"]["block_length_histogram"]
    series = [("normal", "Normal", BLUE, -0.2), ("anomaly", "Abnormal", ORANGE, 0.2)]
    beyond = []
    for key, name, color, offset in series:
        hist = {int(k): v for k, v in histograms[key].items()}
        total = sum(hist.values())
        lengths = [n for n in sorted(hist) if n <= HDFS_MAX_LENGTH]
        ax.bar([n + offset for n in lengths], [100 * hist[n] / total for n in lengths],
               width=0.4, color=color, label=f"{name} ({total:,} blocks)")
        longer = 100 * sum(v for n, v in hist.items() if n > HDFS_MAX_LENGTH) / total
        beyond.append(f"{name.lower()} {longer:.2f}%")
    ax.set_xlim(0, HDFS_MAX_LENGTH + 1)
    ax.set_xlabel("Lines in a block")
    ax.set_ylabel("Blocks of the class (%)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    ax.text(0.99, 0.66, f"Longer than {HDFS_MAX_LENGTH} lines:\n" + "\n".join(beyond),
            transform=ax.transAxes, ha="right", va="top", color=MUTED, fontsize=8)
    return fig


def alert_categories(tags: dict, top: int | None = None):
    items = sorted(tags.items(), key=lambda kv: -kv[1])
    if top is not None and len(items) > top:
        rest = items[top:]
        items = items[:top] + [(f"other {len(rest)} categories", sum(v for _, v in rest))]
    total = sum(tags.values())
    fig, ax = plt.subplots(figsize=(WIDTH, 0.5 + 0.22 * len(items)))
    names = [name for name, _ in items]
    values = [value for _, value in items]
    colors = [MUTED if name.startswith("other ") else BLUE for name in names]
    ax.barh(range(len(items)), values, height=0.7, color=colors)
    for row, value in enumerate(values):
        ax.text(value + max(values) * 0.01, row, f"{value:,} ({100 * value / total:.1f}%)",
                va="center", fontsize=8)
    ax.set_yticks(range(len(items)), names)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.2)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Tagged lines")
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Figures of thesis section 3.1.")
    parser.add_argument("--input", default="docs/line_properties_measurement.json")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--format", default="pdf", choices=["pdf", "png"])
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    figures = {
        "ds_hdfs_block_length": hdfs_block_length(data),
        "ds_bgl_alert_categories": alert_categories(data["bgl"]["alert_tags"], top=10),
        "ds_thunderbird_alert_categories": alert_categories(data["thunderbird"]["alert_tags"]),
    }
    os.makedirs(args.output_dir, exist_ok=True)
    for name, fig in figures.items():
        path = os.path.join(args.output_dir, f"{name}.{args.format}")
        fig.savefig(path, bbox_inches="tight", dpi=170)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
