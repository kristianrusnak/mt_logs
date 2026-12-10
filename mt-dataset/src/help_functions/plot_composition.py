"""
Draws the figure of thesis section 3.6 from docs/composition_measurement.json.

Usage (from the repo root):
    uv run --with matplotlib python -m src.help_functions.plot_composition --output_dir ../paper/Diplomovka/images
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRAY, VIOLET = "#a8a8a8", "#4a3aa7"
TEXT, MUTED = "#191919", "#666666"
WIDTH = 6.1  # inches, the text width of the thesis
DATASETS = [("bgl", "BGL"), ("hdfs", "HDFS"), ("thunderbird", "Thunderbird")]
MEASURES = [
    ("Abnormal sequences (%)", "abnormal"),
    ("Unique template\nsequences (%)", "unique_sequences"),
    ("Largest duplicate\ncluster (%)", "largest_cluster_records"),
]
SETS = [("full", "Public dataset (all sequences)", GRAY, -0.19),
        ("production", "Production set (2000)", VIOLET, 0.19)]

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "mathtext.fontset": "cm",
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
    "axes.titlesize": 9,
})


def composition_figure(data: dict):
    fig, axes = plt.subplots(1, len(MEASURES), figsize=(WIDTH, 2.1), sharey=True)
    for ax, (title, key) in zip(axes, MEASURES):
        handles = []
        for set_key, label, color, offset in SETS:
            values = [100 * data[d][set_key][key] / data[d][set_key]["total"] for d, _ in DATASETS]
            handles.append(ax.barh([i + offset for i in range(len(DATASETS))], values,
                                   height=0.34, color=color, label=label))
            for row, value in enumerate(values):
                # the small offset rounds .x5 upwards, as the text does
                text = f"{value:.2f}" if value < 1 or 99.9 < value < 100 else f"{value + 1e-9:.1f}"
                ax.text(value + 2, row + offset, text, va="center", fontsize=7.5)
        ax.set_title(title)
        ax.set_xlim(0, 125)
        ax.set_xticks([0, 50, 100])
        ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    axes[0].set_yticks(range(len(DATASETS)), [name for _, name in DATASETS])
    axes[0].invert_yaxis()
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(w_pad=1.0)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Figure of thesis section 3.6.")
    parser.add_argument("--input", default="docs/composition_measurement.json")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--format", default="pdf", choices=["pdf", "png"])
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"ds_production_composition.{args.format}")
    composition_figure(data).savefig(path, bbox_inches="tight", dpi=170)
    print(path)


if __name__ == "__main__":
    main()
