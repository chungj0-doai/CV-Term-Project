"""Regenerate E8 figures from existing results.csv without rerunning E8."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_e8(csv_path, output_path):
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    references = ("first", "middle")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3))

    def draw(ax, labels, values, decimals):
        x = np.arange(len(labels))
        valid = np.isfinite(values)
        bars = ax.bar(x[valid], values[valid], width=0.6,
                      color="#2878B5")
        ax.bar_label(bars, fmt=f"%.{decimals}f", padding=5)
        ax.set_xticks(x, labels)
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_ylim(0, max([1.0] + values[valid].tolist()) * 1.20)
        for i in x[~valid]:
            ax.text(i, 0.48, "N/A\n(Invalid Projection)",
                    transform=ax.get_xaxis_transform(),
                    ha="center", va="center", fontsize=10,
                    color="#555555")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)

    def number(value):
        return float(value) if value.strip() else np.nan

    # Area stretch: preserve valid measurements even if canvas is invalid.
    ordered = [row for ref in references for row in rows
               if row["reference"] == ref]
    labels = [f'{r["reference"]}\nframe {r["end_frame"]}' for r in ordered]
    stretch = np.array([number(r["area_stretch"]) for r in ordered])
    draw(axes[0], labels, stretch, 4)
    axes[0].axhline(1, linestyle="--", color="#2878B5", alpha=0.8)
    axes[0].set(title="End-frame area stretch",
                ylabel="Projected area / original area")

    # Canvas: one value per reference, not one per end frame.
    canvas = []
    for ref in references:
        measured = [number(r["canvas_pixels"]) for r in rows
                    if r["reference"] == ref and r["status"] == "measured"
                    and r["canvas_pixels"].strip()]
        canvas.append(measured[0] / 1e6 if measured else np.nan)
    draw(axes[1], references, np.array(canvas), 4)
    axes[1].set(title="Canvas size", ylabel="Canvas area (million pixels)")

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.text(0.5, 0.02, "N/A = no valid measurement; not zero.",
             ha="center", fontsize=10, color="#555555")
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "results" / "E8"
    plot_e8(folder / "results.csv", folder / "figure.png")
    print("E8 figure regenerated.")
