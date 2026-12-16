
"""
plot_e3.py

Regenerate E3 figures from existing results.csv.
No feature extraction, matching or homography estimation.

Usage:
    python plot_e3.py
"""

import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 0. SETTINGS
# ============================================================

FOLDER = Path(__file__).resolve().parent / "results" / "E3"

CONDITIONS = [
    ("False", "4-point", "Unnormalized\n4-point"),
    ("False", "refit", "Unnormalized\nRefit"),
    ("True", "4-point", "Normalized\n4-point"),
    ("True", "refit", "Normalized\nRefit")
]

COLORS = [
    "#9CA3AF",
    "#4B5563",
    "#93C5FD",
    "#2563EB"
]


def number(value):
    """Read a numerical CSV value. Blank means missing."""

    return float(value) if value.strip() else np.nan


def save(fig, name):

    fig.tight_layout()

    fig.savefig(
        FOLDER / name,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    # ========================================================
    # 1. LOAD EXISTING EXPERIMENT RESULTS
    # ========================================================

    with open(
        FOLDER / "results.csv",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    # Sort pairs by their frame numbers.
    pairs = sorted(
        {row["pair"] for row in rows},
        key=lambda p: tuple(
            map(int, p.split("-"))
        )
    )

    # Access each pair and experimental condition.
    lookup = {
        (
            row["pair"],
            row["normalize"],
            row["model"]
        ): row

        for row in rows
    }

    # Shape: (4 conditions, number of adjacent pairs)
    values = np.array([
        [
            number(
                lookup[pair, normalize, model]["mean_error_px"]
            )
            for pair in pairs
        ]
        for normalize, model, _ in CONDITIONS
    ])

    values[~np.isfinite(values)] = np.nan

    labels = [
        label
        for _, _, label in CONDITIONS
    ]

    # ========================================================
    # 2. OVERALL MEAN ERROR
    # ========================================================

    means = []

    for condition_values in values:

        valid = condition_values[
            np.isfinite(condition_values)
        ]

        mean = (
            float(np.mean(valid))
            if len(valid) > 0
            else np.nan
        )

        means.append(mean)

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bars = ax.bar(
        labels,
        means,
        color=COLORS
    )

    ax.bar_label(
        bars,
        labels=[
            f"{v:.4f}"
            if np.isfinite(v)
            else "N/A"
            for v in means
        ],
        padding=4
    )

    ax.set(
        title="E3: Mean check-point reprojection error",
        ylabel="Mean reprojection error (px)",
        ylim=(
            0,
            max(
                [v for v in means if np.isfinite(v)]
                + [1]
            ) * 1.18
        )
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    save(fig, "figure.png")

    # ========================================================
    # 3. GROUPED BAR CHART BY IMAGE PAIR
    # ========================================================

    fig, ax = plt.subplots(
        figsize=(max(10, len(pairs) * 1.8), 5)
    )

    x = np.arange(len(pairs))
    width = 0.20

    for j, label in enumerate(labels):

        bars = ax.bar(
            x + (j - 1.5) * width,
            values[j],
            width,
            label=label.replace("\n", " "),
            color=COLORS[j]
        )

        ax.bar_label(
            bars,
            labels=[
                f"{v:.2f}"
                if np.isfinite(v)
                else "N/A"
                for v in values[j]
            ],
            padding=3,
            fontsize=8,
            rotation=90
        )

    ax.set_xticks(x, pairs)

    ax.set(
        title="E3: Reprojection error by adjacent pair",
        xlabel="Adjacent frame pair",
        ylabel="Mean reprojection error (px)",
        ylim=(
            0,
            max(
                values[np.isfinite(values)].tolist()
                + [1]
            ) * 1.28
        )
    )

    ax.legend(
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13)
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    save(fig, "figure_by_pair.png")

    # ========================================================
    # 4. CHECK-POINT ERROR HEATMAP
    # Normalized DLT + All-inlier refit
    # ========================================================

    errors = np.array([
        [
            number(
                lookup[
                    pair, "True", "refit"
                ][f"point_{j}_error_px"]
            )
            for j in range(1, 6)
        ]
        for pair in pairs
    ])

    fig, ax = plt.subplots(
        figsize=(8, max(3, len(pairs) * 0.65 + 1.5))
    )

    # Missing measurements must not appear as zero.
    masked = np.ma.masked_invalid(errors)

    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#D1D5DB")

    vmax = max(
        errors[np.isfinite(errors)].tolist()
        + [1]
    )

    heat = ax.imshow(
        masked,
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        aspect="auto"
    )

    # Display numerical errors inside individual cells.
    for i in range(len(pairs)):

        for j in range(5):

            value = errors[i, j]

            label = (
                f"{value:.2f}"
                if np.isfinite(value)
                else "N/A"
            )

            text_color = (
                "white"
                if np.isfinite(value)
                and value > 0.65 * vmax
                else "black"
            )

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color=text_color
            )

    ax.set_xticks(
        np.arange(5),
        [f"Point {j}" for j in range(1, 6)]
    )

    ax.set_yticks(
        np.arange(len(pairs)),
        pairs
    )

    ax.set(
        title="E3: Normalized DLT + All-inlier refit",
        xlabel="Manual check point",
        ylabel="Adjacent frame pair"
    )

    fig.colorbar(
        heat,
        ax=ax,
        label="Reprojection error (px)"
    )

    save(fig, "figure_checkpoints.png")

    print("E3 figures regenerated successfully.")
    print(f"Output directory: {FOLDER}")


if __name__ == "__main__":
    main()
