
"""
review_matches.py

Blind manual evaluation of adjacent-frame matches.

Randomly sample 100 matches from each detector
and shuffle them before manual evaluation.

Controls:
    1 : Correct
    0 : Incorrect
    2 : Uncertain

Usage:
    python review_matches.py
"""

import csv

import cv2
import numpy as np
import matplotlib.pyplot as plt

from main import E, SET1_FRAMES, RESULTS


# ============================================================
# PARAMETERS
# ============================================================

SAMPLES_PER_DETECTOR = 100
SEED = 42
RADIUS = 80

INPUT_CSV = (
    RESULTS / "E1a" / "adjacent_matches.csv"
)

OUTPUT_CSV = (
    RESULTS / "E1a" / "manual_review.csv"
)


# ============================================================
# 1. RANDOM SAMPLING
# ============================================================

def load_samples():

    with open(
        INPUT_CSV,
        encoding="utf-8-sig",
        newline=""
    ) as f:

        rows = list(csv.DictReader(f))

    rng = np.random.default_rng(SEED)

    samples = []

    for detector in ("harris", "sift"):

        candidates = [
            row for row in rows
            if row["detector"] == detector
        ]

        count = min(
            SAMPLES_PER_DETECTOR,
            len(candidates)
        )

        indices = rng.choice(
            len(candidates),
            size=count,
            replace=False
        )

        for i in indices:

            row = candidates[i]

            # Keep only the information required
            # for manual correspondence evaluation.
            # Do not retain the previous H-based labels.
            samples.append({
                "detector": row["detector"],
                "pair": row["pair"],
                "match_index": int(row["match_index"]),
                "x1": float(row["x1"]),
                "y1": float(row["y1"]),
                "x2": float(row["x2"]),
                "y2": float(row["y2"])
            })

    # Mix Harris and SIFT samples.
    rng.shuffle(samples)

    return samples


# ============================================================
# 2. MANUAL REVIEW
# ============================================================

def review_samples(images, samples):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9)
    )

    index = 0

    columns = [
        "sample_number",
        "detector",
        "pair",
        "match_index",
        "x1",
        "y1",
        "x2",
        "y2",
        "manual_correct"
    ]

    # Use a new file to preserve existing review results.
    with open(
        OUTPUT_CSV,
        "x",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=columns
        )

        writer.writeheader()

        def display_sample():

            row = samples[index]

            a, b = map(
                int,
                row["pair"].split("-")
            )

            points = [
                (a, row["x1"], row["y1"]),
                (b, row["x2"], row["y2"])
            ]

            for j, (frame, x, y) in enumerate(points):

                image = images[frame]

                rgb = cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                )

                # Top row: full images
                ax = axes[0, j]

                ax.clear()
                ax.imshow(rgb)

                ax.plot(
                    x, y,
                    "r+",
                    markersize=14,
                    markeredgewidth=2
                )

                ax.set_title(f"Frame {frame}")
                ax.axis("off")

                # Bottom row: enlarged regions
                ax = axes[1, j]

                ax.clear()
                ax.imshow(rgb)

                ax.set_xlim(
                    x - RADIUS,
                    x + RADIUS
                )

                ax.set_ylim(
                    y + RADIUS,
                    y - RADIUS
                )

                ax.plot(
                    x, y,
                    "r+",
                    markersize=14,
                    markeredgewidth=2
                )

                ax.set_title("Enlarged region")
                ax.axis("off")

            fig.suptitle(
                f"Sample {index + 1} / {len(samples)}\n"
                "1: Correct    "
                "0: Incorrect    "
                "2: Uncertain",
                fontsize=14
            )

            fig.canvas.draw_idle()

        def on_key(event):

            nonlocal index

            if event.key not in ("1", "0", "2"):
                return

            if index >= len(samples):
                return

            row = samples[index]

            writer.writerow({
                "sample_number": index + 1,
                **row,
                "manual_correct": int(event.key)
            })

            # Save every judgment immediately.
            f.flush()

            index += 1

            if index == len(samples):

                plt.close(fig)

            else:

                display_sample()

        fig.canvas.mpl_connect(
            "key_press_event",
            on_key
        )

        display_sample()

        fig.tight_layout(
            rect=(0, 0, 1, 0.92)
        )

        plt.show(block=True)

    print(
        f"Reviewed samples: "
        f"{index}/{len(samples)}"
    )

    print(f"Saved: {OUTPUT_CSV}")


# ============================================================
# 3. MAIN
# ============================================================

def main():

    if OUTPUT_CSV.exists():

        print("manual_review.csv already exists.")
        print("Rename or move it before starting a new review.")
        return

    samples = load_samples()

    if not samples:

        print("No matches available.")
        return

    images = E.load_frames(SET1_FRAMES)

    print(f"Total samples: {len(samples)}")
    print("1: Correct / 0: Incorrect / 2: Uncertain")

    review_samples(images, samples)


if __name__ == "__main__":
    main()
