
"""
mark_points.py
Manual correspondence annotation for E3 and E7.

Usage:
    python mark_points.py E3
    python mark_points.py E7

Controls:
    Left click  : Select a point
    Right click : Undo the last point
    Backspace   : Undo the last point
    Enter       : Confirm the current pair
    Close       : Cancel annotation
"""

import argparse
import json

import cv2
import matplotlib.pyplot as plt

import experiments as E

from main import (
    SET1_FRAMES,
    EVERY5_FRAMES,
    CHECKPOINTS,
    E7_REFERENCE
)


# ============================================================
# 1. MANUAL POINT SELECTION
# ============================================================

def mark_pair(image1, image2, number1, number2, exact=True):
    """
    Mark corresponding points in two images.

    E3: exactly five correspondences
    E7: at least five correspondences

    Returns:
        [[x1, y1, x2, y2], ...]
    """

    fig, axes = plt.subplots(
        1, 2,
        figsize=(15, 7)
    )

    images = [image1, image2]

    for ax, image, number in zip(
        axes,
        images,
        [number1, number2]
    ):

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        ax.imshow(rgb)
        ax.set_title(f"Frame {number}")
        ax.axis("off")

    clicks = []
    artists = []
    confirmed = False

    def update_title():

        pair_count = len(clicks) // 2

        if exact and pair_count == 5:

            message = "5/5 pairs - Press Enter to confirm"

        else:

            side = (
                "LEFT"
                if len(clicks) % 2 == 0
                else "RIGHT"
            )

            message = (
                f"Point {pair_count + 1}: "
                f"Click {side} image"
            )

            if not exact and pair_count >= 5:

                message += " | Enter to confirm"

        fig.suptitle(
            f"Frame {number1} - {number2}\n"
            f"{message}",
            fontsize=14
        )

        fig.canvas.draw_idle()

    def undo():

        if not clicks:
            return

        clicks.pop()

        marker, label = artists.pop()

        marker.remove()
        label.remove()

        update_title()

    def on_click(event):

        # Right click: undo
        if event.button == 3:

            undo()
            return

        # Accept only left clicks.
        if event.button != 1:
            return

        # E3 requires exactly five pairs.
        if exact and len(clicks) >= 10:
            return

        # Alternate between left and right images.
        side = len(clicks) % 2

        if event.inaxes != axes[side]:
            return

        if event.xdata is None or event.ydata is None:
            return

        x = float(event.xdata)
        y = float(event.ydata)

        h, w = images[side].shape[:2]

        if not (0 <= x <= w - 1 and 0 <= y <= h - 1):
            return

        # Store the clicked image coordinates.
        clicks.append((x, y))

        number = (len(clicks) + 1) // 2

        # Display the selected point and its number.
        marker, = axes[side].plot(
            x, y,
            marker="+",
            color="red",
            markersize=12,
            markeredgewidth=2,
            linestyle="none"
        )

        label = axes[side].annotate(
            str(number),
            (x, y),
            xytext=(7, 7),
            textcoords="offset points",
            color="yellow",
            fontsize=12,
            fontweight="bold"
        )

        artists.append((marker, label))

        print(
            f"Point {number}, "
            f"Frame {[number1, number2][side]}: "
            f"({x:.2f}, {y:.2f})"
        )

        update_title()

    def on_key(event):

        nonlocal confirmed

        if event.key == "backspace":

            undo()

        elif event.key == "enter":

            # Every correspondence must have two points.
            if len(clicks) % 2 != 0:

                print("Complete the current correspondence.")
                return

            if len(clicks) < 10:

                print("At least five correspondences required.")
                return

            confirmed = True

            plt.close(fig)

    fig.canvas.mpl_connect(
        "button_press_event",
        on_click
    )

    fig.canvas.mpl_connect(
        "key_press_event",
        on_key
    )

    update_title()

    fig.tight_layout(
        rect=(0, 0, 1, 0.90)
    )

    plt.show(block=True)

    # Closing the window without Enter cancels annotation.
    if not confirmed:

        raise SystemExit(
            "Annotation cancelled. JSON was not saved."
        )

    # Convert alternating clicks into correspondence rows.
    points = []

    for i in range(0, len(clicks), 2):

        x1, y1 = clicks[i]
        x2, y2 = clicks[i + 1]

        points.append([
            x1, y1, x2, y2
        ])

    return points


# ============================================================
# 2. MARK A SEQUENCE OF FRAME PAIRS
# ============================================================

def mark_chain(images, numbers, exact=True):
    """Mark correspondences between consecutive selected images."""

    data = {}

    for i in range(len(images) - 1):

        a = numbers[i]
        b = numbers[i + 1]

        print(f"\nMarking frame pair {a}-{b}")

        points = mark_pair(
            images[i],
            images[i + 1],
            a,
            b,
            exact=exact
        )

        data[f"{a}-{b}"] = points

        print(
            f"Pair {a}-{b}: "
            f"{len(points)} correspondences confirmed"
        )

    return data


def save_points(path, data):
    """Save manually marked correspondences as JSON."""

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=4
        )

    print(f"\nSaved: {path}")


# ============================================================
# 3. E3 CHECK POINTS
# ============================================================

def mark_e3():

    # Uses the current SET1_FRAMES defined in main.py.
    images = E.load_frames(SET1_FRAMES)

    numbers = list(
        range(len(images))
    )

    print(f"Frame directory: {SET1_FRAMES}")
    print(f"Number of images: {len(images)}")
    print(f"Adjacent pairs: {len(images) - 1}")
    print("Select exactly five correspondences per pair.")

    data = mark_chain(
        images,
        numbers,
        exact=True
    )

    save_points(
        CHECKPOINTS,
        data
    )


# ============================================================
# 4. E7 MANUAL REFERENCE CHAIN
# ============================================================

def mark_e7():

    # Reuse the same frame mapping and common endpoint
    # calculation as experiment_e7().
    frame_index, common_end = E.load_e7_frames(
        EVERY5_FRAMES
    )

    print(f"Frame directory: {EVERY5_FRAMES}")
    print(f"First original frame: 0")
    print(f"Common final frame: {common_end}")
    print("Available frames: multiples of 5")
    print("Select at least five correspondences per pair.")

    # The user selects the manual reference frames.
    print(
        "\nEnter reference frame numbers "
        "separated by spaces."
    )

    numbers = [
        int(value)
        for value in input("Reference frames: ").split()
    ]

    if len(numbers) < 2:

        raise ValueError(
            "At least two reference frames are required"
        )

    if numbers[0] != 0 or numbers[-1] != common_end:

        raise ValueError(
            f"Reference chain must start at 0 "
            f"and end at {common_end}"
        )

    if any(
        a >= b
        for a, b in zip(numbers[:-1], numbers[1:])
    ):

        raise ValueError(
            "Frame numbers must be in increasing order"
        )

    if any(
        number not in frame_index
        for number in numbers
    ):

        raise ValueError(
            "Some selected frames were not extracted"
        )

    images = [
        E.read_image(
            EVERY5_FRAMES
            / frame_index[number]["file"]
        )
        for number in numbers
    ]

    data = mark_chain(
        images,
        numbers,
        exact=False
    )

    save_points(
        E7_REFERENCE,
        data
    )


# ============================================================
# 5. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Manual correspondence annotation"
    )

    parser.add_argument(
        "experiment",
        choices=["E3", "E7"]
    )

    args = parser.parse_args()

    if args.experiment == "E3":

        mark_e3()

    else:

        mark_e7()


if __name__ == "__main__":
    main()
