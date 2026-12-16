
"""
main.py
Computer Vision Term Project

Usage:
    python main.py --panorama
    python main.py --experiment E1a
    python main.py --experiment E1b-baseline
    python main.py --experiment E1b
    python main.py --experiment E2
    ...
    python main.py --experiment E9
"""

import argparse
from pathlib import Path

import panorama as P
import experiments as E


# ============================================================
# 0. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data"
RESULTS = ROOT / "results"

SET1_FRAMES = DATA / "set1_frames_75"
SET2_FRAMES = DATA / "set2_frames_80"
EVERY5_FRAMES = DATA / "every_5_frames"

CHECKPOINTS = DATA / "check_points.json"
E7_REFERENCE = DATA / "e7_reference_points.json"


# ============================================================
# 1. COMMAND-LINE ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Computer Vision Term Project"
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--panorama",
        action="store_true",
        help="Generate the Set 1 panorama"
    )

    group.add_argument(
        "--experiment",
        choices=[
            "E1a",
            "E1b-baseline",
            "E1b",
            "E2",
            "E3",
            "E4",
            "E5",
            "E6",
            "E7",
            "E8",
            "E9"
        ],
        help="Run one comparison experiment"
    )

    return parser.parse_args()


# ============================================================
# 2. MAIN
# ============================================================

def main():

    args = parse_args()

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Generate the Set 1 panorama
    # --------------------------------------------------------

    if args.panorama:

        images = E.load_frames(SET1_FRAMES)

        panorama, details = P.stitch_panorama(
            images,
            reference="middle"
        )

        path = RESULTS / "panorama_set1.png"

        E.save_image(
            path,
            panorama
        )

        print(f"Reference frame: {details['reference']}")
        print(f"Canvas size: {details['canvas_size']}")
        print(f"Panorama saved: {path}")

        return

    # --------------------------------------------------------
    # Run the selected experiment
    # --------------------------------------------------------

    name = args.experiment

    print(f"Running {name}...")

    if name == "E1a":

        rows = E.experiment_e1a(
            SET1_FRAMES,
            checkpoint_json=CHECKPOINTS,
            output_dir=RESULTS
        )

    elif name == "E1b-baseline":

        rows = E.experiment_e1b(
            SET1_FRAMES,
            output_dir=RESULTS,
            baseline_only=True
        )

    elif name == "E1b":

        rows = E.experiment_e1b(
            SET1_FRAMES,
            output_dir=RESULTS,
            baseline_only=False
        )

    elif name == "E2":

        rows = E.experiment_e2(
            SET1_FRAMES,
            output_dir=RESULTS
        )

    elif name == "E3":

        rows = E.experiment_e3(
            SET1_FRAMES,
            checkpoint_json=CHECKPOINTS,
            output_dir=RESULTS
        )

    elif name == "E4":

        rows = E.experiment_e4(
            SET1_FRAMES,
            output_dir=RESULTS
        )

    elif name == "E5":

        rows = E.experiment_e5(
            SET1_FRAMES,
            output_dir=RESULTS,
            pair_index=0
        )

    elif name == "E6":

        rows = E.experiment_e6(
            SET1_FRAMES,
            output_dir=RESULTS,
            pair_index=0
        )

    elif name == "E7":

        rows = E.experiment_e7(
            EVERY5_FRAMES,
            reference_json=E7_REFERENCE,
            output_dir=RESULTS
        )

    elif name == "E8":

        rows = E.experiment_e8(
            SET1_FRAMES,
            output_dir=RESULTS
        )

    elif name == "E9":

        rows = E.experiment_e9(
            SET2_FRAMES,
            output_dir=RESULTS
        )

    # --------------------------------------------------------
    # Report execution completion
    # --------------------------------------------------------

    folder_name = name

    if name == "E1b-baseline":
        folder_name = "E1b"

    print(f"Execution finished: {name}")
    print(f"Result rows: {len(rows)}")
    print(f"Output folder: {RESULTS / folder_name}")


if __name__ == "__main__":
    main()
