"""Final panorama pipeline selected from experiments E1a-E9.

Run: python final_panorama.py
Existing baseline and experiment outputs are not modified.
"""

import numpy as np

import panorama as P
import experiments as E
from main import SET1_FRAMES, SET2_FRAMES, RESULTS


OUTPUT = RESULTS / "final"


def create_panorama(images, pairs):
    """Chain, warp and blend using the selected final settings."""
    pair_H = [pair["H"] for pair in pairs]

    if any(H is None for H in pair_H):
        raise RuntimeError("Incomplete pairwise homography chain")

    global_H, ref = P.chain_homographies(
        pair_H, reference="middle"
    )

    size, offset = P.compute_canvas_bounds(images, global_H)
    P._check_canvas(size)

    # Translate reference coordinates into the canvas.
    T = np.array([
        [1, 0, offset[0]],
        [0, 1, offset[1]],
        [0, 0, 1]
    ], dtype=float)

    mosaic = np.zeros((size[1], size[0], 3), dtype=np.float32)
    mask = np.zeros((size[1], size[0]), dtype=bool)

    for image, H in zip(images, global_H):
        H_to_canvas = P._normalize_H(T @ H)

        warped, valid = P.inverse_warp(
            image, H_to_canvas, size,
            interpolation="bilinear"
        )

        mosaic, mask = P.alpha_blend(
            mosaic, mask, warped, valid,
            band_width=50
        )

    print(f"Reference frame: {ref}")
    print(f"Canvas size: {size[0]} x {size[1]}")

    return np.clip(np.rint(mosaic), 0, 255).astype(np.uint8)

def run_set(name, frame_dir):
    """Apply the same final settings to one extracted frame sequence."""
    print(f"\n[{name}] {frame_dir}")
    images = E.load_frames(frame_dir)

    features = [
        P.extract_features(
            image,
            detector="sift",
            interpolate_bins=False,
            clip_descriptor=True
        )
        for image in images
    ]

    # Existing helper uses normalized DLT, all-inlier refit,
    # 500 RANSAC iterations, 3 px threshold, seed=42+i.
    pairs = P.estimate_pairwise_homographies(features, ratio=0.75)

    rows = []
    for pair in pairs:
        a, b = pair["frames"]
        count = len(pair["source"])
        mask = pair["inlier_mask"]
        success = pair["H"] is not None

        inliers = int(mask.sum()) if success else None
        ratio = inliers / count if success and count else None
        mean_error = None

        if success and inliers:
            errors = P.reprojection_error(
                pair["H"], pair["source"][mask], pair["target"][mask]
            )
            mean_error = float(errors.mean())

        rows.append({
            "pair": f"{a}-{b}",
            "keypoints_source": len(features[a][0]),
            "keypoints_target": len(features[b][0]),
            "matches": count,
            "inliers": inliers,
            "inlier_ratio": ratio,
            "mean_inlier_error_px": mean_error,
            "homography_status": "estimated" if success else "failed"
        })

    # Save matching statistics before attempting canvas construction.
    stats_path = OUTPUT / f"{name}_matches.csv"
    E.save_csv(stats_path, rows)
    print(f"Matching statistics: {stats_path}")

    image_path = OUTPUT / f"{name}_panorama.png"
    try:
        panorama = create_panorama(images, pairs)
    except (RuntimeError, ValueError, MemoryError, np.linalg.LinAlgError) as error:
        # Do not leave a previous final panorama looking like a new result.
        image_path.unlink(missing_ok=True)
        print(f"Panorama generation failed: {error}")
        return

    E.save_image(image_path, panorama)
    print(f"Panorama saved: {image_path}")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    run_set("set1", SET1_FRAMES)
    run_set("set2", SET2_FRAMES)


if __name__ == "__main__":
    main()
