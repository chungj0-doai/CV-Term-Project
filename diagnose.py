from main import P, E, SET1_FRAMES, RESULTS

def print_projection(image, H):
    """Print projected corners and homogeneous denominators."""

    import numpy as np

    corners = P.image_corners(image)

    denominator = (
        corners @ H[2, :2] + H[2, 2]
    )

    projected = P.apply_homography(H, corners)

    names = [
        "Top-left",
        "Top-right",
        "Bottom-right",
        "Bottom-left"
    ]

    for name, xy, w, uv in zip(
        names, corners, denominator, projected
    ):
        print(
            f"{name:13s}: "
            f"({xy[0]:8.2f}, {xy[1]:8.2f}) "
            f"-> ({uv[0]:12.2f}, {uv[1]:12.2f}), "
            f"w = {w:+.8e}"
        )

    valid = (
        np.all(denominator > P.EPS)
        or np.all(denominator < -P.EPS)
    )

    print("Horizon check:", "PASS" if valid else "FAIL")


def diagnose_set1():

    import numpy as np

    np.set_printoptions(
        precision=8,
        suppress=False
    )

    images = E.load_frames(SET1_FRAMES)

    print("=" * 60)
    print("SET 1 DIAGNOSTICS")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Feature detection and description
    # --------------------------------------------------------

    features = []

    print("\n[1] Feature extraction")

    for i, image in enumerate(images):

        keypoints, descriptors = P.extract_features(
            image
        )

        features.append(
            (keypoints, descriptors)
        )

        print(
            f"Frame {i}: "
            f"size={image.shape[1]}x{image.shape[0]}, "
            f"keypoints={len(keypoints)}, "
            f"descriptors={descriptors.shape}"
        )

    # --------------------------------------------------------
    # 2. Matching and RANSAC
    # --------------------------------------------------------

    pairs = P.estimate_pairwise_homographies(
        features
    )

    print("\n[2] Matching and pairwise homographies")

    for i, pair in enumerate(pairs):

        H = pair["H"]
        mask = pair["inlier_mask"]

        matches = len(pair["source"])

        print("\n" + "-" * 60)
        print(f"Pair {i} -> {i + 1}")
        print(f"Matches: {matches}")

        if H is None:

            print("RANSAC: FAILED")
            continue

        inliers = int(mask.sum())
        ratio = inliers / matches

        errors = P.reprojection_error(
            H,
            pair["source"][mask],
            pair["target"][mask]
        )

        print(f"Inliers: {inliers}")
        print(f"Inlier ratio: {ratio:.2%}")

        print(
            f"Mean inlier error: "
            f"{errors.mean():.4f} px"
        )

        print("Homography:")
        print(H)

        # Check the individual pairwise homography.
        print(f"\nFrame {i} projected into frame {i + 1}")

        print_projection(
            images[i],
            H
        )

        # Check the opposite projection as well.
        print(f"\nFrame {i + 1} projected into frame {i}")

        inverse_H = P._normalize_H(
            np.linalg.inv(H)
        )

        print_projection(
            images[i + 1],
            inverse_H
        )

    # --------------------------------------------------------
    # 3. Homography chaining
    # --------------------------------------------------------

    pair_H = [
        pair["H"]
        for pair in pairs
    ]

    if any(H is None for H in pair_H):

        print("\nCannot chain: a pairwise model failed.")
        return

    global_H, ref = P.chain_homographies(
        pair_H,
        reference="middle"
    )

    print("\n[3] Homography chaining")
    print(f"Reference frame: {ref}")

    for i, H in enumerate(global_H):

        print(f"\nFrame {i} -> Reference {ref}")
        print(H)

    # --------------------------------------------------------
    # 4. Project image corners
    # --------------------------------------------------------

    print("\n[4] Global corner projections")

    for i, H in enumerate(global_H):

        print("\n" + "-" * 60)
        print(f"Frame {i} -> Reference {ref}")

        print_projection(
            images[i],
            H
        )

    print("\nDiagnostics finished.")
    print("Canvas allocation and warping were not executed.")

if __name__ == "__main__":
    diagnose_set1()