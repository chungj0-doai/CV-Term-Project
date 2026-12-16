
"""
panorama.py
Computer Vision Term Project

Pipeline structure reference:
https://github.com/Charu-Sinha/cv_panorama_stitching

SIFT baseline:
Computer Vision - Lecture 6, pp. 86-91
Computer Vision Term Project, Section 2.2

SIFT improvement candidates:
Lowe (2004), Distinctive Image Features from
Scale-Invariant Keypoints

New implementation using NumPy.
OpenCV is used only for color conversion.

Coordinate convention:
    Points are represented as (x, y).
    H maps source coordinates to target coordinates.
"""

import cv2
import numpy as np


# ============================================================
# PARAMETERS
# ============================================================

EPS = 1e-12

# Harris
HARRIS_K = 0.04
HARRIS_SIGMA = 1.4
HARRIS_THRESHOLD = 0.01
NMS_RADIUS = 3

# SIFT
OCTAVES = 3
SCALES = 3
BASE_SIGMA = 1.6
INPUT_SIGMA = 0.5       # Assumed input blur, not measured
CONTRAST_THRESHOLD = 0.012
MAX_POINTS = 1000

# Default matching and RANSAC parameters
DEFAULT_RATIO = 0.75
DEFAULT_ITERATIONS = 500
DEFAULT_THRESHOLD = 3.0

# Memory management
TILE_ROWS = 128
MAX_CANVAS_PIXELS = 12_000_000


# ============================================================
# 0. BASIC OPERATIONS
# ============================================================

def _gray01(image):
    """Convert an image to grayscale in the range [0, 1]."""

    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gray = image.astype(np.float32)

    if image.dtype == np.uint8:
        gray /= 255.0

    return gray


def _conv1d(image, kernel, axis):
    """Apply a 1D filter along the selected axis."""

    radius = len(kernel) // 2

    padding = [(0, 0)] * image.ndim
    padding[axis] = (radius, radius)

    padded = np.pad(
        image,
        padding,
        mode="reflect"
    )

    result = np.zeros_like(
        image,
        dtype=np.float32
    )

    for i, weight in enumerate(kernel):

        section = [slice(None)] * image.ndim

        section[axis] = slice(
            i,
            i + image.shape[axis]
        )

        result += weight * padded[tuple(section)]

    return result


def _gaussian_blur(gray, sigma):
    """Gaussian smoothing using separable filters."""

    if sigma == 0:
        return gray.copy()

    radius = int(np.ceil(3 * sigma))

    x = np.arange(
        -radius,
        radius + 1,
        dtype=np.float32
    )

    kernel = np.exp(
        -x**2 / (2 * sigma**2)
    )

    kernel /= kernel.sum()

    # Horizontal and vertical filtering
    result = _conv1d(gray, kernel, axis=1)
    result = _conv1d(result, kernel, axis=0)

    return result


def _sobel(gray):
    """Calculate horizontal and vertical gradients."""

    smooth = np.array(
        [1, 2, 1],
        dtype=np.float32
    ) / 4

    derivative = np.array(
        [-1, 0, 1],
        dtype=np.float32
    ) / 2

    gx = _conv1d(
        _conv1d(gray, smooth, 0),
        derivative,
        1
    )

    gy = _conv1d(
        _conv1d(gray, smooth, 1),
        derivative,
        0
    )

    return gx, gy


def _local_maximum(response, radius):
    """Find local maxima in a square neighborhood."""

    h, w = response.shape

    padded = np.pad(
        response,
        radius,
        constant_values=-np.inf
    )

    keep = np.ones(
        (h, w),
        dtype=bool
    )

    for dy in range(-radius, radius + 1):

        for dx in range(-radius, radius + 1):

            if dx == 0 and dy == 0:
                continue

            neighbor = padded[
                radius + dy:radius + dy + h,
                radius + dx:radius + dx + w
            ]

            keep &= response >= neighbor

    return keep


def _sample_nearest(image, x, y):
    """Nearest-neighbor sampling."""

    h, w = image.shape[:2]

    valid = (
        np.isfinite(x) &
        np.isfinite(y) &
        (x >= 0) &
        (x <= w - 1) &
        (y >= 0) &
        (y <= h - 1)
    )

    ix = np.rint(
        np.where(valid, x, 0)
    ).astype(int)

    iy = np.rint(
        np.where(valid, y, 0)
    ).astype(int)

    result = image[iy, ix].astype(np.float32)

    result[~valid] = 0

    return result, valid


def _sample_bilinear(image, x, y):
    """Bilinear interpolation."""

    h, w = image.shape[:2]

    valid = (
        np.isfinite(x) &
        np.isfinite(y) &
        (x >= 0) &
        (x <= w - 1) &
        (y >= 0) &
        (y <= h - 1)
    )

    x = np.where(valid, x, 0)
    y = np.where(valid, y, 0)

    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)

    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    dx = (x - x0).astype(np.float32)
    dy = (y - y0).astype(np.float32)

    # Color images have three channels.
    if image.ndim == 3:
        dx = dx[..., None]
        dy = dy[..., None]

    result = (
        (1 - dx) * (1 - dy) * image[y0, x0]
        + dx * (1 - dy) * image[y0, x1]
        + (1 - dx) * dy * image[y1, x0]
        + dx * dy * image[y1, x1]
    )

    result[~valid] = 0

    return result, valid


# ============================================================
# 1. HARRIS CORNER DETECTOR
# ============================================================

def harris_detector(gray):
    """
    Detect Harris corners at a fixed scale.

    Input:
        Grayscale image in [0, 1]

    Output:
        Keypoints with shape (N, 4)
        [x, y, octave, level]

    Harris uses octave=0 and level=0.
    """

    gx, gy = _sobel(gray)

    # Structure tensor components
    a = _gaussian_blur(
        gx * gx,
        HARRIS_SIGMA
    )

    b = _gaussian_blur(
        gy * gy,
        HARRIS_SIGMA
    )

    c = _gaussian_blur(
        gx * gy,
        HARRIS_SIGMA
    )

    # Harris response
    # R = det(M) - k * trace(M)^2

    response = (
        a * b - c * c
        - HARRIS_K * (a + b)**2
    )

    if response.max() <= 0:
        return np.empty((0, 4))

    # Thresholding and NMS
    keep = (
        response >
        HARRIS_THRESHOLD * response.max()
    )

    keep &= _local_maximum(
        response,
        NMS_RADIUS
    )

    y, x = np.nonzero(keep)

    # Select strongest keypoints
    order = np.argsort(
        response[y, x]
    )[::-1][:MAX_POINTS]

    keypoints = np.column_stack((
        x[order],
        y[order],
        np.zeros((len(order), 2))
    ))

    return keypoints.astype(float)


# ============================================================
# 2. SIFT DETECTOR
# Gaussian Scale Space and DoG
# ============================================================

def _initial_blur(gray):
    """
    Compensate for the assumed blur of the input image.
    """

    sigma = np.sqrt(
        BASE_SIGMA**2 - INPUT_SIGMA**2
    )

    return _gaussian_blur(gray, sigma)


def build_scale_space(gray):
    """
    Build the Gaussian pyramid.

    Each octave contains SCALES + 3 Gaussian images.
    """

    pyramid = []

    base = _initial_blur(gray)

    k = 2 ** (1 / SCALES)

    for octave in range(OCTAVES):

        if min(base.shape) < 16:
            break

        levels = [base]

        for level in range(1, SCALES + 3):

            previous = (
                BASE_SIGMA * k**(level - 1)
            )

            target = (
                BASE_SIGMA * k**level
            )

            # Additional Gaussian blur
            extra = np.sqrt(
                target**2 - previous**2
            )

            blurred = _gaussian_blur(
                levels[-1],
                extra
            )

            levels.append(blurred)

        pyramid.append(levels)

        # Begin next octave at half resolution
        base = levels[SCALES][::2, ::2]

    if len(pyramid) < 2:
        raise ValueError(
            "Image too small for two octaves"
        )

    return pyramid


def sift_detector(pyramid):
    """
    Detect local extrema of Difference of Gaussians.

    Compare each candidate with its 26 neighbors.

    Output:
        [x_original, y_original, octave, level]
    """

    candidates = []

    for octave, levels in enumerate(pyramid):

        # Difference of Gaussians
        dogs = [
            levels[i + 1] - levels[i]
            for i in range(len(levels) - 1)
        ]

        for level in range(1, SCALES + 1):

            # Exclude the outermost image pixels
            center = dogs[level][1:-1, 1:-1]

            h, w = center.shape

            greater = np.ones(
                center.shape,
                dtype=bool
            )

            smaller = np.ones(
                center.shape,
                dtype=bool
            )

            # Compare with 26 neighbors
            for ds in (-1, 0, 1):

                for dy in (-1, 0, 1):

                    for dx in (-1, 0, 1):

                        if ds == dy == dx == 0:
                            continue

                        neighbor = dogs[level + ds][
                            1 + dy:1 + dy + h,
                            1 + dx:1 + dx + w
                        ]

                        greater &= center > neighbor
                        smaller &= center < neighbor

            # Local extrema and contrast threshold
            keep = (
                (greater | smaller)
                & (
                    np.abs(center)
                    >= CONTRAST_THRESHOLD
                )
            )

            y, x = np.nonzero(keep)

            for yy, xx in zip(y, x):

                strength = abs(
                    center[yy, xx]
                )

                # Convert to original image coordinates
                x_original = (xx + 1) * 2**octave
                y_original = (yy + 1) * 2**octave

                candidates.append((
                    strength,
                    x_original,
                    y_original,
                    octave,
                    level
                ))

    # Select strongest DoG extrema
    candidates.sort(
        key=lambda p: p[0],
        reverse=True
    )

    keypoints = [
        p[1:]
        for p in candidates[:MAX_POINTS]
    ]

    return np.array(
        keypoints,
        dtype=float
    ).reshape(-1, 4)


# ============================================================
# 3. SIFT DESCRIPTOR
# 36-bin orientation and 128-dimensional descriptor
# ============================================================

def _orientation(
    gx,
    gy,
    x,
    y,
    scale,
    grid_x,
    grid_y
):
    """
    Determine the dominant gradient orientation.
    Each histogram bin covers 10 degrees.
    """

    vx, _ = _sample_bilinear(
        gx,
        x + scale * grid_x,
        y + scale * grid_y
    )

    vy, _ = _sample_bilinear(
        gy,
        x + scale * grid_x,
        y + scale * grid_y
    )

    magnitude = np.hypot(vx, vy)

    angles = np.mod(
        np.arctan2(vy, vx),
        2 * np.pi
    )

    bins = np.floor(
        angles * 36 / (2 * np.pi)
    ).astype(int) % 36

    hist = np.bincount(
        bins.ravel(),
        weights=magnitude.ravel(),
        minlength=36
    )

    dominant_bin = np.argmax(hist)

    # Use the center of the dominant bin
    angle = (
        (dominant_bin + 0.5)
        * 2 * np.pi / 36
    )

    return angle


def sift_descriptor(
    pyramid,
    keypoints,
    interpolate_bins=False,
    clip_descriptor=False
):
    """
    Create a normalized 128-dimensional descriptor.

    Baseline:
        36-bin dominant orientation
        16 x 16 rotated sampling window
        4 x 4 cells
        8 bins per cell
        L2 normalization

    E1b improvement candidates:
        interpolate_bins
        clip_descriptor

    Returns:
        Retained keypoints
        Descriptors with shape (N, 128)
    """

    # 16 x 16 sampling grid centered at the keypoint
    grid_y, grid_x = np.mgrid[
        -7.5:8.5,
        -7.5:8.5
    ]

    # Assign each sample to one of 16 cells
    cell_y, cell_x = np.indices(
        (16, 16)
    ) // 4

    gradients = {}

    retained = []
    descriptors = []

    for point in keypoints:

        x, y, octave, level = point

        octave = int(octave)
        level = int(level)

        # Reuse gradients of the same Gaussian image
        key = (octave, level)

        if key not in gradients:

            gradients[key] = _sobel(
                pyramid[octave][level]
            )

        gx, gy = gradients[key]

        # Original coordinates -> octave coordinates
        x = x / 2**octave
        y = y / 2**octave

        scale = 2 ** (level / SCALES)

        # Exclude points whose rotated window
        # would extend outside the image.
        margin = 11 * scale + 1

        h, w = gx.shape

        if not (
            margin <= x <= w - 1 - margin
            and
            margin <= y <= h - 1 - margin
        ):
            continue

        # Step 1. Dominant orientation
        angle = _orientation(
            gx,
            gy,
            x,
            y,
            scale,
            grid_x,
            grid_y
        )

        ca = np.cos(angle)
        sa = np.sin(angle)

        # Step 2. Rotate the sampling window
        sx = x + scale * (
            ca * grid_x - sa * grid_y
        )

        sy = y + scale * (
            sa * grid_x + ca * grid_y
        )

        vx, _ = _sample_bilinear(
            gx,
            sx,
            sy
        )

        vy, _ = _sample_bilinear(
            gy,
            sx,
            sy
        )

        magnitude = np.hypot(vx, vy)

        # Step 3. Relative gradient orientations
        relative = np.mod(
            np.arctan2(vy, vx) - angle,
            2 * np.pi
        )

        position = (
            relative * 8 / (2 * np.pi)
        )

        # Step 4. Construct 4 x 4 x 8 histograms
        hist = np.zeros((4, 4, 8))

        if interpolate_bins:

            # E1b: distribute gradient magnitude
            # between two neighboring orientation bins.

            position = position - 0.5

            lower = np.floor(
                position
            ).astype(int)

            fraction = position - lower

            np.add.at(
                hist,
                (
                    cell_y,
                    cell_x,
                    lower % 8
                ),
                magnitude * (1 - fraction)
            )

            np.add.at(
                hist,
                (
                    cell_y,
                    cell_x,
                    (lower + 1) % 8
                ),
                magnitude * fraction
            )

        else:

            # Baseline: hard histogram assignment
            bins = np.floor(
                position
            ).astype(int) % 8

            np.add.at(
                hist,
                (cell_y, cell_x, bins),
                magnitude
            )

        # Step 5. Merge into a 128-dimensional vector
        vector = hist.ravel()

        norm = np.linalg.norm(vector)

        if norm <= EPS:
            continue

        vector /= norm

        # E1b: clipping and renormalization
        if clip_descriptor:

            vector = np.minimum(
                vector,
                0.2
            )

            vector /= np.linalg.norm(vector)

        retained.append(point)
        descriptors.append(vector)

    retained = np.array(
        retained,
        dtype=float
    ).reshape(-1, 4)

    descriptors = np.array(
        descriptors,
        dtype=np.float32
    ).reshape(-1, 128)

    return retained, descriptors


# ============================================================
# 4. FEATURE MATCHING
# Nearest Neighbor and Ratio Test
# ============================================================

def match_features(
    desc1,
    desc2,
    ratio=DEFAULT_RATIO
):
    """
    Find nearest-neighbor descriptor matches.

    ratio=None disables the ratio test.

    Returns:
        matches: (N, 2) index pairs
        distances: descriptor distances
    """

    if (
        len(desc1) == 0
        or len(desc2) == 0
        or (
            ratio is not None
            and len(desc2) < 2
        )
    ):
        return (
            np.empty((0, 2), dtype=int),
            np.empty(0)
        )

    a = desc1.astype(np.float64)
    b = desc2.astype(np.float64)

    # Squared Euclidean distance:
    # ||a-b||^2 = ||a||^2 + ||b||^2 - 2*a*b

    distances2 = (
        np.sum(a * a, axis=1)[:, None]
        + np.sum(b * b, axis=1)[None, :]
        - 2 * (a @ b.T)
    )

    distances2 = np.maximum(
        distances2,
        0
    )

    # Sort neighbors by distance
    order = np.argsort(
        distances2,
        axis=1
    )

    i = np.arange(len(a))

    # Nearest neighbor
    j = order[:, 0]

    if ratio is not None:

        # Second nearest neighbor
        second = order[:, 1]

        keep = (
            distances2[i, j]
            < ratio**2 * distances2[i, second]
        )

        i = i[keep]
        j = j[keep]

    matches = np.column_stack((i, j))

    distances = np.sqrt(
        distances2[i, j]
    )

    return matches, distances


# ============================================================
# 5. HOMOGRAPHY
# Normalized DLT and RANSAC
# ============================================================

def _normalize_points(points):
    """
    Normalize coordinates so that their centroid is
    at the origin and their mean distance is sqrt(2).
    """

    center = points.mean(axis=0)

    distance = np.linalg.norm(
        points - center,
        axis=1
    ).mean()

    if distance < EPS:
        raise ValueError("Coincident points")

    s = np.sqrt(2) / distance

    T = np.array([
        [s, 0, -s * center[0]],
        [0, s, -s * center[1]],
        [0, 0, 1]
    ])

    normalized = (
        points - center
    ) * s

    return normalized, T


def _normalize_H(H):
    """
    Normalize the arbitrary scale of a homography.
    """

    norm = np.linalg.norm(H)

    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid homography")

    H = H / norm

    if abs(H[2, 2]) > EPS:
        H = H / H[2, 2]

    return H


def compute_homography(
    source,
    target,
    normalize=True
):
    """
    Estimate a homography using DLT.

    normalize=True:
        Normalized DLT

    normalize=False:
        Unnormalized DLT

    H maps source -> target.
    """

    source = np.asarray(
        source,
        dtype=float
    )

    target = np.asarray(
        target,
        dtype=float
    )

    if (
        source.shape != target.shape
        or source.ndim != 2
        or source.shape[1] != 2
        or len(source) < 4
    ):
        raise ValueError(
            "DLT needs at least four paired (x,y) points"
        )

    # Optional coordinate normalization
    if normalize:

        source, Ts = _normalize_points(source)
        target, Tt = _normalize_points(target)

    else:

        Ts = np.eye(3)
        Tt = np.eye(3)

    # Construct A for A*h = 0
    A = np.zeros(
        (2 * len(source), 9)
    )

    for i, ((x, y), (u, v)) in enumerate(
        zip(source, target)
    ):

        A[2 * i] = [
            -x, -y, -1,
            0, 0, 0,
            u * x, u * y, u
        ]

        A[2 * i + 1] = [
            0, 0, 0,
            -x, -y, -1,
            v * x, v * y, v
        ]

    # An 8 x 9 matrix requires all 9
    # right singular vectors.
    full = A.shape[0] < A.shape[1]

    _, s, vt = np.linalg.svd(
        A,
        full_matrices=full
    )

    # Reject degenerate point configurations.
    tolerance = (
        s[0]
        * max(A.shape)
        * np.finfo(float).eps
    )

    if np.count_nonzero(s > tolerance) < 8:
        raise ValueError("Degenerate DLT sample")

    H = vt[-1].reshape(3, 3)

    # Undo coordinate normalization
    H = (
        np.linalg.inv(Tt)
        @ H
        @ Ts
    )

    H = _normalize_H(H)

    if np.linalg.matrix_rank(H) < 3:
        raise ValueError("Singular homography")

    return H


def apply_homography(H, points):
    """
    Transform 2D points using a homography.
    """

    points = np.asarray(
        points,
        dtype=float
    ).reshape(-1, 2)

    homogeneous = np.column_stack((
        points,
        np.ones(len(points))
    ))

    projected = homogeneous @ H.T

    w = projected[:, 2]

    valid = (
        np.isfinite(projected).all(axis=1)
        & (np.abs(w) > EPS)
    )

    result = np.full(
        (len(points), 2),
        np.nan
    )

    result[valid] = (
        projected[valid, :2]
        / w[valid, None]
    )

    return result


def reprojection_error(H, source, target):
    """
    Calculate the reprojection error of each point.
    """

    projected = apply_homography(
        H,
        source
    )

    return np.linalg.norm(
        projected - target,
        axis=1
    )


def ransac_homography(
    source,
    target,
    iterations=DEFAULT_ITERATIONS,
    threshold=DEFAULT_THRESHOLD,
    normalize=True,
    refit=True,
    seed=42
):
    """
    Estimate homography using four-point RANSAC.

    E3:
        normalize=True/False
        refit=True/False

    E4:
        iterations
        threshold
        seed

    Returns:
        H
        inlier_mask

    Returns (None, None) if estimation fails.
    """

    if len(source) < 4:
        return None, None

    rng = np.random.default_rng(seed)

    best_H = None
    best_mask = None
    best_count = 0

    for _ in range(iterations):

        # Step 1. Select four correspondences
        ids = rng.choice(
            len(source),
            4,
            replace=False
        )

        # Step 2. Compute candidate homography
        try:

            H = compute_homography(
                source[ids],
                target[ids],
                normalize
            )

        except (
            ValueError,
            np.linalg.LinAlgError
        ):
            # Skip degenerate samples.
            continue

        # Step 3. Evaluate all correspondences
        errors = reprojection_error(
            H,
            source,
            target
        )

        mask = (
            np.isfinite(errors)
            & (errors <= threshold)
        )

        count = int(mask.sum())

        # Step 4. Keep the largest consensus set
        if count > best_count:

            best_H = H
            best_mask = mask
            best_count = count

    if best_count < 4:
        return None, None

    # Step 5. Optional refit using all inliers
    if refit:

        try:

            H = compute_homography(
                source[best_mask],
                target[best_mask],
                normalize
            )

        except (
            ValueError,
            np.linalg.LinAlgError
        ):
            return None, None

        errors = reprojection_error(
            H,
            source,
            target
        )

        mask = (
            np.isfinite(errors)
            & (errors <= threshold)
        )

        if mask.sum() < 4:
            return None, None

        return H, mask

    # Return the original four-point model.
    return best_H, best_mask


# ============================================================
# 6. HOMOGRAPHY CHAINING AND CANVAS
# ============================================================

def chain_homographies(
    pair_H,
    reference="middle"
):
    """
    Transform all frames into one reference frame.

    pair_H[i] maps frame i -> frame i+1.

    reference:
        "first"
        "middle"

    Returns:
        List of global homographies
        Reference frame index
    """

    count = len(pair_H) + 1

    if reference == "first":

        ref = 0

    elif reference == "middle":

        ref = count // 2

    else:

        raise ValueError(
            "Reference must be first or middle"
        )

    transforms = [
        np.eye(3)
        for _ in range(count)
    ]

    # Frames before the reference
    for i in range(ref - 1, -1, -1):

        H = (
            transforms[i + 1]
            @ pair_H[i]
        )

        transforms[i] = _normalize_H(H)

    # Frames after the reference
    for i in range(ref + 1, count):

        H = (
            transforms[i - 1]
            @ np.linalg.inv(pair_H[i - 1])
        )

        transforms[i] = _normalize_H(H)

    return transforms, ref


def image_corners(image):
    """Return the four image corners in (x,y) order."""

    h, w = image.shape[:2]

    return np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ], dtype=float)


def compute_canvas_bounds(
    images,
    global_H
):
    """
    Calculate the canvas enclosing all projected images.

    Returns:
        canvas_size: (width, height)
        offset: (tx, ty)
    """

    if len(images) != len(global_H) or not images:

        raise ValueError(
            "One homography per image is required"
        )

    corners = []

    for image, H in zip(images, global_H):

        xy = image_corners(image)

        # Check for a projective horizon crossing
        # within the image boundaries.

        denominator = (
            xy @ H[2, :2]
            + H[2, 2]
        )

        if not (
            np.all(denominator > EPS)
            or np.all(denominator < -EPS)
        ):
            raise ValueError(
                "Image crosses the projective horizon"
            )

        projected = apply_homography(
            H,
            xy
        )

        if not np.isfinite(projected).all():

            raise ValueError(
                "Invalid projected corners"
            )

        corners.append(projected)

    corners = np.concatenate(corners)

    low = np.floor(
        corners.min(axis=0)
    )

    high = np.ceil(
        corners.max(axis=0)
    )

    size = tuple(
        int(v) for v in high - low + 1
    )

    offset = tuple(
        int(v) for v in -low
    )

    return size, offset


# ============================================================
# 7. WARPING
# Forward / Inverse, Nearest / Bilinear
# ============================================================

def _inverse_tiles(H, canvas_size):
    """
    Map canvas pixels back to the source image.

    Process 128 rows at a time to limit memory usage.

    Used by inverse_warp and count_warp_holes.
    """

    w, h = canvas_size

    inv_H = _normalize_H(
        np.linalg.inv(H)
    )

    for start in range(0, h, TILE_ROWS):

        stop = min(
            start + TILE_ROWS,
            h
        )

        yy, xx = np.mgrid[
            start:stop,
            0:w
        ]

        xy = np.column_stack((
            xx.ravel(),
            yy.ravel()
        ))

        source = apply_homography(
            inv_H,
            xy
        )

        x = source[:, 0].reshape(xx.shape)
        y = source[:, 1].reshape(xx.shape)

        yield slice(start, stop), x, y


def _check_canvas(canvas_size):
    """Prevent excessive memory allocation."""

    pixels = (
        canvas_size[0]
        * canvas_size[1]
    )

    if pixels > MAX_CANVAS_PIXELS:

        raise MemoryError(
            "Canvas exceeds the project memory limit"
        )


def inverse_warp(
    image,
    H_to_canvas,
    canvas_size,
    interpolation="bilinear"
):
    """
    Inverse warping:
        Canvas pixel -> source image position

    Returns:
        Warped BGR image
        Validity mask
    """

    if interpolation not in (
        "nearest",
        "bilinear"
    ):
        raise ValueError("Unknown interpolation")

    _check_canvas(canvas_size)

    w, h = canvas_size

    result = np.zeros(
        (h, w, 3),
        dtype=np.float32
    )

    mask = np.zeros(
        (h, w),
        dtype=bool
    )

    if interpolation == "bilinear":

        sampler = _sample_bilinear

    else:

        sampler = _sample_nearest

    for rows, x, y in _inverse_tiles(
        H_to_canvas,
        canvas_size
    ):

        result[rows], mask[rows] = sampler(
            image,
            x,
            y
        )

    return result, mask


def forward_warp(
    image,
    H_to_canvas,
    canvas_size,
    interpolation="nearest"
):
    """
    Forward warping:
        Source pixel -> canvas position

    Nearest:
        Deposit the pixel at the nearest canvas location.

    Bilinear:
        Distribute the pixel to four neighboring locations.
    """

    if interpolation not in (
        "nearest",
        "bilinear"
    ):
        raise ValueError("Unknown interpolation")

    _check_canvas(canvas_size)

    w, h = canvas_size

    result = np.zeros(
        (h, w, 3),
        dtype=np.float32
    )

    weights = np.zeros(
        (h, w),
        dtype=np.float32
    )

    sh, sw = image.shape[:2]

    for start in range(0, sh, TILE_ROWS):

        stop = min(
            start + TILE_ROWS,
            sh
        )

        yy, xx = np.mgrid[
            start:stop,
            0:sw
        ]

        xy = np.column_stack((
            xx.ravel(),
            yy.ravel()
        ))

        dest = apply_homography(
            H_to_canvas,
            xy
        )

        x = dest[:, 0]
        y = dest[:, 1]

        pixels = image[start:stop].reshape(
            -1, 3
        ).astype(np.float32)

        # Determine destination pixels and weights
        if interpolation == "nearest":

            placements = [(
                np.rint(x),
                np.rint(y),
                np.ones(len(x))
            )]

        else:

            x0 = np.floor(x)
            y0 = np.floor(y)

            dx = x - x0
            dy = y - y0

            placements = [
                (
                    x0,
                    y0,
                    (1 - dx) * (1 - dy)
                ),
                (
                    x0 + 1,
                    y0,
                    dx * (1 - dy)
                ),
                (
                    x0,
                    y0 + 1,
                    (1 - dx) * dy
                ),
                (
                    x0 + 1,
                    y0 + 1,
                    dx * dy
                )
            ]

        # Accumulate pixels on the canvas
        for px, py, weight in placements:

            valid = (
                np.isfinite(px)
                & np.isfinite(py)
                & (px >= 0)
                & (px < w)
                & (py >= 0)
                & (py < h)
                & (weight > 0)
            )

            ix = px[valid].astype(int)
            iy = py[valid].astype(int)

            values = weight[valid].astype(
                np.float32
            )

            np.add.at(
                result,
                (iy, ix),
                pixels[valid] * values[:, None]
            )

            np.add.at(
                weights,
                (iy, ix),
                values
            )

    mask = weights > 0

    # Average pixels when several source pixels
    # contribute to the same canvas pixel.

    np.divide(
        result,
        weights[..., None],
        out=result,
        where=mask[..., None]
    )

    return result, mask


def count_warp_holes(
    mask,
    H_to_canvas,
    source_shape
):
    """
    Count missing pixels inside the geometrically
    projected source image.

    Empty canvas outside the source footprint
    is not counted as a hole.
    """

    h, w = mask.shape

    sh, sw = source_shape[:2]

    holes = 0

    for rows, x, y in _inverse_tiles(
        H_to_canvas,
        (w, h)
    ):

        inside = (
            (x >= 0)
            & (x <= sw - 1)
            & (y >= 0)
            & (y <= sh - 1)
        )

        holes += np.count_nonzero(
            inside & ~mask[rows]
        )

    return int(holes)


# ============================================================
# 8. ALPHA BLENDING
# ============================================================

def alpha_blend(
    image1,
    mask1,
    image2,
    mask2,
    band_width="full"
):
    """
    Blend two canvas-aligned images.

    result = alpha * image1 + (1-alpha) * image2

    band_width:
        0
        10
        50
        200
        "full"

    Returns:
        Blended image
        Combined validity mask
    """

    overlap = mask1 & mask2

    result = np.zeros_like(
        image1,
        dtype=np.float32
    )

    # Initially copy image1
    result[mask1] = image1[mask1]

    # Copy regions covered only by image2
    only2 = mask2 & ~mask1

    result[only2] = image2[only2]

    if overlap.any():

        # Determine horizontal image order.
        columns = np.arange(mask1.shape[1])

        center1 = (
            np.dot(
                mask1.sum(axis=0),
                columns
            ) / mask1.sum()
        )

        center2 = (
            np.dot(
                mask2.sum(axis=0),
                columns
            ) / mask2.sum()
        )

        # Calculate alpha values row by row.
        for y in np.flatnonzero(
            overlap.any(axis=1)
        ):

            xs = np.flatnonzero(
                overlap[y]
            )

            left = xs[0]
            right = xs[-1]

            center = (left + right) / 2

            if band_width == "full":

                # Linear transition across the
                # entire overlap.
                if right == left:

                    alpha = np.full(
                        len(xs),
                        0.5
                    )

                else:

                    alpha = (
                        (right - xs)
                        / (right - left)
                    )

            elif band_width == 0:

                # Hard seam
                alpha = (
                    xs <= center
                ).astype(float)

            else:

                # Linear transition across the
                # specified band width.
                alpha = np.clip(
                    (
                        center
                        + band_width / 2
                        - xs
                    ) / band_width,
                    0,
                    1
                )

            # Reverse blending direction when
            # image1 is to the right of image2.
            if center1 > center2:

                alpha = 1 - alpha

            alpha = alpha[:, None].astype(
                np.float32
            )

            result[y, xs] = (
                alpha * image1[y, xs]
                + (1 - alpha) * image2[y, xs]
            )

    return result, mask1 | mask2


# ============================================================
# 9. PANORAMA PIPELINE
# ============================================================

def extract_features(
    image,
    detector="sift",
    interpolate_bins=False,
    clip_descriptor=False
):
    """
    Select a detector and calculate SIFT descriptors.

    Used by:
        Normal panorama pipeline
        E1a, E1b
        E7 feature reuse
    """

    gray = _gray01(image)

    if detector == "harris":

        points = harris_detector(gray)

        # Harris uses a fixed-scale descriptor image.
        # No full Gaussian pyramid is required.
        pyramid = [[_initial_blur(gray)]]

    elif detector == "sift":

        pyramid = build_scale_space(gray)

        points = sift_detector(pyramid)

    else:

        raise ValueError("Unknown detector")

    return sift_descriptor(
        pyramid,
        points,
        interpolate_bins,
        clip_descriptor
    )


def estimate_pairwise_homographies(
    features,
    ratio=DEFAULT_RATIO
):
    """
    Estimate homographies between adjacent frames.

    Input:
        List of (keypoints, descriptors)

    Output:
        List of pairwise results

    Failed pairs are retained with H=None.
    """

    pairs = []

    for i in range(len(features) - 1):

        k1, d1 = features[i]
        k2, d2 = features[i + 1]

        matches, _ = match_features(
            d1,
            d2,
            ratio
        )

        source = k1[
            matches[:, 0],
            :2
        ]

        target = k2[
            matches[:, 1],
            :2
        ]

        H, mask = ransac_homography(
            source,
            target,
            seed=42 + i
        )

        pairs.append({
            "frames": (i, i + 1),
            "H": H,
            "source": source,
            "target": target,
            "inlier_mask": mask
        })

    return pairs


def stitch_panorama(
    images,
    reference="middle",
    pair_results=None
):
    """
    Create a panorama.

    Default pipeline:
        SIFT detector and baseline descriptor
        Ratio test: 0.75
        Normalized DLT
        RANSAC: 500 iterations, threshold 3 px
        Refit using all inliers
        Inverse warping
        Bilinear interpolation
        Whole-overlap alpha blending

    pair_results can be reused in E8 and E9.
    """

    if len(images) < 2:

        raise ValueError(
            "At least two frames are required"
        )

    # Step 1. Feature extraction and pairwise homographies
    if pair_results is None:

        features = [
            extract_features(image)
            for image in images
        ]

        pair_results = estimate_pairwise_homographies(
            features
        )

    pair_H = [
        pair["H"]
        for pair in pair_results
    ]

    if (
        len(pair_H) != len(images) - 1
        or any(H is None for H in pair_H)
    ):
        raise RuntimeError(
            "Incomplete pairwise homography chain"
        )

    # Step 2. Homography chaining
    global_H, ref = chain_homographies(
        pair_H,
        reference
    )

    # Step 3. Canvas calculation
    size, offset = compute_canvas_bounds(
        images,
        global_H
    )

    _check_canvas(size)

    T = np.array([
        [1, 0, offset[0]],
        [0, 1, offset[1]],
        [0, 0, 1]
    ], dtype=float)

    # Step 4. Initialize the panorama canvas
    mosaic = np.zeros(
        (size[1], size[0], 3),
        dtype=np.float32
    )

    mask = np.zeros(
        mosaic.shape[:2],
        dtype=bool
    )

    # Step 5. Warp and blend each original frame
    for image, H in zip(images, global_H):

        H_to_canvas = _normalize_H(
            T @ H
        )

        warped, valid = inverse_warp(
            image,
            H_to_canvas,
            size
        )

        mosaic, mask = alpha_blend(
            mosaic,
            mask,
            warped,
            valid
        )

    # Step 6. Convert to an output image
    panorama = np.clip(
        np.rint(mosaic),
        0,
        255
    ).astype(np.uint8)

    details = {
        "pair_H": pair_H,
        "global_H": global_H,
        "reference": ref,
        "canvas_size": size,
        "pair_results": pair_results
    }

    return panorama, details
