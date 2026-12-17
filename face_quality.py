"""Face quality & head-pose (yaw) estimation from 5 SCRFD landmarks + aligned face."""
from __future__ import annotations

import math

import cv2
import numpy as np

TARGET_YAW_BINS: tuple[int, int, int] = (-15, 0, 15)
YAW_BIN_TOLERANCE_DEG: float = 6.0

# Anthropometric eye-width to nose-protrusion ratio calibrated for perspective
# webcam distance (~60-80 cm): inter-pupillary ~63 mm, effective nose depth ~30.5 mm.
_YAW_GEOM_GAIN: float = 63.0 / 30.5


def estimate_yaw_deg(kps: np.ndarray) -> float:
    """Estimate head yaw in degrees from 5 SCRFD landmarks.

    Landmark order: [left_eye, right_eye, nose, left_mouth, right_mouth] in image coords.
    Sign convention:
      - Negative (< 0): nose shifted toward left side of the image  (target bin -15 deg)
      - Zero     (~ 0): frontal face                                (target bin   0 deg)
      - Positive (> 0): nose shifted toward right side of the image (target bin +15 deg)

    Projecting onto the eye-line unit axis makes the estimate invariant to
    in-plane head roll, face scale, and camera focal length.
    """
    pts = np.asarray(kps, dtype=np.float64)
    if pts.shape != (5, 2):
        raise ValueError(f"Expected 5x2 landmarks, got {pts.shape}.")

    left_eye, right_eye, nose = pts[0], pts[1], pts[2]
    eye_vec = right_eye - left_eye
    eye_dist = float(np.linalg.norm(eye_vec))
    if eye_dist < 1e-6:
        return 0.0

    u_eye = eye_vec / eye_dist
    eye_mid = 0.5 * (left_eye + right_eye)
    dx = float(np.dot(nose - eye_mid, u_eye))
    yaw_rad = math.atan(_YAW_GEOM_GAIN * (dx / eye_dist))
    return float(math.degrees(yaw_rad))


def match_yaw_bin(
    yaw_deg: float,
    target_bins: tuple[int, ...] = TARGET_YAW_BINS,
    tolerance_deg: float = YAW_BIN_TOLERANCE_DEG,
) -> int | None:
    """Return the matching target pose bin (-15, 0, +15) if yaw is within tolerance."""
    best_bin: int | None = None
    best_err = float("inf")
    for b in target_bins:
        err = abs(yaw_deg - float(b))
        if err <= tolerance_deg and err < best_err:
            best_bin = b
            best_err = err
    return best_bin


def compute_sharpness(aligned_bgr_112: np.ndarray) -> float:
    """Compute Laplacian variance on the 112x112 aligned face (sharpness_score in Task 3)."""
    gray = cv2.cvtColor(aligned_bgr_112, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
