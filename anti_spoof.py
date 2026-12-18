"""Face anti-spoofing (liveness) with MiniFASNetV2-SE from facenox/face-antispoof-onnx.

Preprocessing follows Facenox commit 2f8dd93 (src/inference/preprocess.py): square crop
centered on the detector bbox, expanded 1.5x, reflect-padded at image borders, resized to
128x128, RGB, CHW, /255 without mean/std. Output logits: index 0 = real, index 1 = spoof.
See docs/CHONG_GIA_MAO_MINIFASNET.md.
"""
from __future__ import annotations

import cv2
import numpy as np
import onnxruntime as ort

LIVENESS_INPUT_SIZE = 128
BBOX_EXPANSION = 1.5
# shortcut: Facenox default (P(real) >= 0.5), not calibrated; measure APCER/BPCER on our webcam and tune.
LIVENESS_THRESHOLD = 0.5
# Facenox's detector only passes faces >= 60 px and >= 5 px from the image edge (src/detection/face.py);
# smaller or cut-off faces are out of the model's training distribution and get false SPOOFs.
LIVENESS_MIN_FACE_PX = 60
LIVENESS_EDGE_MARGIN_PX = 5


def liveness_input_ok(bbox, img_w: int, img_h: int) -> bool:
    """True if the face is big enough and fully inside the frame to be scored for liveness."""
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    m = LIVENESS_EDGE_MARGIN_PX
    return (
        min(x2 - x1, y2 - y1) >= LIVENESS_MIN_FACE_PX
        and x1 >= m and y1 >= m and x2 <= img_w - m and y2 <= img_h - m
    )


def crop_for_liveness(img_bgr: np.ndarray, bbox, scale: float = BBOX_EXPANSION) -> np.ndarray:
    """Return the (1, 3, 128, 128) float32 RGB tensor for one face bbox (x1, y1, x2, y2)."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    if x2 <= 0 or y2 <= 0 or x1 >= w or y1 >= h or x2 <= x1 or y2 <= y1:
        raise ValueError("Bounding box nằm ngoài khung hình.")

    size = int(max(x2 - x1, y2 - y1) * scale)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    left, top = int(cx - size / 2), int(cy - size / 2)
    right, bottom = left + size, top + size

    crop = img_bgr[max(top, 0):min(bottom, h), max(left, 0):min(right, w)]
    crop = cv2.copyMakeBorder(
        crop,
        max(-top, 0), max(bottom - h, 0), max(-left, 0), max(right - w, 0),
        cv2.BORDER_REFLECT_101,
    )
    interp = cv2.INTER_LANCZOS4 if size < LIVENESS_INPUT_SIZE else cv2.INTER_AREA
    crop = cv2.resize(crop, (LIVENESS_INPUT_SIZE, LIVENESS_INPUT_SIZE), interpolation=interp)
    crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return (crop.transpose(2, 0, 1).astype(np.float32) / 255.0)[None]


def real_probability(logits: np.ndarray) -> float:
    """Softmax probability of class 0 (real) from the 2 raw logits."""
    return float(1.0 / (1.0 + np.exp(float(logits[1]) - float(logits[0]))))


class LivenessChecker:
    def __init__(self, model_path: str, providers) -> None:
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def score(self, img_bgr: np.ndarray, bbox) -> float:
        logits = self.session.run(None, {self.input_name: crop_for_liveness(img_bgr, bbox)})[0][0]
        return real_probability(logits)
