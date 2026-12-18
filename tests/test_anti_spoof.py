"""Anti-spoofing (MiniFASNet) preprocessing and scoring tests. No DB or GPU needed."""
import os

import numpy as np
import pytest

from anti_spoof import (
    LIVENESS_INPUT_SIZE,
    LivenessChecker,
    crop_for_liveness,
    liveness_input_ok,
    real_probability,
)

MODEL = "models/MiniFASNet.onnx"


def _img(h=240, w=320):
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_crop_shape_dtype_and_range():
    x = crop_for_liveness(_img(), np.array([100, 60, 200, 180], dtype=np.float32))
    assert x.shape == (1, 3, LIVENESS_INPUT_SIZE, LIVENESS_INPUT_SIZE)
    assert x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0


def test_crop_face_touching_image_edge_is_padded():
    x = crop_for_liveness(_img(), np.array([-20, -10, 90, 120], dtype=np.float32))
    assert x.shape == (1, 3, LIVENESS_INPUT_SIZE, LIVENESS_INPUT_SIZE)


def test_crop_converts_bgr_to_rgb():
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[..., 0] = 255  # pure blue in BGR
    x = crop_for_liveness(img, np.array([50, 50, 150, 150], dtype=np.float32))
    assert x[0, 2].mean() == pytest.approx(1.0) and x[0, 0].mean() == pytest.approx(0.0)


def test_crop_rejects_bbox_outside_image():
    with pytest.raises(ValueError):
        crop_for_liveness(_img(), np.array([400, 300, 500, 400], dtype=np.float32))


def test_real_probability_uses_index_0_as_real():
    assert real_probability(np.array([3.0, -3.0])) > 0.99
    assert real_probability(np.array([-3.0, 3.0])) < 0.01
    assert real_probability(np.array([1.0, 1.0])) == pytest.approx(0.5)


@pytest.mark.skipif(not os.path.exists(MODEL), reason="MiniFASNet.onnx not present")
def test_liveness_checker_runs_on_cpu():
    chk = LivenessChecker(MODEL, providers=["CPUExecutionProvider"])
    p = chk.score(_img(), np.array([100, 60, 200, 180], dtype=np.float32))
    assert 0.0 <= p <= 1.0


_ALL_MODELS = all(os.path.exists(p) for p in (MODEL, "models/det_500m.onnx", "models/w600k_mbf.onnx"))


@pytest.mark.skipif(not _ALL_MODELS, reason="ONNX models not present")
def test_pipeline_check_liveness():
    import webcam_inference as w

    pipe = w.FaceIDPipeline(w.DET_MODEL_PATH, w.EMB_MODEL_PATH, allow_cpu=True, liv_path=w.LIV_MODEL_PATH)
    is_real, p = pipe.check_liveness(_img(), np.array([100, 60, 200, 180], dtype=np.float32))
    assert isinstance(is_real, bool) and 0.0 <= p <= 1.0
    assert is_real == (p >= w.LIVENESS_THRESHOLD)

    no_liv = w.FaceIDPipeline(w.DET_MODEL_PATH, w.EMB_MODEL_PATH, allow_cpu=True)
    with pytest.raises(RuntimeError):
        no_liv.check_liveness(_img(), np.array([100, 60, 200, 180], dtype=np.float32))


def test_liveness_input_ok_matches_facenox_detector_limits():
    # Facenox only scores faces >= 60 px and >= 5 px from every image edge.
    assert liveness_input_ok(np.array([100, 60, 200, 180]), 320, 240)
    assert not liveness_input_ok(np.array([100, 60, 150, 110]), 320, 240)  # 50 px: too small
    assert not liveness_input_ok(np.array([2, 60, 120, 180]), 320, 240)    # touches left edge
    assert not liveness_input_ok(np.array([200, 60, 318, 180]), 320, 240)  # touches right edge
    assert not liveness_input_ok(np.array([100, 120, 220, 238]), 320, 240) # touches bottom edge
