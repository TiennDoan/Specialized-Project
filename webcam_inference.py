"""Intranet FaceID - Real-time 1:1 webcam verification with PostgreSQL 16 (A2)
multi-vector 3-angle (-15, 0, +15 deg) storage.

Pipeline: SCRFD-500M (det_500m.onnx) -> 5-point affine alignment -> MobileFaceNet
(w600k_mbf.onnx) -> L2-normalized 512-D embedding -> max cosine similarity against
the claimed user's K=3 angle templates (-15, 0, +15 deg).

Hotkeys (in the camera window):
  E  enroll a user (3 gated pose angles: -15, 0, +15 deg -> PostgreSQL / JSON)
  X  cancel an in-progress enrollment
  V  set the claimed user_id to verify against (1:1)
  C  clear the claimed user_id
  L  log the current verification to PostgreSQL access_logs + local_webcam_eval.csv
  D  hard-delete a single user (Right to Erasure, Decree 13/2023/ND-CP)
  U  list enrolled users in the terminal
  R  reset local JSON database (JSON mode only)
  Q  quit
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime

import cv2
import numpy as np
import onnxruntime as ort

from anti_spoof import LIVENESS_THRESHOLD, LivenessChecker, liveness_input_ok
from face_quality import (
    TARGET_YAW_BINS,
    YAW_BIN_TOLERANCE_DEG,
    compute_sharpness,
    estimate_yaw_deg,
    match_yaw_bin,
)
from storage import (
    AccessLogEvent,
    EmbeddingInput,
    PostgresFaceRepository,
    StoredEmbedding,
    UserInfo,
    load_storage_settings,
)
from storage.base_repo import FaceRepository

# ==============================================================================
# CONFIGURATION (locked from the LFW benchmark: scrfd_500m + mobilefacenet)
# ==============================================================================
DET_MODEL_PATH = "models/det_500m.onnx"
EMB_MODEL_PATH = "models/w600k_mbf.onnx"
LIV_MODEL_PATH = "models/MiniFASNet.onnx"  # anti-spoofing, see anti_spoof.py
MODEL_VERSION = "scrfd500m_mbf_w600k_v1"
DB_FILE_PATH = "local_db/enrolled_faces.json"
EVAL_CSV_PATH = "local_webcam_eval.csv"
SNAPSHOT_DIR = "eval_snapshots"

SIMILARITY_THRESHOLD = 0.3372  # Default LFW threshold for FAR <= 0.01% (overridden by model_registry)
EMB_DIM = 512

# Enrollment (3-angle multi-vector: -15, 0, +15 deg)
ENROLL_INTERVAL_S = 0.4        # min gap between capturing two pose bins
GATE_MIN_DET_SCORE = 0.6
GATE_MIN_FACE_PX = 80
GATE_MIN_SHARPNESS = 20.0

# Detector
DET_INPUT_SIZE = (640, 640)
DET_SCORE_THRESH = 0.45
DET_NMS_THRESH = 0.4

ARCFACE_DST = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3641], [70.7299, 92.2041]
], dtype=np.float32)

CSV_HEADER = [
    "Timestamp", "Condition", "Lighting", "Distance_cm", "Claimed_ID", "Trial_Type",
    "Cosine_Score", "Threshold", "Status", "Det_Score", "Face_Size_px",
    "Latency_det_ms", "Latency_emb_ms", "Latency_total_ms", "FPS",
    "Model_Version", "Snapshot_Path",
]


# ==============================================================================
# 1. DETECTION & RECOGNITION ENGINE
# ==============================================================================
class FaceIDPipeline:
    def __init__(self, det_path, emb_path, allow_cpu=False, liv_path=None):
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()  # load pip-installed CUDA/cuDNN DLLs from the venv
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] ort.preload_dlls() failed: {exc}")

        providers = [
            ("CUDAExecutionProvider", {
                "device_id": 0,
                "arena_extend_strategy": "kNextPowerOfTwo",
                "cudnn_conv_algo_search": "EXHAUSTIVE",
                "do_copy_in_default_stream": True,
            }),
            "CPUExecutionProvider",
        ]
        self.det_session = ort.InferenceSession(det_path, providers=providers)
        self.emb_session = ort.InferenceSession(emb_path, providers=providers)
        # Optional so callers that only need embeddings (scripts/validate_lfw.py) skip it.
        self.liveness = LivenessChecker(liv_path, providers) if liv_path else None

        det_prov = self.det_session.get_providers()
        emb_prov = self.emb_session.get_providers()
        liv_prov = self.liveness.session.get_providers() if self.liveness else ["CUDAExecutionProvider"]
        on_gpu = all("CUDAExecutionProvider" in p for p in (det_prov, emb_prov, liv_prov))
        if not on_gpu and not allow_cpu:
            raise RuntimeError(
                f"Failed to activate GPU! Active providers: Det={det_prov}, Emb={emb_prov}, Liv={liv_prov}.\n"
                "Check that 'onnxruntime-gpu[cuda,cudnn]' (CUDA 13) is installed in this "
                "venv and that the CPU 'onnxruntime' package is NOT installed. "
                "Use --allow-cpu only for debugging."
            )
        self.active_device = "NVIDIA GPU (CUDA)" if on_gpu else "CPU (debug)"

        self.det_input_name = self.det_session.get_inputs()[0].name
        self.emb_input_name = self.emb_session.get_inputs()[0].name
        self._warmup()

    def _warmup(self):
        for _ in range(3):
            self.det_session.run(None, {self.det_input_name: np.zeros((1, 3, 640, 640), np.float32)})
            self.emb_session.run(None, {self.emb_input_name: np.zeros((1, 3, 112, 112), np.float32)})
            if self.liveness:
                self.liveness.score(np.zeros((128, 128, 3), np.uint8), (0, 0, 128, 128))

    def check_liveness(self, img, bbox):
        """Return (is_real, p_real) for one detected face; spoof = printed photo / screen replay."""
        if self.liveness is None:
            raise RuntimeError("Liveness model not loaded (pass liv_path).")
        p_real = self.liveness.score(img, bbox)
        return p_real >= LIVENESS_THRESHOLD, p_real

    @staticmethod
    def _nms(dets, thresh):
        x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            order = order[np.where(ovr <= thresh)[0] + 1]
        return keep

    def detect_faces(self, img):
        """Return (bboxes[N,4], kpss[N,5,2], scores[N]) after NMS, in original image coords."""
        in_w, in_h = DET_INPUT_SIZE
        im_ratio = float(img.shape[0]) / img.shape[1]
        if im_ratio > in_h / in_w:
            new_h = in_h
            new_w = int(new_h / im_ratio)
        else:
            new_w = in_w
            new_h = int(new_w * im_ratio)
        det_scale = float(new_h) / img.shape[0]

        det_img = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = cv2.resize(img, (new_w, new_h))

        # Equivalent to cv2.dnn.blobFromImage(det_img, 1/128, size, (127.5,)*3, swapRB=True)
        blob = (det_img[:, :, ::-1].astype(np.float32) - 127.5) / 128.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[np.newaxis])
        outs = self.det_session.run(None, {self.det_input_name: blob})

        fmc, strides = 3, [8, 16, 32]
        scores_list, bboxes_list, kpss_list = [], [], []
        for idx, stride in enumerate(strides):
            scores = outs[idx].reshape(-1)
            bbox_preds = outs[idx + fmc].reshape(-1, 4) * stride
            kps_preds = outs[idx + fmc * 2].reshape(-1, 10) * stride

            h, w = in_h // stride, in_w // stride
            centers = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32) * stride
            centers = np.stack([centers.reshape(-1, 2)] * 2, axis=1).reshape(-1, 2)

            pos = np.where(scores >= DET_SCORE_THRESH)[0]
            if len(pos) == 0:
                continue
            c, b, k = centers[pos], bbox_preds[pos], kps_preds[pos]
            bboxes = np.stack([c[:, 0] - b[:, 0], c[:, 1] - b[:, 1],
                               c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]], axis=-1) / det_scale
            kps = np.empty((len(pos), 5, 2), dtype=np.float32)
            kps[:, :, 0] = (c[:, 0:1] + k[:, 0::2]) / det_scale
            kps[:, :, 1] = (c[:, 1:2] + k[:, 1::2]) / det_scale

            scores_list.append(scores[pos])
            bboxes_list.append(bboxes)
            kpss_list.append(kps)

        if not scores_list:
            return np.empty((0, 4)), np.empty((0, 5, 2)), np.empty((0,))

        scores = np.concatenate(scores_list)
        bboxes = np.concatenate(bboxes_list)
        kpss = np.concatenate(kpss_list)
        keep = self._nms(np.hstack((bboxes, scores[:, None])).astype(np.float32), DET_NMS_THRESH)
        return bboxes[keep], kpss[keep], scores[keep]

    def align_face(self, img, kps):
        """Align face to 112x112 ArcFace template using 5 landmarks (LMEDS similarity)."""
        M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS)
        if M is None:
            return None
        return cv2.warpAffine(img, M, (112, 112), borderValue=0.0)

    def embed_aligned(self, aligned_bgr_112):
        """Extract an L2-normalized 512-D embedding from an aligned 112x112 BGR crop."""
        rgb = cv2.cvtColor(aligned_bgr_112, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = ((rgb - 127.5) / 127.5).transpose(2, 0, 1)[np.newaxis]  # InsightFace MBF norm
        feat = self.emb_session.run(None, {self.emb_input_name: np.ascontiguousarray(blob)})[0][0]
        norm = np.linalg.norm(feat)
        return (feat / norm).astype(np.float32) if norm > 0 else None

    def extract_embedding(self, img, kps):
        """Align to 112x112 with 5 landmarks and return an L2-normalized 512-D vector (or None)."""
        aligned = self.align_face(img, kps)
        if aligned is None:
            return None
        return self.embed_aligned(aligned)

    def extract_embedding_with_quality(self, img, kps):
        """Return (embedding, sharpness_score, yaw_deg) or (None, 0.0, 0.0) if alignment fails."""
        aligned = self.align_face(img, kps)
        if aligned is None:
            return None, 0.0, 0.0
        emb = self.embed_aligned(aligned)
        if emb is None:
            return None, 0.0, 0.0
        sharpness = compute_sharpness(aligned)
        yaw_deg = estimate_yaw_deg(kps)
        return emb, sharpness, yaw_deg


def pick_largest(bboxes, kpss, scores):
    areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
    i = int(np.argmax(areas))
    return bboxes[i], kpss[i], float(scores[i])


def face_size_px(bbox):
    return int(min(bbox[2] - bbox[0], bbox[3] - bbox[1]))


def enrollment_gate(n_faces, det_score, size_px, sharpness):
    """Quality gate for 3-angle enrollment. Returns a reason string, or None if passed."""
    if n_faces != 1:
        return f"need exactly 1 face (got {n_faces})"
    if det_score < GATE_MIN_DET_SCORE:
        return f"det_score {det_score:.2f} < {GATE_MIN_DET_SCORE}"
    if size_px < GATE_MIN_FACE_PX:
        return f"face {size_px}px < {GATE_MIN_FACE_PX}px - move closer"
    if sharpness < GATE_MIN_SHARPNESS:
        return f"blurry ({sharpness:.1f} < {GATE_MIN_SHARPNESS:.0f}) - hold still"
    return None


def storage_gate(vec):
    """Task 3 storage invariants: shape (512,), finite, unit L2 norm."""
    return (vec.shape == (EMB_DIM,) and np.all(np.isfinite(vec))
            and abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5)


# ==============================================================================
# 2. LOCAL JSON FALLBACK DATABASE & EVALUATION CSV LOG
# ==============================================================================
def load_local_json_db():
    """Load local JSON fallback DB (supports both legacy centroid and 3-angle multi-vector)."""
    if not os.path.exists(DB_FILE_PATH):
        return {}
    with open(DB_FILE_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    db: dict[str, list[StoredEmbedding]] = {}
    for uid, rec in raw.items():
        if not isinstance(rec, dict) or rec.get("model_version") != MODEL_VERSION:
            print(f"[warn] skipping '{uid}': incompatible record or model_version")
            continue
        if "templates" in rec and isinstance(rec["templates"], list):
            items = []
            for idx, item in enumerate(rec["templates"]):
                items.append(
                    StoredEmbedding(
                        embedding_id=item.get("embedding_id", f"json-{uid}-{idx}"),
                        user_id=uid,
                        model_version=MODEL_VERSION,
                        embedding_type=item.get("embedding_type", "sample"),
                        pose_bin=item.get("pose_bin"),
                        vector=np.asarray(item["vector"], dtype=np.float32),
                        yaw_deg=item.get("yaw_deg"),
                        sharpness_score=item.get("sharpness_score"),
                        det_score=item.get("det_score"),
                        face_size_px=item.get("face_size_px"),
                    )
                )
            if items:
                db[uid] = items
        elif "vector" in rec:
            db[uid] = [
                StoredEmbedding(
                    embedding_id=f"json-{uid}-centroid",
                    user_id=uid,
                    model_version=MODEL_VERSION,
                    embedding_type="centroid",
                    pose_bin=None,
                    vector=np.asarray(rec["vector"], dtype=np.float32),
                )
            ]
    return db


def save_local_json_db(db: dict[str, list[StoredEmbedding]]):
    os.makedirs(os.path.dirname(DB_FILE_PATH), exist_ok=True)
    out = {}
    for uid, items in db.items():
        out[uid] = {
            "model_version": MODEL_VERSION,
            "embedding_type": "sample" if any(t.pose_bin is not None for t in items) else "centroid",
            "enrolled_at": datetime.now().isoformat(timespec="seconds"),
            "templates": [
                {
                    "embedding_id": t.embedding_id,
                    "pose_bin": t.pose_bin,
                    "embedding_type": t.embedding_type,
                    "yaw_deg": t.yaw_deg,
                    "sharpness_score": t.sharpness_score,
                    "det_score": t.det_score,
                    "face_size_px": t.face_size_px,
                    "vector": t.vector.astype(float).tolist(),
                }
                for t in items
            ],
        }
    tmp = DB_FILE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, DB_FILE_PATH)


def append_eval_log(row):
    new_file = not os.path.exists(EVAL_CSV_PATH)
    with open(EVAL_CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def ask(prompt, default=""):
    val = input(f">> {prompt}" + (f" [{default}]" if default else "") + ": ").strip()
    return val or default


# ==============================================================================
# 3. DRAWING
# ==============================================================================
def draw_hud(frame, device, storage_label, threshold, claimed_id, t_det, t_emb, t_db, fps, yaw_deg=None):
    cv2.rectangle(frame, (10, 10), (650, 146), (20, 20, 20), -1)
    yaw_str = f" | Yaw: {yaw_deg:+5.1f} deg" if yaw_deg is not None else ""
    lines = [
        (f"Device: {device} | Storage: {storage_label}", (255, 255, 255), 0.5, 1),
        (f"Thresh: {threshold:.4f} (max of 3 angles) | Claimed ID: {claimed_id or '-- press [V] --'}", (255, 255, 255), 0.5, 1),
        (f"Det {t_det:.1f} + Emb {t_emb:.1f} ms | DB {t_db:.2f} ms | FPS: {fps:.1f}{yaw_str}", (0, 255, 200), 0.52, 2),
        ("[E]nroll(3-angle) [X]Cancel [V]erify [C]lear [L]og [D]elete [U]sers [Q]uit", (180, 180, 180), 0.45, 1),
    ]
    for i, (text, color, scale, thick) in enumerate(lines):
        cv2.putText(frame, text, (20, 34 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def format_pose_progress(captured_bins: dict[int, EmbeddingInput]) -> str:
    parts = []
    for b in TARGET_YAW_BINS:
        mark = "OK" if b in captured_bins else ".."
        parts.append(f"[{b:+d}d:{mark}]")
    return " ".join(parts)


# ==============================================================================
# 4. MAIN LOOP
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Intranet FaceID - 1:1 webcam verification with PostgreSQL A2 (3-angle multi-vector)"
    )
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    parser.add_argument("--allow-cpu", action="store_true", help="debug only: allow CPU fallback")
    parser.add_argument(
        "--storage",
        choices=("postgres", "json"),
        default="postgres",
        help="template storage backend (default: postgres)",
    )
    parser.add_argument("--door-id", default=None, help="override door_id for PostgreSQL access_logs")
    args = parser.parse_args()

    os.makedirs(SNAPSHOT_DIR, exist_ok=True)

    # 1. Initialize Storage Backend
    repo: PostgresFaceRepository | None = None
    json_db: dict[str, list[StoredEmbedding]] = {}
    threshold = SIMILARITY_THRESHOLD
    aggregation_mode = "max"
    door_id = args.door_id or "LAPTOP-DEV-01"

    if args.storage == "postgres":
        settings = load_storage_settings()
        door_id = args.door_id or settings.door_id
        print(f"Connecting to PostgreSQL 16 (A2) | format={settings.vector_format} | AES-256-GCM={settings.encrypt_vectors}...")
        repo = PostgresFaceRepository(settings, min_pool_size=2, max_pool_size=10, async_logging=False)
        repo.init_schema()
        model_cfg = repo.get_model_config(MODEL_VERSION)
        threshold = model_cfg.threshold_tau
        aggregation_mode = model_cfg.aggregation_mode
        storage_label = f"PostgreSQL 16 ({settings.vector_format}{'+AES' if settings.encrypt_vectors else ''})"
        users = repo.list_users(MODEL_VERSION)
        print(f"PostgreSQL ready. Loaded model_registry: tau={threshold:.4f}, mode={aggregation_mode}, K={model_cfg.expected_k}. Users={len(users)}")
    else:
        json_db = load_local_json_db()
        storage_label = "Local JSON (fallback)"
        print(f"Loaded {len(json_db)} profile(s) from {DB_FILE_PATH}")

    # 2. Initialize AI Pipeline
    print("Initializing SCRFD-500M + MobileFaceNet...")
    pipe = FaceIDPipeline(DET_MODEL_PATH, EMB_MODEL_PATH, allow_cpu=args.allow_cpu, liv_path=LIV_MODEL_PATH)
    print(f"Ready on: {pipe.active_device}")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print("Error: cannot open the laptop webcam!")
        if repo is not None:
            repo.close()
        return

    print(__doc__.split("Hotkeys", 1)[1])

    # State variables
    claimed_id: str | None = None
    cached_lookup_status: str = "NONE"
    cached_templates: list[StoredEmbedding] = []
    last_db_ms: float = 0.0

    enroll_user_info: UserInfo | None = None
    enroll_overwrite: bool = False
    # Periodic re-enrollment (same rules as web /api/reenroll/start): keep profile, match old templates.
    reenroll_templates: list[StoredEmbedding] | None = None
    enroll_bins: dict[int, EmbeddingInput] = {}
    last_capture: float = 0.0

    log_defaults = {"condition": "", "lighting": "bright", "distance": "80", "trial": "genuine"}
    fps_ema = 0.0
    window = "Intranet FaceID - 1:1 Verification (3-Angle Multi-Vector)"

    def refresh_claimed_templates(uid: str | None) -> None:
        nonlocal claimed_id, cached_lookup_status, cached_templates, last_db_ms
        claimed_id = uid
        cached_templates = []
        last_db_ms = 0.0
        if not uid:
            cached_lookup_status = "NONE"
            return
        t_db0 = time.perf_counter()
        if repo is not None:
            cached_lookup_status, cached_templates = repo.get_user_embeddings(uid, MODEL_VERSION)
        else:
            if uid in json_db:
                cached_lookup_status, cached_templates = "OK", json_db[uid]
            else:
                cached_lookup_status, cached_templates = "USER_NOT_FOUND", []
        last_db_ms = (time.perf_counter() - t_db0) * 1000.0
        bins_loaded = [t.pose_bin for t in cached_templates]
        print(f"Loaded claim '{uid}': status={cached_lookup_status}, templates={len(cached_templates)} "
              f"(bins={bins_loaded}) in {last_db_ms:.2f} ms")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Error: failed to read a frame.")
                break
            t_loop = time.perf_counter()
            display = frame.copy()

            t0 = time.perf_counter()
            bboxes, kpss, scores = pipe.detect_faces(frame)
            t_det = (time.perf_counter() - t0) * 1000.0
            t_emb = 0.0

            status, color = "NO FACE", (180, 180, 180)
            score: float | None = None
            matched_emb_id: str | None = None
            det_score, size_px, sharpness = 0.0, 0, 0.0
            yaw_deg: float | None = None
            spoofed = False

            if len(bboxes) > 0:
                bbox, kps, det_score = pick_largest(bboxes, kpss, scores)
                size_px = face_size_px(bbox)
                position_ok = liveness_input_ok(bbox, frame.shape[1], frame.shape[0])
                t1 = time.perf_counter()
                is_live, live_score = pipe.check_liveness(frame, bbox) if position_ok else (False, None)
                emb, sharpness, yaw_deg = pipe.extract_embedding_with_quality(frame, kps)
                t_emb = (time.perf_counter() - t1) * 1000.0
                spoofed = position_ok and not is_live

                if emb is None:
                    status, color = "ALIGNMENT FAILED", (0, 165, 255)
                elif not position_ok:
                    status, color = "MOVE CLOSER / CENTER YOUR FACE", (0, 165, 255)
                elif not is_live:
                    # Same gate as web_app.api_enroll_frame / api_verify_frame: no bin, no match.
                    status, color = f"SPOOF (live={live_score:.2f})", (0, 0, 255)
                elif enroll_user_info is not None:
                    color = (255, 165, 0)
                    reason = enrollment_gate(len(bboxes), det_score, size_px, sharpness)
                    if reason is None and reenroll_templates is not None:
                        old_score, _, _ = FaceRepository.score_probe(
                            emb, reenroll_templates, aggregation_mode=aggregation_mode
                        )
                        if old_score < threshold:
                            reason = "face does not match the verified user"
                    progress = format_pose_progress(enroll_bins)
                    if reason:
                        status = f"ENROLL [{enroll_user_info.user_id}] {progress}: {reason}"
                    else:
                        pbin = match_yaw_bin(yaw_deg, TARGET_YAW_BINS, YAW_BIN_TOLERANCE_DEG)
                        if pbin is not None and pbin not in enroll_bins:
                            if time.perf_counter() - last_capture >= ENROLL_INTERVAL_S:
                                enroll_bins[pbin] = EmbeddingInput(
                                    vector=emb,
                                    pose_bin=pbin,
                                    yaw_deg=round(yaw_deg, 2),
                                    sharpness_score=round(sharpness, 2),
                                    det_score=round(det_score, 4),
                                    face_size_px=size_px,
                                    embedding_type="sample",
                                )
                                last_capture = time.perf_counter()
                                print(f"   Captured bin {pbin:+d} deg "
                                      f"(yaw={yaw_deg:+.1f}, sharp={sharpness:.1f}, det={det_score:.2f})")
                                progress = format_pose_progress(enroll_bins)
                        remaining = [b for b in TARGET_YAW_BINS if b not in enroll_bins]
                        if remaining:
                            nxt = remaining[0]
                            hint = "look straight" if nxt == 0 else ("turn left" if nxt < 0 else "turn right")
                            status = f"ENROLL [{enroll_user_info.user_id}] {progress} -> {nxt:+d}d ({hint})"

                    if len(enroll_bins) >= len(TARGET_YAW_BINS):
                        ordered = [enroll_bins[b] for b in TARGET_YAW_BINS]
                        try:
                            if repo is not None and reenroll_templates is not None:
                                ids = repo.update_user_embeddings(
                                    enroll_user_info.user_id,
                                    ordered,
                                    MODEL_VERSION,
                                    admin_id="webcam_reenroll",
                                    reason="periodic_reenroll",
                                )
                                print(f"Re-enrolled '{enroll_user_info.user_id}' ({len(ids)} templates, profile kept).")
                            elif repo is not None:
                                ids = repo.enroll_user(
                                    enroll_user_info,
                                    ordered,
                                    model_version=MODEL_VERSION,
                                    admin_id="webcam_operator",
                                    overwrite=enroll_overwrite,
                                )
                                print(f"Enrolled '{enroll_user_info.user_id}' in PostgreSQL "
                                      f"with {len(ids)} pose templates ({TARGET_YAW_BINS}).")
                            else:
                                json_db[enroll_user_info.user_id] = [
                                    StoredEmbedding(
                                        embedding_id=f"json-{enroll_user_info.user_id}-{e.pose_bin}",
                                        user_id=enroll_user_info.user_id,
                                        model_version=MODEL_VERSION,
                                        embedding_type="sample",
                                        pose_bin=e.pose_bin,
                                        vector=e.vector,
                                        yaw_deg=e.yaw_deg,
                                        sharpness_score=e.sharpness_score,
                                        det_score=e.det_score,
                                        face_size_px=e.face_size_px,
                                    )
                                    for e in ordered
                                ]
                                save_local_json_db(json_db)
                                print(f"Enrolled '{enroll_user_info.user_id}' in local JSON ({TARGET_YAW_BINS}).")
                            if claimed_id == enroll_user_info.user_id:
                                refresh_claimed_templates(claimed_id)
                        except Exception as exc:  # noqa: BLE001
                            print(f"[error] Enrollment failed (rolled back): {exc}")
                        enroll_user_info = None
                        reenroll_templates = None
                        enroll_bins = {}
                elif claimed_id is None:
                    status, color = "Press [V] and enter your ID", (0, 255, 255)
                elif cached_lookup_status == "USER_INACTIVE":
                    status, color = f"USER INACTIVE / REVOKED: {claimed_id}", (0, 128, 255)
                elif cached_lookup_status != "OK" or not cached_templates:
                    status, color = f"ID NOT ENROLLED: {claimed_id}", (0, 165, 255)
                else:
                    score, matched, _per_pose = FaceRepository.score_probe(
                        emb, cached_templates, aggregation_mode=aggregation_mode
                    )
                    matched_emb_id = matched.embedding_id
                    pose_tag = f" @{matched.pose_bin:+d}d" if matched.pose_bin is not None else ""
                    if score >= threshold and FaceRepository.templates_due_for_reenroll(cached_templates):
                        # Same reminder as web /verify: access granted, templates older than 6 months.
                        status = f"MATCH: {claimed_id} ({score:.4f}{pose_tag}) - re-enroll due: press E"
                        color = (0, 200, 255)
                    elif score >= threshold:
                        status, color = f"MATCH: {claimed_id} ({score:.4f}{pose_tag})", (0, 220, 0)
                    else:
                        status, color = f"REJECT: not {claimed_id} ({score:.4f}{pose_tag})", (0, 0, 255)

                x1, y1, x2, y2 = bbox.astype(int)
                cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
                for kx, ky in kps.astype(int):
                    cv2.circle(display, (int(kx), int(ky)), 3, (0, 255, 255), -1)
                cv2.putText(display, status, (x1, max(168, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            else:
                cv2.putText(display, status, (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            loop_ms = (time.perf_counter() - t_loop) * 1000.0
            inst_fps = 1000.0 / loop_ms if loop_ms > 0 else 0.0
            fps_ema = inst_fps if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst_fps
            draw_hud(
                display, pipe.active_device, storage_label, threshold,
                claimed_id, t_det, t_emb, last_db_ms, fps_ema, yaw_deg=yaw_deg,
            )

            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("x") and enroll_user_info is not None:
                print(f"Cancelled enrollment for '{enroll_user_info.user_id}'.")
                enroll_user_info = None
                reenroll_templates = None
                enroll_bins = {}
            elif key == ord("e") and enroll_user_info is None:
                uid = ask("Enter Student/Staff ID to enroll")
                if not uid:
                    continue
                exists = False
                if repo is not None:
                    st, existing = repo.get_user_embeddings(uid, MODEL_VERSION)
                    exists = st != "USER_NOT_FOUND"
                    if st == "OK" and FaceRepository.templates_due_for_reenroll(existing):
                        if ask(f"'{uid}' templates are older than 6 months. Re-capture 3 angles, "
                               "keeping the profile? (y/n)", "y").lower() == "y":
                            enroll_user_info = UserInfo(user_id=uid, full_name=uid, consent_signed=True)
                            reenroll_templates = existing
                            enroll_bins = {}
                            last_capture = 0.0
                            print(f"   Re-capture 3 pose angles {TARGET_YAW_BINS} deg. Press [X] to cancel.")
                            continue
                else:
                    exists = uid in json_db
                overwrite = False
                if exists:
                    if ask(f"'{uid}' exists. Overwrite templates? (y/n)", "n").lower() != "y":
                        continue
                    overwrite = True
                full_name = ask("Full name", uid)
                role = ask("Role (student/faculty/admin)", "student").lower()
                if role not in ("student", "faculty", "admin"):
                    print("Invalid role; must be student, faculty, or admin.")
                    continue
                consent = ask("Biometric consent signed (Decree 13/2023)? (y/n)", "y").lower() == "y"
                if not consent:
                    print("Enrollment cancelled: user consent is mandatory.")
                    continue
                enroll_user_info = UserInfo(
                    user_id=uid,
                    full_name=full_name,
                    role=role,
                    status="active",
                    consent_signed=True,
                )
                enroll_overwrite = overwrite
                enroll_bins = {}
                last_capture = 0.0
                print(f"   Capture 3 pose angles {TARGET_YAW_BINS} deg (±{YAW_BIN_TOLERANCE_DEG:.0f} deg). Press [X] to cancel.")
            elif key == ord("v"):
                uid = ask("Claimed user_id to verify")
                refresh_claimed_templates(uid or None)
            elif key == ord("c"):
                refresh_claimed_templates(None)
            elif key == ord("d"):
                uid = ask("User ID to HARD DELETE (Right to Erasure)")
                if not uid:
                    continue
                if ask(f"Permanently erase '{uid}' and all biometric vectors? (y/n)", "n").lower() != "y":
                    continue
                if repo is not None:
                    deleted = repo.delete_user(uid, admin_id="webcam_operator")
                    print(f"Hard-deleted '{uid}' from PostgreSQL." if deleted else f"User '{uid}' not found.")
                else:
                    existed = json_db.pop(uid, None) is not None
                    if existed:
                        save_local_json_db(json_db)
                    print(f"Deleted '{uid}' from local JSON." if existed else f"User '{uid}' not found.")
                if claimed_id == uid:
                    refresh_claimed_templates(None)
            elif key == ord("u"):
                if repo is not None:
                    rows = repo.list_users(MODEL_VERSION)
                    print(f"\nEnrolled users in PostgreSQL ({len(rows)}):")
                    for r in rows:
                        print(f"  - {r['user_id']} | {r['full_name']} | role={r['role']} "
                              f"| status={r['status']} | poses={r['pose_bins']}")
                else:
                    print(f"\nEnrolled users in JSON ({len(json_db)}): {sorted(json_db.keys())}")
            elif key == ord("l"):
                if claimed_id is None or (score is None and not spoofed):
                    print("Nothing to log: need a detected face and an active enrolled claimed ID.")
                    continue
                d = log_defaults
                d["condition"] = ask("Condition label (e.g. glasses, tilt, normal)", d["condition"] or "normal")
                d["lighting"] = ask("Lighting (bright/dim)", d["lighting"])
                d["distance"] = ask("Distance cm (40/80/120)", d["distance"])
                d["trial"] = ask("Trial type (genuine/impostor)", d["trial"]).lower()
                stamp = datetime.now()
                snap = os.path.join(
                    SNAPSHOT_DIR,
                    f"{d['trial']}_{claimed_id}_{d['lighting']}_{d['distance']}cm_{stamp.strftime('%H%M%S')}.jpg",
                )
                cv2.imwrite(snap, display)
                if spoofed:  # liveness rejections must reach the eval CSV, or FRR is understated
                    verdict_csv = verdict_db = "SPOOF"
                else:
                    verdict_csv = "MATCH" if score >= threshold else "REJECT"
                    verdict_db = "ACCEPT" if score >= threshold else "REJECT"
                append_eval_log({
                    "Timestamp": stamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "Condition": d["condition"], "Lighting": d["lighting"], "Distance_cm": d["distance"],
                    "Claimed_ID": claimed_id, "Trial_Type": d["trial"],
                    "Cosine_Score": round(score, 4) if score is not None else "", "Threshold": threshold, "Status": verdict_csv,
                    "Det_Score": round(det_score, 4), "Face_Size_px": size_px,
                    "Latency_det_ms": round(t_det, 2), "Latency_emb_ms": round(t_emb, 2),
                    "Latency_total_ms": round(t_det + t_emb, 2), "FPS": round(fps_ema, 2),
                    "Model_Version": MODEL_VERSION, "Snapshot_Path": snap,
                })
                if repo is not None:
                    repo.log_access(
                        AccessLogEvent(
                            door_id=door_id,
                            claimed_user_id=claimed_id,
                            matched_emb_id=matched_emb_id,
                            model_version=MODEL_VERSION,
                            cosine_score=score,
                            threshold_used=threshold,
                            verdict=verdict_db,
                            latency_db_ms=last_db_ms,
                            latency_total_ms=t_det + t_emb + last_db_ms,
                        )
                    )
                print(f"Logged {d['trial']} | {claimed_id} | score {score if score is None else round(score, 4)} | {verdict_db}")
            elif key == ord("r"):
                if repo is not None:
                    print("Reset-all is disabled in PostgreSQL mode to protect data. Use [D] to hard-delete a user.")
                elif ask("Delete ALL enrolled profiles in local JSON? (y/n)", "n").lower() == "y":
                    json_db = {}
                    save_local_json_db(json_db)
                    refresh_claimed_templates(None)
                    print("Local JSON database cleared.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if repo is not None:
            repo.close()


if __name__ == "__main__":
    main()
