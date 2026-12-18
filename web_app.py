"""Intranet FaceID - Lightweight Web UI Backend (FastAPI).

Serves two cleanly separated flows backed by SCRFD-500M + MobileFaceNet + PostgreSQL 16 (A2):
  - GET /enroll : Face Enrollment Portal (3-angle -15 / 0 / +15 deg + Decree 13/2023 consent + admin CRUD)
  - GET /verify : 1:1 Face Verification Terminal (claimed user_id + max cosine over 3 angles + access logs)

Run:
  python web_app.py                # GPU required (default), serves on http://127.0.0.1:8000
  python web_app.py --allow-cpu    # CPU debug mode
"""
from __future__ import annotations

import argparse
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from anti_spoof import liveness_input_ok
from face_quality import TARGET_YAW_BINS, YAW_BIN_TOLERANCE_DEG, match_yaw_bin
from storage import (
    AccessLogEvent,
    EmbeddingInput,
    PostgresFaceRepository,
    StoredEmbedding,
    UserInfo,
    load_storage_settings,
)
from storage.base_repo import FaceRepository
from webcam_inference import (
    DET_MODEL_PATH,
    EMB_MODEL_PATH,
    LIV_MODEL_PATH,
    MODEL_VERSION,
    FaceIDPipeline,
    enrollment_gate,
    face_size_px,
    pick_largest,
)

WEB_DIR = Path(__file__).resolve().parent / "web"
SESSION_TTL_S = 300.0
SPOOF_GATE_REASON = "Nghi ngờ giả mạo, hãy dùng khuôn mặt thật"
FACE_POSITION_REASON = "Hãy lại gần và đưa khuôn mặt vào giữa khung hình."
REENROLL_MISMATCH_REASON = "Khuôn mặt không khớp với người đã xác thực"
REENROLL_TOKEN_TTL_S = 300.0
MIN_CAPTURE_GAP_S = 0.35


@dataclass
class EnrollSession:
    session_id: str
    user_info: UserInfo
    overwrite: bool
    created_at: float = field(default_factory=time.monotonic)
    last_capture_at: float = 0.0
    bins: dict[int, EmbeddingInput] = field(default_factory=dict)
    # Periodic re-enrollment: old templates each new frame must match (anti identity swap).
    reenroll_templates: list[StoredEmbedding] | None = None


class ReenrollStartRequest(BaseModel):
    token: str = Field(..., min_length=1, max_length=64)


class EnrollStartRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=32)
    full_name: str = Field(..., min_length=1, max_length=128)
    role: str = Field(default="student", pattern="^(student|faculty|admin)$")
    department: str | None = Field(default=None, max_length=64)
    consent_signed: bool = False
    overwrite: bool = False


class StatusUpdateRequest(BaseModel):
    status: str = Field(..., pattern="^(active|suspended|revoked)$")


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    if not raw:
        raise HTTPException(status_code=400, detail="Khung hình rỗng.")
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Không thể giải mã ảnh (cần JPEG/PNG hợp lệ).")
    return img


def create_app(
    repo: PostgresFaceRepository | None = None,
    pipeline: Any | None = None,
    allow_cpu: bool | None = None,
) -> FastAPI:
    """Create the FastAPI app (supports injecting repo/pipeline for testing)."""
    external_repo = repo is not None
    external_pipe = pipeline is not None

    state: dict[str, Any] = {
        "repo": repo,
        "pipeline": pipeline,
        "door_id": "LAPTOP-DEV-01",
        "vector_format": "fp32",
        "encrypt_vectors": True,
        "ai_lock": threading.Lock(),
        "session_lock": threading.Lock(),
        "sessions": {},
        "reenroll_tokens": {},  # token -> (user_id, monotonic expiry); single use
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["repo"] is None:
            settings = load_storage_settings()
            state["door_id"] = settings.door_id
            state["vector_format"] = settings.vector_format
            state["encrypt_vectors"] = settings.encrypt_vectors
            pg = PostgresFaceRepository(
                settings, min_pool_size=2, max_pool_size=12, async_logging=False
            )
            pg.init_schema()
            state["repo"] = pg
        else:
            state["door_id"] = state["repo"].settings.door_id
            state["vector_format"] = state["repo"].settings.vector_format
            state["encrypt_vectors"] = state["repo"].settings.encrypt_vectors

        if state["pipeline"] is None:
            use_cpu = (
                allow_cpu
                if allow_cpu is not None
                else os.getenv("FACEID_ALLOW_CPU", "0").strip().lower() in ("1", "true", "yes")
            )
            state["pipeline"] = FaceIDPipeline(
                DET_MODEL_PATH, EMB_MODEL_PATH, allow_cpu=use_cpu, liv_path=LIV_MODEL_PATH
            )
        try:
            yield
        finally:
            if not external_repo and state["repo"] is not None:
                state["repo"].close()

    app = FastAPI(title="Intranet FaceID", version="1.0", lifespan=lifespan)

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    def _cleanup_expired_sessions() -> None:
        now = time.monotonic()
        expired = [
            sid for sid, sess in state["sessions"].items()
            if now - sess.created_at > SESSION_TTL_S
        ]
        for sid in expired:
            state["sessions"].pop(sid, None)
        for tok in [t for t, (_, exp) in state["reenroll_tokens"].items() if exp < now]:
            state["reenroll_tokens"].pop(tok, None)

    # --------------------------------------------------------------------------
    # HTML Pages (Separated Flows)
    # --------------------------------------------------------------------------
    @app.get("/", include_in_schema=False)
    def page_home():
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/enroll", include_in_schema=False)
    def page_enroll():
        return FileResponse(WEB_DIR / "enroll.html")

    @app.get("/verify", include_in_schema=False)
    def page_verify():
        return FileResponse(WEB_DIR / "verify.html")

    # --------------------------------------------------------------------------
    # Health & System Status
    # --------------------------------------------------------------------------
    @app.get("/api/health")
    def api_health():
        pg: PostgresFaceRepository = state["repo"]
        pipe = state["pipeline"]
        cfg = pg.get_model_config(MODEL_VERSION)
        users = pg.list_users(MODEL_VERSION)
        return {
            "status": "ok",
            "device": getattr(pipe, "active_device", "unknown"),
            "storage": "PostgreSQL 16 (A2)",
            "vector_format": state["vector_format"],
            "encrypt_vectors": state["encrypt_vectors"],
            "door_id": state["door_id"],
            "model_version": cfg.model_version,
            "threshold_tau": round(cfg.threshold_tau, 4),
            "aggregation_mode": cfg.aggregation_mode,
            "expected_k": cfg.expected_k,
            "target_yaw_bins": list(TARGET_YAW_BINS),
            "yaw_tolerance_deg": YAW_BIN_TOLERANCE_DEG,
            "enrolled_users": len(users),
        }

    # --------------------------------------------------------------------------
    # ENROLLMENT FLOW APIs (FR-01 — 3 Angles: -15, 0, +15 deg)
    # --------------------------------------------------------------------------
    @app.post("/api/enroll/start")
    def api_enroll_start(req: EnrollStartRequest):
        if not req.consent_signed:
            raise HTTPException(
                status_code=400,
                detail="Bắt buộc xác nhận đồng ý cung cấp dữ liệu sinh trắc theo Nghị định 13/2023/NĐ-CP.",
            )
        uid = req.user_id.strip()
        full_name = req.full_name.strip()
        dept = req.department.strip() if req.department and req.department.strip() else None
        if not uid or not full_name:
            raise HTTPException(status_code=400, detail="Mã người dùng và họ tên không được để trống.")

        pg: PostgresFaceRepository = state["repo"]
        status, _ = pg.get_user_embeddings(uid, MODEL_VERSION)
        exists = status != "USER_NOT_FOUND"
        if exists and not req.overwrite:
            raise HTTPException(
                status_code=409,
                detail=f"Mã người dùng '{uid}' đã tồn tại. Tick chọn 'Ghi đè nếu đã tồn tại' để đăng ký lại.",
            )

        sid = uuid.uuid4().hex
        sess = EnrollSession(
            session_id=sid,
            user_info=UserInfo(
                user_id=uid,
                full_name=full_name,
                role=req.role,
                department=dept,
                status="active",
                consent_signed=True,
            ),
            overwrite=req.overwrite,
        )
        with state["session_lock"]:
            _cleanup_expired_sessions()
            state["sessions"][sid] = sess

        return {
            "session_id": sid,
            "user_id": uid,
            "full_name": full_name,
            "target_bins": list(TARGET_YAW_BINS),
            "tolerance_deg": YAW_BIN_TOLERANCE_DEG,
            "overwrite": req.overwrite,
        }

    @app.post("/api/reenroll/start")
    def api_reenroll_start(req: ReenrollStartRequest):
        now = time.monotonic()
        with state["session_lock"]:
            entry = state["reenroll_tokens"].pop(req.token, None)
        if entry is None or entry[1] < now:
            raise HTTPException(status_code=403, detail="Mã cập nhật khuôn mặt không hợp lệ hoặc đã hết hạn.")
        uid = entry[0]
        pg: PostgresFaceRepository = state["repo"]
        status, templates = pg.get_user_embeddings(uid, MODEL_VERSION)
        if status != "OK":
            raise HTTPException(status_code=409, detail=f"Không thể cập nhật khuôn mặt cho '{uid}'.")
        sid = uuid.uuid4().hex
        sess = EnrollSession(
            session_id=sid,
            # Only user_id is used on commit (update_user_embeddings keeps the stored profile).
            user_info=UserInfo(user_id=uid, full_name=uid, consent_signed=True),
            overwrite=True,
            reenroll_templates=templates,
        )
        with state["session_lock"]:
            _cleanup_expired_sessions()
            state["sessions"][sid] = sess
        return {
            "session_id": sid,
            "user_id": uid,
            "target_bins": list(TARGET_YAW_BINS),
            "tolerance_deg": YAW_BIN_TOLERANCE_DEG,
        }

    @app.post("/api/enroll/frame")
    async def api_enroll_frame(
        session_id: str = Form(...),
        file: UploadFile = File(...),
    ):
        with state["session_lock"]:
            _cleanup_expired_sessions()
            sess: EnrollSession | None = state["sessions"].get(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Phiên đăng ký không tồn tại hoặc đã hết hạn.")

        img = _decode_image_bytes(await file.read())
        img_h, img_w = img.shape[:2]

        pipe = state["pipeline"]
        with state["ai_lock"]:
            t0 = time.perf_counter()
            bboxes, kpss, scores = pipe.detect_faces(img)
            t_det_ms = (time.perf_counter() - t0) * 1000.0
            t_emb_ms = 0.0

            if len(bboxes) == 0:
                return _enroll_response(
                    sess, img_w, img_h, face_detected=False, n_faces=0,
                    gate_reason="Không tìm thấy khuôn mặt trong khung hình",
                    det_ms=t_det_ms, emb_ms=0.0,
                )

            bbox, kps, det_score = pick_largest(bboxes, kpss, scores)
            size_px = face_size_px(bbox)
            if not liveness_input_ok(bbox, img_w, img_h):
                return _enroll_response(
                    sess, img_w, img_h, face_detected=True, n_faces=len(bboxes),
                    bbox=bbox, kps=kps, det_score=det_score, face_size_px=size_px,
                    gate_reason=FACE_POSITION_REASON, det_ms=t_det_ms, emb_ms=0.0,
                )
            is_live, live_score = pipe.check_liveness(img, bbox)
            if not is_live:
                return _enroll_response(
                    sess, img_w, img_h, face_detected=True, n_faces=len(bboxes),
                    bbox=bbox, kps=kps, det_score=det_score, face_size_px=size_px,
                    gate_reason=SPOOF_GATE_REASON, liveness_score=live_score,
                    det_ms=t_det_ms, emb_ms=0.0,
                )
            t1 = time.perf_counter()
            emb, sharpness, yaw_deg = pipe.extract_embedding_with_quality(img, kps)
            t_emb_ms = (time.perf_counter() - t1) * 1000.0

        if emb is None:
            return _enroll_response(
                sess, img_w, img_h, face_detected=True, n_faces=len(bboxes),
                bbox=bbox, kps=kps, det_score=det_score, face_size_px=size_px,
                gate_reason="Căn chỉnh khuôn mặt thất bại, hãy nhìn rõ hơn vào camera",
                det_ms=t_det_ms, emb_ms=t_emb_ms,
            )

        gate_reason = enrollment_gate(len(bboxes), det_score, size_px, sharpness)
        if gate_reason is None and sess.reenroll_templates is not None:
            cfg = state["repo"].get_model_config(MODEL_VERSION)
            score, _, _ = FaceRepository.score_probe(
                emb, sess.reenroll_templates, aggregation_mode=cfg.aggregation_mode
            )
            if score < cfg.threshold_tau:
                gate_reason = REENROLL_MISMATCH_REASON
        just_captured_bin: int | None = None
        completed = False
        created_ids: list[str] = []

        if gate_reason is None:
            pbin = match_yaw_bin(yaw_deg, TARGET_YAW_BINS, YAW_BIN_TOLERANCE_DEG)
            now = time.monotonic()
            with state["session_lock"]:
                if (
                    pbin is not None
                    and pbin not in sess.bins
                    and (now - sess.last_capture_at) >= MIN_CAPTURE_GAP_S
                ):
                    sess.bins[pbin] = EmbeddingInput(
                        vector=emb,
                        pose_bin=pbin,
                        yaw_deg=round(float(yaw_deg), 2),
                        sharpness_score=round(float(sharpness), 2),
                        det_score=round(float(det_score), 4),
                        face_size_px=int(size_px),
                        embedding_type="sample",
                    )
                    sess.last_capture_at = now
                    just_captured_bin = pbin

                ready_to_commit = len(sess.bins) >= len(TARGET_YAW_BINS)
                if ready_to_commit:
                    ordered = [sess.bins[b] for b in TARGET_YAW_BINS]
                    state["sessions"].pop(session_id, None)
                else:
                    ordered = []

            if ready_to_commit:
                pg: PostgresFaceRepository = state["repo"]
                try:
                    if sess.reenroll_templates is not None:
                        try:
                            created_ids = pg.update_user_embeddings(
                                sess.user_info.user_id,
                                ordered,
                                MODEL_VERSION,
                                admin_id="web_reenroll",
                                reason="periodic_reenroll",
                            )
                        except (KeyError, ValueError) as exc:
                            raise HTTPException(
                                status_code=409,
                                detail="Tài khoản không còn hoạt động, không thể cập nhật khuôn mặt.",
                            ) from exc
                    else:
                        created_ids = pg.enroll_user(
                            sess.user_info,
                            ordered,
                            model_version=MODEL_VERSION,
                            admin_id="web_enroll_portal",
                            overwrite=sess.overwrite,
                        )
                    completed = True
                except HTTPException:
                    raise
                except Exception as exc:  # noqa: BLE001
                    raise HTTPException(status_code=500, detail=f"Lưu PostgreSQL thất bại: {exc}") from exc

        return _enroll_response(
            sess,
            img_w,
            img_h,
            face_detected=True,
            n_faces=len(bboxes),
            bbox=bbox,
            kps=kps,
            det_score=det_score,
            face_size_px=size_px,
            sharpness=sharpness,
            yaw_deg=yaw_deg,
            gate_reason=gate_reason,
            just_captured_bin=just_captured_bin,
            completed=completed,
            embedding_ids=created_ids,
            det_ms=t_det_ms,
            emb_ms=t_emb_ms,
            liveness_score=live_score,
        )

    @app.delete("/api/enroll/{session_id}")
    def api_enroll_cancel(session_id: str):
        with state["session_lock"]:
            removed = state["sessions"].pop(session_id, None) is not None
        return {"cancelled": removed, "session_id": session_id}

    # --------------------------------------------------------------------------
    # USER MANAGEMENT APIs (Admin CRUD & Right to Erasure on /enroll)
    # --------------------------------------------------------------------------
    @app.get("/api/users")
    def api_list_users():
        pg: PostgresFaceRepository = state["repo"]
        return {"users": pg.list_users(MODEL_VERSION)}

    @app.patch("/api/users/{user_id}/status")
    def api_update_user_status(user_id: str, req: StatusUpdateRequest):
        pg: PostgresFaceRepository = state["repo"]
        updated = pg.update_user_status(user_id, req.status, admin_id="web_enroll_portal")
        if not updated:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy người dùng '{user_id}'.")
        return {"user_id": user_id, "status": req.status}

    @app.delete("/api/users/{user_id}")
    def api_delete_user(user_id: str):
        pg: PostgresFaceRepository = state["repo"]
        deleted = pg.delete_user(user_id, admin_id="web_enroll_portal")
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy người dùng '{user_id}'.")
        return {"deleted": True, "user_id": user_id}

    # --------------------------------------------------------------------------
    # 1:1 VERIFICATION FLOW APIs (FR-02 — /verify)
    # --------------------------------------------------------------------------
    @app.post("/api/verify/frame")
    async def api_verify_frame(
        claimed_user_id: str = Form(...),
        door_id: str | None = Form(default=None),
        log_event: bool = Form(default=False),
        file: UploadFile = File(...),
    ):
        uid = claimed_user_id.strip()
        if not uid:
            raise HTTPException(status_code=400, detail="Vui lòng nhập Mã người dùng (user_id).")

        active_door = (door_id or state["door_id"]).strip() or state["door_id"]
        img = _decode_image_bytes(await file.read())
        img_h, img_w = img.shape[:2]

        pg: PostgresFaceRepository = state["repo"]
        cfg = pg.get_model_config(MODEL_VERSION)
        pipe = state["pipeline"]

        with state["ai_lock"]:
            t0 = time.perf_counter()
            bboxes, kpss, scores = pipe.detect_faces(img)
            t_det_ms = (time.perf_counter() - t0) * 1000.0
            t_emb_ms = 0.0

            if len(bboxes) == 0:
                if log_event:
                    pg.log_access(
                        AccessLogEvent(
                            door_id=active_door,
                            claimed_user_id=uid,
                            matched_emb_id=None,
                            model_version=MODEL_VERSION,
                            cosine_score=None,
                            threshold_used=cfg.threshold_tau,
                            verdict="FTA",
                            latency_db_ms=0.0,
                            latency_total_ms=t_det_ms,
                        )
                    )
                return {
                    "face_detected": False,
                    "claimed_user_id": uid,
                    "verdict": "FTA",
                    "message": "Không tìm thấy khuôn mặt trong khung hình.",
                    "cosine_score": None,
                    "threshold_used": round(cfg.threshold_tau, 4),
                    "matched_pose_bin": None,
                    "matched_emb_id": None,
                    "per_pose_scores": {},
                    "img_w": img_w,
                    "img_h": img_h,
                    "bbox": None,
                    "kps": None,
                    "yaw_deg": None,
                    "liveness_score": None,
                    "latency_det_ms": round(t_det_ms, 2),
                    "latency_emb_ms": 0.0,
                    "latency_db_ms": 0.0,
                    "latency_match_ms": 0.0,
                    "latency_total_ms": round(t_det_ms, 2),
                    "logged": log_event,
                }

            bbox, kps, det_score = pick_largest(bboxes, kpss, scores)
            size_px = face_size_px(bbox)
            if not liveness_input_ok(bbox, img_w, img_h):
                if log_event:
                    pg.log_access(
                        AccessLogEvent(
                            door_id=active_door,
                            claimed_user_id=uid,
                            matched_emb_id=None,
                            model_version=MODEL_VERSION,
                            cosine_score=None,
                            threshold_used=cfg.threshold_tau,
                            verdict="FTA",
                            latency_db_ms=0.0,
                            latency_total_ms=t_det_ms,
                        )
                    )
                return {
                    "face_detected": True,
                    "claimed_user_id": uid,
                    "verdict": "FTA",
                    "message": FACE_POSITION_REASON,
                    "cosine_score": None,
                    "threshold_used": round(cfg.threshold_tau, 4),
                    "matched_pose_bin": None,
                    "matched_emb_id": None,
                    "per_pose_scores": {},
                    "img_w": img_w,
                    "img_h": img_h,
                    "bbox": [round(float(x), 1) for x in bbox],
                    "kps": [[round(float(x), 1), round(float(y), 1)] for x, y in kps],
                    "yaw_deg": None,
                    "liveness_score": None,
                    "latency_det_ms": round(t_det_ms, 2),
                    "latency_liv_ms": 0.0,
                    "latency_emb_ms": 0.0,
                    "latency_db_ms": 0.0,
                    "latency_match_ms": 0.0,
                    "latency_total_ms": round(t_det_ms, 2),
                    "logged": log_event,
                }
            t1 = time.perf_counter()
            is_live, live_score = pipe.check_liveness(img, bbox)
            t_liv_ms = (time.perf_counter() - t1) * 1000.0
            if not is_live:
                if log_event:
                    pg.log_access(
                        AccessLogEvent(
                            door_id=active_door,
                            claimed_user_id=uid,
                            matched_emb_id=None,
                            model_version=MODEL_VERSION,
                            cosine_score=None,
                            threshold_used=cfg.threshold_tau,
                            verdict="SPOOF",
                            latency_db_ms=0.0,
                            latency_total_ms=t_det_ms + t_liv_ms,
                        )
                    )
                return {
                    "face_detected": True,
                    "claimed_user_id": uid,
                    "verdict": "SPOOF",
                    "message": "Phát hiện khuôn mặt giả mạo (ảnh in / màn hình)",
                    "cosine_score": None,
                    "threshold_used": round(cfg.threshold_tau, 4),
                    "matched_pose_bin": None,
                    "matched_emb_id": None,
                    "per_pose_scores": {},
                    "img_w": img_w,
                    "img_h": img_h,
                    "bbox": [round(float(x), 1) for x in bbox],
                    "kps": [[round(float(x), 1), round(float(y), 1)] for x, y in kps],
                    "yaw_deg": None,
                    "liveness_score": round(live_score, 4),
                    "latency_det_ms": round(t_det_ms, 2),
                    "latency_liv_ms": round(t_liv_ms, 2),
                    "latency_emb_ms": 0.0,
                    "latency_db_ms": 0.0,
                    "latency_match_ms": 0.0,
                    "latency_total_ms": round(t_det_ms + t_liv_ms, 2),
                    "logged": log_event,
                }
            t1 = time.perf_counter()
            emb, sharpness, yaw_deg = pipe.extract_embedding_with_quality(img, kps)
            t_emb_ms = (time.perf_counter() - t1) * 1000.0

        if emb is None:
            return {
                "face_detected": True,
                "claimed_user_id": uid,
                "verdict": "FTA",
                "message": "Không thể căn chỉnh khuôn mặt.",
                "cosine_score": None,
                "threshold_used": round(cfg.threshold_tau, 4),
                "matched_pose_bin": None,
                "matched_emb_id": None,
                "per_pose_scores": {},
                "img_w": img_w,
                "img_h": img_h,
                "bbox": [round(float(x), 1) for x in bbox],
                "kps": [[round(float(x), 1), round(float(y), 1)] for x, y in kps],
                "yaw_deg": None,
                "liveness_score": round(live_score, 4),
                "latency_det_ms": round(t_det_ms, 2),
                "latency_liv_ms": round(t_liv_ms, 2),
                "latency_emb_ms": round(t_emb_ms, 2),
                "latency_db_ms": 0.0,
                "latency_match_ms": 0.0,
                "latency_total_ms": round(t_det_ms + t_liv_ms + t_emb_ms, 2),
                "logged": False,
            }

        res = pg.verify_1to1(
            claimed_user_id=uid,
            probe_vector=emb,
            model_version=MODEL_VERSION,
            door_id=active_door,
            log_event=log_event,
            ai_latency_ms=t_det_ms + t_liv_ms + t_emb_ms,
        )

        msg_map = {
            "ACCEPT": f"Xác thực thành công cho {uid}",
            "REJECT": f"Không khớp khuôn mặt với {uid}",
            "USER_NOT_FOUND": f"Mã người dùng '{uid}' chưa đăng ký khuôn mặt",
            "USER_INACTIVE": f"Tài khoản '{uid}' đã bị tạm khóa hoặc thu hồi quyền",
        }
        reenroll_token = None
        message = msg_map.get(res.verdict, res.verdict)
        if res.reenroll_required:
            reenroll_token = uuid.uuid4().hex
            with state["session_lock"]:
                _cleanup_expired_sessions()
                state["reenroll_tokens"][reenroll_token] = (uid, time.monotonic() + REENROLL_TOKEN_TTL_S)
            message += ". Khuôn mặt đã đăng ký quá 6 tháng, nên cập nhật lại 3 góc."
        total_ms = t_det_ms + t_liv_ms + t_emb_ms + res.latency_db_ms + res.latency_match_ms
        return {
            "face_detected": True,
            "claimed_user_id": uid,
            "verdict": res.verdict,
            "message": message,
            "reenroll_required": res.reenroll_required,
            "reenroll_token": reenroll_token,
            "cosine_score": round(res.cosine_score, 4) if res.cosine_score is not None else None,
            "threshold_used": round(res.threshold_used, 4),
            "matched_pose_bin": res.matched_pose_bin,
            "matched_emb_id": res.matched_emb_id,
            "per_pose_scores": {
                str(k): round(v, 4) for k, v in res.per_pose_scores.items()
            },
            "img_w": img_w,
            "img_h": img_h,
            "bbox": [round(float(x), 1) for x in bbox],
            "kps": [[round(float(x), 1), round(float(y), 1)] for x, y in kps],
            "yaw_deg": round(float(yaw_deg), 1),
            "det_score": round(float(det_score), 4),
            "face_size_px": int(size_px),
            "sharpness": round(float(sharpness), 1),
            "liveness_score": round(live_score, 4),
            "latency_det_ms": round(t_det_ms, 2),
            "latency_liv_ms": round(t_liv_ms, 2),
            "latency_emb_ms": round(t_emb_ms, 2),
            "latency_db_ms": round(res.latency_db_ms, 2),
            "latency_match_ms": round(res.latency_match_ms, 3),
            "latency_total_ms": round(total_ms, 2),
            "logged": log_event,
        }

    @app.get("/api/logs")
    def api_recent_logs(limit: int = 12):
        pg: PostgresFaceRepository = state["repo"]
        return {"logs": pg.list_recent_access_logs(limit=limit)}

    return app


def _enroll_response(
    sess: EnrollSession,
    img_w: int,
    img_h: int,
    *,
    face_detected: bool,
    n_faces: int,
    bbox: np.ndarray | None = None,
    kps: np.ndarray | None = None,
    det_score: float = 0.0,
    face_size_px: int = 0,
    sharpness: float = 0.0,
    yaw_deg: float | None = None,
    gate_reason: str | None = None,
    just_captured_bin: int | None = None,
    completed: bool = False,
    embedding_ids: list[str] | None = None,
    det_ms: float = 0.0,
    emb_ms: float = 0.0,
    liveness_score: float | None = None,
) -> dict[str, Any]:
    captured = {
        str(b): {
            "yaw_deg": rec.yaw_deg,
            "sharpness_score": rec.sharpness_score,
            "det_score": rec.det_score,
            "face_size_px": rec.face_size_px,
        }
        for b, rec in sess.bins.items()
    }
    missing = [b for b in TARGET_YAW_BINS if b not in sess.bins]
    return {
        "session_id": sess.session_id,
        "user_id": sess.user_info.user_id,
        "face_detected": face_detected,
        "n_faces": n_faces,
        "img_w": img_w,
        "img_h": img_h,
        "bbox": [round(float(x), 1) for x in bbox] if bbox is not None else None,
        "kps": [[round(float(x), 1), round(float(y), 1)] for x, y in kps] if kps is not None else None,
        "det_score": round(float(det_score), 4),
        "face_size_px": int(face_size_px),
        "sharpness": round(float(sharpness), 1),
        "yaw_deg": round(float(yaw_deg), 1) if yaw_deg is not None else None,
        "gate_reason": gate_reason,
        "liveness_score": round(liveness_score, 4) if liveness_score is not None else None,
        "captured_bins": captured,
        "missing_bins": missing,
        "just_captured_bin": just_captured_bin,
        "completed": completed,
        "embedding_ids": embedding_ids or [],
        "latency_det_ms": round(det_ms, 2),
        "latency_emb_ms": round(emb_ms, 2),
    }


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Intranet FaceID Web UI (separated /enroll & /verify)")
    parser.add_argument("--host", default="127.0.0.1", help="bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="bind port (default 8000)")
    parser.add_argument("--allow-cpu", action="store_true", help="debug only: allow CPU fallback")
    args = parser.parse_args()

    if args.allow_cpu:
        os.environ["FACEID_ALLOW_CPU"] = "1"

    print(f"Starting Intranet FaceID Web UI on http://{args.host}:{args.port}")
    print(f"  - Enrollment Portal     : http://{args.host}:{args.port}/enroll")
    print(f"  - Verification Terminal : http://{args.host}:{args.port}/verify")
    uvicorn.run("web_app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
