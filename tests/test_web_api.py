"""End-to-end tests for separated Enrollment (/enroll) & 1:1 Verification (/verify) Web API."""
from __future__ import annotations

import os
import time
import uuid

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from storage import EMB_DIM, EmbeddingInput, PostgresFaceRepository, StorageSettings, UserInfo, load_storage_settings
from web_app import create_app


def _make_jpeg_bytes() -> bytes:
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _rand_unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(EMB_DIM).astype(np.float32)
    return v / np.linalg.norm(v)


class _StubPipeline:
    """Deterministic stub matching FaceIDPipeline interface for fast API testing."""

    active_device = "Stub GPU (test)"

    def __init__(self) -> None:
        self.next_faces = True
        self.next_emb: np.ndarray | None = None
        self.next_yaw: float = 0.0
        self.next_sharpness: float = 140.0
        self.next_live_score: float = 0.99
        self.next_bbox = [60.0, 40.0, 220.0, 200.0]
        self.emb_calls = 0
        self.live_calls = 0

    def detect_faces(self, _img):
        if not self.next_faces:
            return np.empty((0, 4)), np.empty((0, 5, 2)), np.empty((0,))
        bboxes = np.array([self.next_bbox], dtype=np.float32)
        kpss = np.array(
            [[[100, 90], [180, 90], [140, 130], [110, 165], [170, 165]]],
            dtype=np.float32,
        )
        scores = np.array([0.95], dtype=np.float32)
        return bboxes, kpss, scores

    def check_liveness(self, _img, _bbox):
        self.live_calls += 1
        return self.next_live_score >= 0.5, self.next_live_score

    def extract_embedding_with_quality(self, _img, _kps):
        self.emb_calls += 1
        return self.next_emb, self.next_sharpness, self.next_yaw


@pytest.fixture(scope="module")
def api_env():
    try:
        settings = load_storage_settings()
    except ValueError:
        settings = StorageSettings(
            database_url=os.getenv(
                "DATABASE_URL",
                "postgresql://faceid:faceid_dev_pass@127.0.0.1:5432/faceid_db",
            ),
            vector_format="fp32",
            encrypt_vectors=True,
            aes_key=os.urandom(32),
            door_id="WEB-TEST-DOOR",
        )
    repo = PostgresFaceRepository(settings, min_pool_size=1, max_pool_size=5, async_logging=False)
    repo.init_schema()
    stub = _StubPipeline()
    app = create_app(repo=repo, pipeline=stub)
    with TestClient(app) as client:
        yield client, stub, repo
    with repo.pool.connection() as conn:
        with conn.transaction():
            conn.execute("DELETE FROM users WHERE user_id LIKE '__web_%'")
            conn.execute("DELETE FROM access_logs WHERE claimed_user_id LIKE '__web_%'")
            conn.execute("DELETE FROM admin_audit_logs WHERE target_user_id LIKE '__web_%'")
    repo.close()


def test_separated_html_pages_and_health(api_env):
    client, _, _ = api_env
    r_home = client.get("/")
    assert r_home.status_code == 200 and "Intranet FaceID" in r_home.text

    r_enroll = client.get("/enroll")
    assert r_enroll.status_code == 200 and "LUỒNG ĐĂNG KÝ" in r_enroll.text

    r_verify = client.get("/verify")
    assert r_verify.status_code == 200 and "LUỒNG XÁC THỰC 1:1" in r_verify.text

    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["expected_k"] == 3
    assert h["target_yaw_bins"] == [-15, 0, 15]


def test_enroll_and_verify_full_lifecycle(api_env):
    client, stub, _ = api_env
    rng = np.random.default_rng(777)
    uid = f"__web_{uuid.uuid4().hex[:8]}"
    jpg = _make_jpeg_bytes()

    # 1. Consent gate enforced
    bad_consent = client.post(
        "/api/enroll/start",
        json={"user_id": uid, "full_name": "Web Test User", "role": "student", "consent_signed": False},
    )
    assert bad_consent.status_code == 400

    # 2. Start 3-angle enrollment session
    start = client.post(
        "/api/enroll/start",
        json={"user_id": uid, "full_name": "Web Test User", "role": "student", "consent_signed": True},
    )
    assert start.status_code == 200
    sid = start.json()["session_id"]

    # 3. Feed 3 pose frames: -15, 0, +15 deg
    vecs = {b: _rand_unit(rng) for b in (-15, 0, 15)}
    stub.next_faces = True
    for i, angle in enumerate((-15, 0, 15)):
        if i > 0:
            time.sleep(0.37)  # respect MIN_CAPTURE_GAP_S
        stub.next_yaw = float(angle)
        stub.next_emb = vecs[angle]
        resp = client.post(
            "/api/enroll/frame",
            data={"session_id": sid},
            files={"file": ("frame.jpg", jpg, "image/jpeg")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["just_captured_bin"] == angle
        assert body["completed"] is (i == 2)
        if i == 2:
            assert len(body["embedding_ids"]) == 3

    # 4. Duplicate enrollment without overwrite -> 409 Conflict
    dup = client.post(
        "/api/enroll/start",
        json={"user_id": uid, "full_name": "Web Test User", "role": "student", "consent_signed": True},
    )
    assert dup.status_code == 409

    # 5. Verify genuine probe matching +15 deg with log_event=True -> ACCEPT
    stub.next_yaw = 14.5
    stub.next_emb = vecs[15]
    ver_ok = client.post(
        "/api/verify/frame",
        data={"claimed_user_id": uid, "door_id": "DOOR-WEB-1", "log_event": "true"},
        files={"file": ("probe.jpg", jpg, "image/jpeg")},
    )
    assert ver_ok.status_code == 200
    vo = ver_ok.json()
    assert vo["verdict"] == "ACCEPT"
    assert vo["matched_pose_bin"] == 15
    assert set(vo["per_pose_scores"].keys()) == {"-15", "0", "15"}
    assert vo["logged"] is True

    # 6. Verify impostor -> REJECT
    stub.next_emb = _rand_unit(rng)
    ver_rej = client.post(
        "/api/verify/frame",
        data={"claimed_user_id": uid, "log_event": "false"},
        files={"file": ("probe.jpg", jpg, "image/jpeg")},
    )
    assert ver_rej.status_code == 200 and ver_rej.json()["verdict"] == "REJECT"

    # 7. Verify no face -> FTA
    stub.next_faces = False
    ver_fta = client.post(
        "/api/verify/frame",
        data={"claimed_user_id": uid, "log_event": "false"},
        files={"file": ("probe.jpg", jpg, "image/jpeg")},
    )
    assert ver_fta.status_code == 200 and ver_fta.json()["verdict"] == "FTA"

    # 8. Revoke user -> USER_INACTIVE
    stub.next_faces = True
    stub.next_emb = vecs[0]
    rev = client.patch(f"/api/users/{uid}/status", json={"status": "revoked"})
    assert rev.status_code == 200
    ver_rev = client.post(
        "/api/verify/frame",
        data={"claimed_user_id": uid, "log_event": "false"},
        files={"file": ("probe.jpg", jpg, "image/jpeg")},
    )
    assert ver_rev.status_code == 200 and ver_rev.json()["verdict"] == "USER_INACTIVE"

    # 9. Hard delete (Right to Erasure) -> user removed, access_logs kept
    dres = client.delete(f"/api/users/{uid}")
    assert dres.status_code == 200 and dres.json()["deleted"] is True

    users = client.get("/api/users").json()["users"]
    assert all(u["user_id"] != uid for u in users)

    logs = client.get("/api/logs?limit=20").json()["logs"]
    assert any(l["claimed_user_id"] == uid and l["verdict"] == "ACCEPT" for l in logs)


def test_spoof_frame_rejected_in_verify_and_enroll(api_env):
    client, stub, repo = api_env
    rng = np.random.default_rng(31)
    uid = f"__web_{uuid.uuid4().hex[:8]}"
    jpg = _make_jpeg_bytes()
    stub.next_faces = True
    stub.next_emb = _rand_unit(rng)
    stub.next_yaw = 0.0

    # Enrollment: a spoofed frame fills no pose bin
    sid = client.post(
        "/api/enroll/start",
        json={"user_id": uid, "full_name": "Spoof Test", "role": "student", "consent_signed": True},
    ).json()["session_id"]
    stub.next_live_score = 0.05
    calls = stub.emb_calls
    body = client.post(
        "/api/enroll/frame", data={"session_id": sid}, files={"file": ("f.jpg", jpg, "image/jpeg")}
    ).json()
    assert body["just_captured_bin"] is None
    assert body["gate_reason"] == "Nghi ngờ giả mạo, hãy dùng khuôn mặt thật"
    assert body["liveness_score"] == pytest.approx(0.05)
    assert stub.emb_calls == calls
    client.delete(f"/api/enroll/{sid}")

    # Verification: SPOOF verdict, no embedding computed, attempt logged
    ver = client.post(
        "/api/verify/frame",
        data={"claimed_user_id": uid, "door_id": "DOOR-WEB-1", "log_event": "true"},
        files={"file": ("p.jpg", jpg, "image/jpeg")},
    )
    assert ver.status_code == 200
    v = ver.json()
    assert v["verdict"] == "SPOOF"
    assert v["message"] == "Phát hiện khuôn mặt giả mạo (ảnh in / màn hình)"
    assert v["liveness_score"] == pytest.approx(0.05)
    assert v["cosine_score"] is None and v["logged"] is True
    assert stub.emb_calls == calls
    logs = client.get("/api/logs?limit=20").json()["logs"]
    assert any(l["claimed_user_id"] == uid and l["verdict"] == "SPOOF" for l in logs)

    # A live face passes the gate and reports its score
    stub.next_live_score = 0.97
    live = client.post(
        "/api/verify/frame",
        data={"claimed_user_id": uid, "log_event": "false"},
        files={"file": ("p.jpg", jpg, "image/jpeg")},
    ).json()
    assert live["verdict"] == "USER_NOT_FOUND"
    assert live["liveness_score"] == pytest.approx(0.97)


def test_face_at_edge_is_not_scored_for_liveness(api_env):
    client, stub, _ = api_env
    uid = f"__web_{uuid.uuid4().hex[:8]}"
    jpg = _make_jpeg_bytes()  # 320x240
    stub.next_faces = True
    stub.next_live_score = 0.99
    stub.next_bbox = [0.0, 40.0, 160.0, 200.0]  # touching the left edge
    try:
        live_calls, emb_calls = stub.live_calls, stub.emb_calls
        v = client.post(
            "/api/verify/frame",
            data={"claimed_user_id": uid, "log_event": "true"},
            files={"file": ("p.jpg", jpg, "image/jpeg")},
        ).json()
        assert v["verdict"] == "FTA"
        assert v["message"] == "Hãy lại gần và đưa khuôn mặt vào giữa khung hình."
        assert v["liveness_score"] is None and v["logged"] is True
        assert (stub.live_calls, stub.emb_calls) == (live_calls, emb_calls)
        logs = client.get("/api/logs?limit=20").json()["logs"]
        assert any(l["claimed_user_id"] == uid and l["verdict"] == "FTA" for l in logs)

        sid = client.post(
            "/api/enroll/start",
            json={"user_id": uid, "full_name": "Edge Test", "role": "student", "consent_signed": True},
        ).json()["session_id"]
        body = client.post(
            "/api/enroll/frame", data={"session_id": sid}, files={"file": ("f.jpg", jpg, "image/jpeg")}
        ).json()
        assert body["just_captured_bin"] is None
        assert body["gate_reason"] == "Hãy lại gần và đưa khuôn mặt vào giữa khung hình."
        assert stub.live_calls == live_calls
        client.delete(f"/api/enroll/{sid}")
    finally:
        stub.next_bbox = [60.0, 40.0, 220.0, 200.0]


def test_periodic_reenroll_reminder_and_replace(api_env):
    client, stub, repo = api_env
    rng = np.random.default_rng(909)
    uid = f"__web_{uuid.uuid4().hex[:8]}"
    jpg = _make_jpeg_bytes()
    stub.next_faces = True
    stub.next_live_score = 0.99
    stub.next_sharpness = 140.0
    old = {b: _rand_unit(rng) for b in (-15, 0, 15)}
    repo.enroll_user(
        UserInfo(user_id=uid, full_name="Reenroll User", consent_signed=True),
        [EmbeddingInput(vector=old[b], pose_bin=b) for b in (-15, 0, 15)],
        model_version="scrfd500m_mbf_w600k_v1",
    )

    def verify(vec):
        stub.next_emb, stub.next_yaw = vec, 0.0
        return client.post(
            "/api/verify/frame",
            data={"claimed_user_id": uid, "log_event": "false"},
            files={"file": ("p.jpg", jpg, "image/jpeg")},
        ).json()

    fresh = verify(old[0])
    assert fresh["verdict"] == "ACCEPT" and fresh["reenroll_required"] is False and fresh["reenroll_token"] is None

    with repo.pool.connection() as conn:
        with conn.transaction():
            conn.execute(
                "UPDATE face_embeddings SET created_at = NOW() - INTERVAL '181 days' WHERE user_id = %s", (uid,)
            )

    due = verify(old[0])
    assert due["verdict"] == "ACCEPT"  # reminder only, access still granted
    assert due["reenroll_required"] is True
    assert due["message"] == f"Xác thực thành công cho {uid}. Khuôn mặt đã đăng ký quá 6 tháng, nên cập nhật lại 3 góc."
    token = due["reenroll_token"]

    assert client.post("/api/reenroll/start", json={"token": "bogus"}).status_code == 403
    start = client.post("/api/reenroll/start", json={"token": token})
    assert start.status_code == 200 and start.json()["user_id"] == uid
    sid = start.json()["session_id"]
    assert client.post("/api/reenroll/start", json={"token": token}).status_code == 403  # single use

    # Someone else in front of the camera: no bin is captured
    stub.next_emb, stub.next_yaw = _rand_unit(rng), 0.0
    swap = client.post(
        "/api/enroll/frame", data={"session_id": sid}, files={"file": ("f.jpg", jpg, "image/jpeg")}
    ).json()
    assert swap["just_captured_bin"] is None
    assert swap["gate_reason"] == "Khuôn mặt không khớp với người đã xác thực"

    # Same person, slightly changed face: 3 angles replace the old templates
    new = {}
    for i, b in enumerate((-15, 0, 15)):
        if i > 0:
            time.sleep(0.37)
        v = old[b] + 0.3 * _rand_unit(rng)
        new[b] = v / np.linalg.norm(v)
        stub.next_emb, stub.next_yaw = new[b], float(b)
        body = client.post(
            "/api/enroll/frame", data={"session_id": sid}, files={"file": ("f.jpg", jpg, "image/jpeg")}
        ).json()
        assert body["just_captured_bin"] == b
        assert body["completed"] is (i == 2)

    status, loaded = repo.get_user_embeddings(uid, "scrfd500m_mbf_w600k_v1")
    assert status == "OK" and len(loaded) == 3
    assert all(np.allclose(t.vector, new[t.pose_bin], atol=1e-5) for t in loaded)
    after = verify(new[0])
    assert after["verdict"] == "ACCEPT" and after["reenroll_required"] is False
    # Profile kept: name unchanged
    assert any(u["user_id"] == uid and u["full_name"] == "Reenroll User" for u in client.get("/api/users").json()["users"])


def test_reenroll_commit_rejected_if_user_revoked_mid_session(api_env):
    client, stub, repo = api_env
    rng = np.random.default_rng(919)
    uid = f"__web_{uuid.uuid4().hex[:8]}"
    jpg = _make_jpeg_bytes()
    stub.next_faces, stub.next_live_score, stub.next_sharpness = True, 0.99, 140.0
    old = {b: _rand_unit(rng) for b in (-15, 0, 15)}
    repo.enroll_user(
        UserInfo(user_id=uid, full_name="Revoke Mid", consent_signed=True),
        [EmbeddingInput(vector=old[b], pose_bin=b) for b in (-15, 0, 15)],
        model_version="scrfd500m_mbf_w600k_v1",
    )
    with repo.pool.connection() as conn:
        with conn.transaction():
            conn.execute("UPDATE face_embeddings SET created_at = NOW() - INTERVAL '181 days' WHERE user_id = %s", (uid,))
    stub.next_emb, stub.next_yaw = old[0], 0.0
    token = client.post(
        "/api/verify/frame", data={"claimed_user_id": uid, "log_event": "false"},
        files={"file": ("p.jpg", jpg, "image/jpeg")},
    ).json()["reenroll_token"]
    sid = client.post("/api/reenroll/start", json={"token": token}).json()["session_id"]
    client.patch(f"/api/users/{uid}/status", json={"status": "revoked"})
    last = None
    for i, b in enumerate((-15, 0, 15)):
        if i > 0:
            time.sleep(0.37)
        stub.next_emb, stub.next_yaw = old[b], float(b)
        last = client.post("/api/enroll/frame", data={"session_id": sid}, files={"file": ("f.jpg", jpg, "image/jpeg")})
    assert last.status_code == 409
    assert last.json()["detail"] == "Tài khoản không còn hoạt động, không thể cập nhật khuôn mặt."
