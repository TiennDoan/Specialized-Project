"""Unit tests (codec, AES-256-GCM, yaw) & live PostgreSQL 16 ACID tests (Task 3 Exp 3)."""
from __future__ import annotations

import os
import uuid

import cv2
import numpy as np
import pytest
from cryptography.exceptions import InvalidTag

from face_quality import compute_sharpness, estimate_yaw_deg, match_yaw_bin
from storage import (
    EMB_DIM,
    EmbeddingInput,
    PostgresFaceRepository,
    StorageSettings,
    UserInfo,
    decode_vector,
    encode_vector,
    load_storage_settings,
    storage_gate,
)
from storage.vector_codec import make_aad

MODEL_VERSION = "scrfd500m_mbf_w600k_v1"


def _rand_unit(rng: np.random.Generator, dim: int = EMB_DIM) -> np.ndarray:
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _three_angle_embeddings(rng: np.random.Generator) -> list[EmbeddingInput]:
    """Create 3 distinct L2-normalized angle embeddings for (-15, 0, +15) deg."""
    return [
        EmbeddingInput(
            vector=_rand_unit(rng),
            pose_bin=-15,
            yaw_deg=-14.8,
            sharpness_score=145.2,
            det_score=0.92,
            face_size_px=180,
        ),
        EmbeddingInput(
            vector=_rand_unit(rng),
            pose_bin=0,
            yaw_deg=0.4,
            sharpness_score=188.5,
            det_score=0.96,
            face_size_px=192,
        ),
        EmbeddingInput(
            vector=_rand_unit(rng),
            pose_bin=15,
            yaw_deg=15.3,
            sharpness_score=151.0,
            det_score=0.91,
            face_size_px=178,
        ),
    ]


# ==============================================================================
# 1. PURE UNIT TESTS (no DB needed)
# ==============================================================================
def test_storage_gate_invariants():
    rng = np.random.default_rng(42)
    v = _rand_unit(rng)
    out = storage_gate(v)
    assert out.shape == (EMB_DIM,)

    with pytest.raises(ValueError, match="shape"):
        storage_gate(np.ones(128, dtype=np.float32))

    bad_nan = v.copy()
    bad_nan[0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        storage_gate(bad_nan)

    with pytest.raises(ValueError, match="L2-normalized"):
        storage_gate(v * 2.0)


def test_vector_codec_formats_and_quantization_error():
    rng = np.random.default_rng(123)
    v1 = _rand_unit(rng)
    v2 = _rand_unit(rng)
    true_cos = float(np.dot(v1, v2))

    # fp32: exact baseline (2048 bytes)
    raw32, nonce32 = encode_vector(v1, vector_format="fp32")
    assert len(raw32) == 2048 and nonce32 is None
    dec32 = decode_vector(raw32, vector_format="fp32")
    assert np.allclose(v1, dec32, atol=0.0)

    # fp16: 50% size (1024 bytes), cosine error << 1e-3
    raw16, _ = encode_vector(v1, vector_format="fp16")
    assert len(raw16) == 1024
    dec16 = decode_vector(raw16, vector_format="fp16")
    assert abs(float(np.dot(dec16, v2)) - true_cos) < 1e-3

    # int8: 520 bytes (8-byte header + 512 uint8)
    raw8, _ = encode_vector(v1, vector_format="int8")
    assert len(raw8) == 520
    dec8 = decode_vector(raw8, vector_format="int8")
    assert abs(float(np.dot(dec8, v2)) - true_cos) < 0.02


def test_aes_256_gcm_roundtrip_and_tamper_detection():
    rng = np.random.default_rng(7)
    v = _rand_unit(rng)
    key = os.urandom(32)
    aad = make_aad("2352088", MODEL_VERSION, "emb-1")

    ct, nonce = encode_vector(v, vector_format="fp32", aes_key=key, aad=aad)
    assert nonce is not None and len(nonce) == 12
    assert len(ct) == 2048 + 16  # plaintext + 16-byte GCM auth tag

    recovered = decode_vector(
        ct, vector_format="fp32", is_encrypted=True, nonce=nonce, aes_key=key, aad=aad
    )
    assert np.allclose(v, recovered, atol=0.0)

    # Flip 1 bit in ciphertext -> must fail authentication
    tampered = bytearray(ct)
    tampered[0] ^= 0x01
    with pytest.raises(InvalidTag):
        decode_vector(
            bytes(tampered), vector_format="fp32", is_encrypted=True, nonce=nonce, aes_key=key, aad=aad
        )

    # Swapping AAD to another user_id -> must fail authentication
    wrong_aad = make_aad("9999999", MODEL_VERSION, "emb-1")
    with pytest.raises(InvalidTag):
        decode_vector(
            ct, vector_format="fp32", is_encrypted=True, nonce=nonce, aes_key=key, aad=wrong_aad
        )


def test_yaw_estimator_and_pose_bins():
    # ArcFace canonical frontal landmarks -> ~0 deg
    arcface_frontal = np.array(
        [
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3641],
            [70.7299, 92.2041],
        ],
        dtype=np.float32,
    )
    yaw_front = estimate_yaw_deg(arcface_frontal)
    assert abs(yaw_front) < 2.0
    assert match_yaw_bin(yaw_front) == 0

    # Shift nose left / right by ~13% of eye width -> should map to -15 / +15 bins
    eye_w = arcface_frontal[1, 0] - arcface_frontal[0, 0]
    kps_left = arcface_frontal.copy()
    kps_left[2, 0] -= 0.13 * eye_w
    assert match_yaw_bin(estimate_yaw_deg(kps_left)) == -15

    kps_right = arcface_frontal.copy()
    kps_right[2, 0] += 0.13 * eye_w
    assert match_yaw_bin(estimate_yaw_deg(kps_right)) == 15

    # Verify roll invariance: rotating landmarks by 12 deg keeps yaw unchanged
    rad = np.deg2rad(12.0)
    rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
    kps_right_rolled = kps_right @ rot.T
    assert abs(estimate_yaw_deg(kps_right_rolled) - estimate_yaw_deg(kps_right)) < 1e-4


def test_compute_sharpness():
    # Checkerboard edge pattern is sharp; Gaussian blur drops Laplacian variance sharply
    sharp = np.zeros((112, 112, 3), dtype=np.uint8)
    sharp[::4, ::4] = 255
    blurred = cv2.GaussianBlur(sharp, (9, 9), 3.0)
    assert compute_sharpness(sharp) > compute_sharpness(blurred) * 5.0


# ==============================================================================
# 2. LIVE POSTGRESQL 16 ACID & CRUD INTEGRATION TESTS (Task 3 Experiment 3)
# ==============================================================================
@pytest.fixture(scope="module")
def pg_repo():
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
            door_id="PYTEST-DOOR-01",
        )
    repo = PostgresFaceRepository(settings, min_pool_size=1, max_pool_size=5, async_logging=False)
    repo.init_schema()
    yield repo
    # Cleanup test rows created during this test module
    with repo.pool.connection() as conn:
        with conn.transaction():
            conn.execute("DELETE FROM users WHERE user_id LIKE '__test_%'")
            conn.execute("DELETE FROM access_logs WHERE claimed_user_id LIKE '__test_%'")
            conn.execute("DELETE FROM admin_audit_logs WHERE target_user_id LIKE '__test_%'")
            conn.execute("DELETE FROM model_registry WHERE model_version = '__test_model_v2'")
    repo.close()


def _uid(tag: str) -> str:
    return f"__test_{tag}_{uuid.uuid4().hex[:8]}"


def test_pg_model_registry_seeded(pg_repo: PostgresFaceRepository):
    cfg = pg_repo.get_model_config(MODEL_VERSION, use_cache=False)
    assert cfg.embedding_dim == 512
    assert cfg.aggregation_mode == "max"
    assert cfg.expected_k == 3
    assert abs(cfg.threshold_tau - 0.3372) < 1e-4


def test_pg_enroll_3_angle_and_verify_max(pg_repo: PostgresFaceRepository):
    rng = np.random.default_rng(101)
    uid = _uid("multi")
    embs = _three_angle_embeddings(rng)

    created_ids = pg_repo.enroll_user(
        UserInfo(user_id=uid, full_name="Nguyen Van Test", role="student", consent_signed=True),
        embs,
        model_version=MODEL_VERSION,
        admin_id="admin_test",
    )
    assert len(created_ids) == 3

    # Verify stored rows are encrypted in DB with 12-byte nonces
    with pg_repo.pool.connection() as conn:
        rows = conn.execute(
            """
            SELECT pose_bin, is_encrypted, octet_length(vector_data), octet_length(encryption_nonce)
            FROM face_embeddings
            WHERE user_id = %s
            ORDER BY pose_bin
            """,
            (uid,),
        ).fetchall()
    assert [r[0] for r in rows] == [-15, 0, 15]
    for _, is_enc, data_len, nonce_len in rows:
        assert is_enc is True
        assert data_len == 2048 + 16
        assert nonce_len == 12

    # Probe matching the +15 deg template -> must ACCEPT and report matched_pose_bin == 15
    probe_plus15 = embs[2].vector
    res = pg_repo.verify_1to1(uid, probe_plus15, MODEL_VERSION, door_id="TEST-D1", log_event=True)
    assert res.verdict == "ACCEPT"
    assert res.matched_pose_bin == 15
    assert res.matched_emb_id == created_ids[2]
    assert res.cosine_score is not None and res.cosine_score > 0.999

    # Random impostor probe -> must REJECT
    impostor = _rand_unit(rng)
    res_imp = pg_repo.verify_1to1(uid, impostor, MODEL_VERSION, door_id="TEST-D1", log_event=True)
    assert res_imp.verdict == "REJECT"


def test_pg_enroll_atomic_rollback(pg_repo: PostgresFaceRepository):
    """Exp 3.1: Failure mid-enrollment on vector 2/3 must roll back user & embeddings completely."""
    rng = np.random.default_rng(202)
    uid = _uid("rollback")
    embs = _three_angle_embeddings(rng)

    def fail_on_second(idx: int) -> None:
        if idx == 1:
            raise RuntimeError("Simulated crash before embedding 2/3")

    with pytest.raises(RuntimeError, match="Simulated crash"):
        pg_repo.enroll_user(
            UserInfo(user_id=uid, full_name="Rollback User", consent_signed=True),
            embs,
            model_version=MODEL_VERSION,
            admin_id="admin_test",
            _before_insert_hook=fail_on_second,
        )

    # Zero orphan rows allowed
    status, templates = pg_repo.get_user_embeddings(uid, MODEL_VERSION)
    assert status == "USER_NOT_FOUND"
    assert templates == []
    with pg_repo.pool.connection() as conn:
        emb_cnt = conn.execute(
            "SELECT COUNT(*) FROM face_embeddings WHERE user_id = %s", (uid,)
        ).fetchone()[0]
        audit_cnt = conn.execute(
            "SELECT COUNT(*) FROM admin_audit_logs WHERE target_user_id = %s", (uid,)
        ).fetchone()[0]
    assert emb_cnt == 0
    assert audit_cnt == 0


def test_pg_consent_and_status_enforcement(pg_repo: PostgresFaceRepository):
    """Decree 13/2023 consent gate + suspended/revoked users must be blocked immediately."""
    rng = np.random.default_rng(303)
    uid = _uid("status")
    embs = _three_angle_embeddings(rng)

    with pytest.raises(ValueError, match="consent_signed"):
        pg_repo.enroll_user(
            UserInfo(user_id=uid, full_name="No Consent", consent_signed=False),
            embs,
            model_version=MODEL_VERSION,
        )

    pg_repo.enroll_user(
        UserInfo(user_id=uid, full_name="Active User", consent_signed=True),
        embs,
        model_version=MODEL_VERSION,
    )
    assert pg_repo.update_user_status(uid, "revoked", admin_id="admin_test") is True

    res = pg_repo.verify_1to1(uid, embs[1].vector, MODEL_VERSION, log_event=False)
    assert res.verdict == "USER_INACTIVE"
    assert res.cosine_score is None


def test_pg_update_embeddings_atomic(pg_repo: PostgresFaceRepository):
    """Exp 3.2: Re-enrolling replaces all 3 old vectors immediately."""
    rng = np.random.default_rng(404)
    uid = _uid("update")
    old_embs = _three_angle_embeddings(rng)
    new_embs = _three_angle_embeddings(rng)

    pg_repo.enroll_user(
        UserInfo(user_id=uid, full_name="Update User", consent_signed=True),
        old_embs,
        model_version=MODEL_VERSION,
    )
    new_ids = pg_repo.update_user_embeddings(uid, new_embs, MODEL_VERSION, admin_id="admin_test")
    assert len(new_ids) == 3

    status, loaded = pg_repo.get_user_embeddings(uid, MODEL_VERSION)
    assert status == "OK"
    assert [t.embedding_id for t in loaded] == new_ids

    # New vector must ACCEPT; old unrelated vector must REJECT
    assert pg_repo.verify_1to1(uid, new_embs[0].vector, MODEL_VERSION, log_event=False).verdict == "ACCEPT"
    assert pg_repo.verify_1to1(uid, old_embs[0].vector, MODEL_VERSION, log_event=False).verdict == "REJECT"


def test_pg_model_version_isolation(pg_repo: PostgresFaceRepository):
    """Vectors registered under v1 must never be returned when verifying under v2."""
    rng = np.random.default_rng(505)
    uid = _uid("iso")
    pg_repo.enroll_user(
        UserInfo(user_id=uid, full_name="Model Isolation", consent_signed=True),
        _three_angle_embeddings(rng),
        model_version=MODEL_VERSION,
    )
    with pg_repo.pool.connection() as conn:
        with conn.transaction():
            conn.execute(
                """
                INSERT INTO model_registry (
                    model_version, detector_name, embedder_name, embedding_dim,
                    threshold_tau, aggregation_mode, expected_k
                ) VALUES ('__test_model_v2', 'scrfd_500m', 'adaface_ir50', 512, 0.2565, 'max', 3)
                ON CONFLICT (model_version) DO NOTHING
                """
            )
    status, templates = pg_repo.get_user_embeddings(uid, "__test_model_v2")
    assert status == "NO_TEMPLATE_FOR_MODEL"
    assert templates == []


def test_pg_delete_right_to_erasure(pg_repo: PostgresFaceRepository):
    """Exp 3.3: Hard delete wipes users + face_embeddings (CASCADE) while keeping logs."""
    rng = np.random.default_rng(606)
    uid = _uid("delete")
    embs = _three_angle_embeddings(rng)

    pg_repo.enroll_user(
        UserInfo(user_id=uid, full_name="Erase Me", consent_signed=True),
        embs,
        model_version=MODEL_VERSION,
        admin_id="admin_test",
    )
    pg_repo.verify_1to1(uid, embs[1].vector, MODEL_VERSION, door_id="DOOR-ERASE", log_event=True)

    assert pg_repo.delete_user(uid, admin_id="admin_dpo") is True

    # (a) User & embeddings completely erased
    status, templates = pg_repo.get_user_embeddings(uid, MODEL_VERSION)
    assert status == "USER_NOT_FOUND"
    assert templates == []
    with pg_repo.pool.connection() as conn:
        emb_cnt = conn.execute(
            "SELECT COUNT(*) FROM face_embeddings WHERE user_id = %s", (uid,)
        ).fetchone()[0]
        # (b) access_logs preserved
        acc_cnt = conn.execute(
            "SELECT COUNT(*) FROM access_logs WHERE claimed_user_id = %s", (uid,)
        ).fetchone()[0]
        # (c) admin_audit_logs recorded DELETE_USER
        aud_rows = conn.execute(
            "SELECT action, detail_json FROM admin_audit_logs WHERE target_user_id = %s ORDER BY audit_id",
            (uid,),
        ).fetchall()

    assert emb_cnt == 0
    assert acc_cnt >= 1
    assert any(action == "DELETE_USER" for action, _ in aud_rows)


def _age_templates(repo: PostgresFaceRepository, uid: str, days: int) -> None:
    with repo.pool.connection() as conn:
        with conn.transaction():
            conn.execute(
                "UPDATE face_embeddings SET created_at = NOW() - make_interval(days => %s) WHERE user_id = %s",
                (days, uid),
            )


def test_pg_reenroll_reminder_after_max_age(pg_repo: PostgresFaceRepository):
    from storage.config import TEMPLATE_MAX_AGE_DAYS

    assert TEMPLATE_MAX_AGE_DAYS == 180
    rng = np.random.default_rng(606)
    uid = _uid("age")
    embs = _three_angle_embeddings(rng)
    pg_repo.enroll_user(
        UserInfo(user_id=uid, full_name="Age User", consent_signed=True), embs, model_version=MODEL_VERSION
    )

    status, loaded = pg_repo.get_user_embeddings(uid, MODEL_VERSION)
    assert status == "OK" and all(t.created_at is not None for t in loaded)

    fresh = pg_repo.verify_1to1(uid, embs[1].vector, MODEL_VERSION, log_event=False)
    assert fresh.verdict == "ACCEPT" and fresh.reenroll_required is False

    _age_templates(pg_repo, uid, 179)
    assert pg_repo.verify_1to1(uid, embs[1].vector, MODEL_VERSION, log_event=False).reenroll_required is False

    _age_templates(pg_repo, uid, 181)
    old = pg_repo.verify_1to1(uid, embs[1].vector, MODEL_VERSION, log_event=True)
    assert old.verdict == "ACCEPT"  # reminder only, access is still granted
    assert old.reenroll_required is True

    impostor = pg_repo.verify_1to1(uid, _rand_unit(rng), MODEL_VERSION, log_event=False)
    assert impostor.verdict == "REJECT" and impostor.reenroll_required is False

    # Replacing the templates resets their age and clears the reminder
    pg_repo.update_user_embeddings(uid, embs, MODEL_VERSION, admin_id="admin_test", reason="periodic_reenroll")
    assert pg_repo.verify_1to1(uid, embs[1].vector, MODEL_VERSION, log_event=False).reenroll_required is False
    with pg_repo.pool.connection() as conn:
        detail = conn.execute(
            "SELECT detail_json FROM admin_audit_logs WHERE target_user_id = %s AND action = 'UPDATE_EMBEDDINGS'",
            (uid,),
        ).fetchone()[0]
    import json

    assert json.loads(detail)["reason"] == "periodic_reenroll"


def test_pg_periodic_reenroll_rejects_inactive_user(pg_repo: PostgresFaceRepository):
    rng = np.random.default_rng(707)
    uid = _uid("revoked")
    embs = _three_angle_embeddings(rng)
    old_ids = pg_repo.enroll_user(
        UserInfo(user_id=uid, full_name="Revoked User", consent_signed=True), embs, model_version=MODEL_VERSION
    )
    pg_repo.update_user_status(uid, "revoked", admin_id="admin_test")
    with pytest.raises(ValueError):
        pg_repo.update_user_embeddings(
            uid, _three_angle_embeddings(rng), MODEL_VERSION, admin_id="web_reenroll", reason="periodic_reenroll"
        )
    with pg_repo.pool.connection() as conn:
        ids = [r[0] for r in conn.execute(
            "SELECT embedding_id FROM face_embeddings WHERE user_id = %s ORDER BY pose_bin", (uid,)
        ).fetchall()]
    assert ids == old_ids  # nothing replaced
