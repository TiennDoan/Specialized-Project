"""PostgreSQL 16 (A2) implementation of FaceRepository for 1:1 multi-vector verification."""
from __future__ import annotations

import json
import queue
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from psycopg_pool import ConnectionPool

from .base_repo import FaceRepository
from .config import StorageSettings
from .models import (
    AccessLogEvent,
    EmbeddingInput,
    ModelConfig,
    StoredEmbedding,
    UserInfo,
)
from .vector_codec import decode_vector, encode_vector, make_aad

SCHEMA_PATH = Path(__file__).with_name("schema_pg.sql")
VALID_POSE_BINS = {-15, 0, 15}


class PostgresFaceRepository(FaceRepository):
    """ACID PostgreSQL 16 repository storing 3-angle (-15, 0, +15) BYTEA embeddings.

    Supports fp32/fp16/int8 serialization, optional AES-256-GCM application-level
    encryption, model_version isolation, hard-delete with CASCADE, and optional
    asynchronous access-log writing.
    """

    def __init__(
        self,
        settings: StorageSettings,
        min_pool_size: int = 2,
        max_pool_size: int = 20,
        async_logging: bool = False,
    ) -> None:
        self.settings = settings
        self._aes_key = settings.aes_key
        self._encrypt = settings.encrypt_vectors
        self._vector_format = settings.vector_format
        self._model_cache: dict[str, ModelConfig] = {}

        self.pool = ConnectionPool(
            conninfo=settings.database_url,
            min_size=min_pool_size,
            max_size=max_pool_size,
            open=True,
        )

        self._async_logging = async_logging
        self._log_queue: queue.Queue[AccessLogEvent | None] | None = None
        self._log_thread: threading.Thread | None = None
        if async_logging:
            self._log_queue = queue.Queue(maxsize=10000)
            self._log_thread = threading.Thread(
                target=self._log_worker, name="pg-access-logger", daemon=True
            )
            self._log_thread.start()

    def init_schema(self) -> None:
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.pool.connection() as conn:
            with conn.transaction():
                conn.execute(sql)
        self._model_cache.clear()

    def get_model_config(self, model_version: str, use_cache: bool = True) -> ModelConfig:
        if use_cache and model_version in self._model_cache:
            return self._model_cache[model_version]
        with self.pool.connection() as conn:
            row = conn.execute(
                """
                SELECT model_version, detector_name, embedder_name, embedding_dim,
                       threshold_tau, aggregation_mode, expected_k, is_active
                FROM model_registry
                WHERE model_version = %s
                """,
                (model_version,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown model_version '{model_version}' in model_registry.")
        cfg = ModelConfig(
            model_version=row[0],
            detector_name=row[1],
            embedder_name=row[2],
            embedding_dim=int(row[3]),
            threshold_tau=float(row[4]),
            aggregation_mode=row[5],
            expected_k=int(row[6]),
            is_active=bool(row[7]),
        )
        self._model_cache[model_version] = cfg
        return cfg

    @staticmethod
    def _validate_embeddings(embeddings: list[EmbeddingInput]) -> None:
        if not embeddings:
            raise ValueError("At least one embedding is required for enrollment.")
        seen_bins: set[int] = set()
        for emb in embeddings:
            if emb.embedding_type == "sample":
                if emb.pose_bin not in VALID_POSE_BINS:
                    raise ValueError(
                        f"Multi-vector sample requires pose_bin in {sorted(VALID_POSE_BINS)}, "
                        f"got {emb.pose_bin}."
                    )
                if emb.pose_bin in seen_bins:
                    raise ValueError(f"Duplicate pose_bin={emb.pose_bin} in enrollment batch.")
                seen_bins.add(emb.pose_bin)

    def _insert_embeddings_tx(
        self,
        conn,
        user_id: str,
        model_version: str,
        embeddings: list[EmbeddingInput],
        dim: int,
        before_insert_hook: Callable[[int], None] | None = None,
    ) -> list[str]:
        created_ids: list[str] = []
        aes_key = self._aes_key if self._encrypt else None
        for idx, emb in enumerate(embeddings):
            if before_insert_hook is not None:
                before_insert_hook(idx)
            emb_id = emb.embedding_id or str(uuid.uuid4())
            aad = make_aad(user_id, model_version, emb_id) if self._encrypt else None
            payload, nonce = encode_vector(
                emb.vector,
                vector_format=self._vector_format,
                aes_key=aes_key,
                aad=aad,
                dim=dim,
            )
            conn.execute(
                """
                INSERT INTO face_embeddings (
                    embedding_id, user_id, model_version, embedding_type, pose_bin,
                    vector_format, is_encrypted, vector_data, encryption_nonce,
                    yaw_deg, sharpness_score, det_score, face_size_px, is_active
                ) VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s, TRUE
                )
                """,
                (
                    emb_id,
                    user_id,
                    model_version,
                    emb.embedding_type,
                    emb.pose_bin,
                    self._vector_format,
                    self._encrypt,
                    payload,
                    nonce,
                    emb.yaw_deg,
                    emb.sharpness_score,
                    emb.det_score,
                    emb.face_size_px,
                ),
            )
            created_ids.append(emb_id)
        return created_ids

    def enroll_user(
        self,
        user_info: UserInfo,
        embeddings: list[EmbeddingInput],
        model_version: str,
        admin_id: str = "system",
        overwrite: bool = False,
        _before_insert_hook: Callable[[int], None] | None = None,
    ) -> list[str]:
        if not user_info.user_id.strip():
            raise ValueError("user_id cannot be empty.")
        if not user_info.full_name.strip():
            raise ValueError("full_name cannot be empty.")
        if not user_info.consent_signed:
            raise ValueError(
                "Biometric enrollment denied (Decree 13/2023/ND-CP): consent_signed must be True."
            )
        self._validate_embeddings(embeddings)
        cfg = self.get_model_config(model_version)
        consent_at = user_info.consent_at or datetime.now(timezone.utc)

        with self.pool.connection() as conn:
            with conn.transaction():
                exists = conn.execute(
                    "SELECT 1 FROM users WHERE user_id = %s",
                    (user_info.user_id,),
                ).fetchone()

                if exists and not overwrite:
                    raise ValueError(
                        f"User '{user_info.user_id}' already exists. Pass overwrite=True to re-enroll."
                    )

                if exists:
                    conn.execute(
                        """
                        UPDATE users
                        SET full_name = %s, role = %s, department = %s,
                            status = %s, consent_signed = %s, consent_at = %s,
                            updated_at = NOW()
                        WHERE user_id = %s
                        """,
                        (
                            user_info.full_name,
                            user_info.role,
                            user_info.department,
                            user_info.status,
                            user_info.consent_signed,
                            consent_at,
                            user_info.user_id,
                        ),
                    )
                    conn.execute(
                        """
                        DELETE FROM face_embeddings
                        WHERE user_id = %s AND model_version = %s
                        """,
                        (user_info.user_id, model_version),
                    )
                    audit_action = "ENROLL_FACE"
                else:
                    conn.execute(
                        """
                        INSERT INTO users (
                            user_id, full_name, role, department, status,
                            consent_signed, consent_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            user_info.user_id,
                            user_info.full_name,
                            user_info.role,
                            user_info.department,
                            user_info.status,
                            user_info.consent_signed,
                            consent_at,
                        ),
                    )
                    audit_action = "CREATE_USER"

                created_ids = self._insert_embeddings_tx(
                    conn,
                    user_id=user_info.user_id,
                    model_version=model_version,
                    embeddings=embeddings,
                    dim=cfg.embedding_dim,
                    before_insert_hook=_before_insert_hook,
                )

                detail = json.dumps(
                    {
                        "model_version": model_version,
                        "n_embeddings": len(created_ids),
                        "pose_bins": [e.pose_bin for e in embeddings],
                        "vector_format": self._vector_format,
                        "is_encrypted": self._encrypt,
                        "overwrite": bool(exists),
                    }
                )
                conn.execute(
                    """
                    INSERT INTO admin_audit_logs (admin_id, action, target_user_id, detail_json)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (admin_id, audit_action, user_info.user_id, detail),
                )
        return created_ids

    def get_user_embeddings(
        self,
        user_id: str,
        model_version: str,
    ) -> tuple[str, list[StoredEmbedding]]:
        """Single-round-trip 1:1 fetch enforcing user status, consent, and model_version."""
        with self.pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT u.status, u.consent_signed,
                       e.embedding_id, e.embedding_type, e.pose_bin,
                       e.vector_format, e.is_encrypted, e.vector_data, e.encryption_nonce,
                       e.yaw_deg, e.sharpness_score, e.det_score, e.face_size_px,
                       e.created_at
                FROM users u
                LEFT JOIN face_embeddings e
                  ON e.user_id = u.user_id
                 AND e.model_version = %s
                 AND e.is_active = TRUE
                WHERE u.user_id = %s
                ORDER BY e.pose_bin ASC NULLS LAST
                """,
                (model_version, user_id),
            ).fetchall()

        if not rows:
            return "USER_NOT_FOUND", []

        user_status, consent_signed = rows[0][0], bool(rows[0][1])
        if user_status != "active" or not consent_signed:
            return "USER_INACTIVE", []

        if rows[0][2] is None:
            return "NO_TEMPLATE_FOR_MODEL", []

        templates: list[StoredEmbedding] = []
        for row in rows:
            emb_id = row[2]
            is_enc = bool(row[6])
            aad = make_aad(user_id, model_version, emb_id) if is_enc else None
            vec = decode_vector(
                data=row[7],
                vector_format=row[5],
                is_encrypted=is_enc,
                nonce=row[8],
                aes_key=self._aes_key,
                aad=aad,
            )
            templates.append(
                StoredEmbedding(
                    embedding_id=emb_id,
                    user_id=user_id,
                    model_version=model_version,
                    embedding_type=row[3],
                    pose_bin=int(row[4]) if row[4] is not None else None,
                    vector=vec,
                    yaw_deg=float(row[9]) if row[9] is not None else None,
                    sharpness_score=float(row[10]) if row[10] is not None else None,
                    det_score=float(row[11]) if row[11] is not None else None,
                    face_size_px=int(row[12]) if row[12] is not None else None,
                    created_at=row[13],
                )
            )
        return "OK", templates

    def update_user_embeddings(
        self,
        user_id: str,
        new_embeddings: list[EmbeddingInput],
        model_version: str,
        admin_id: str = "system",
        reason: str | None = None,
    ) -> list[str]:
        self._validate_embeddings(new_embeddings)
        cfg = self.get_model_config(model_version)

        with self.pool.connection() as conn:
            with conn.transaction():
                row = conn.execute(
                    # Row lock serializes concurrent re-enrollments of the same user.
                    "SELECT consent_signed, status FROM users WHERE user_id = %s FOR UPDATE",
                    (user_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"User '{user_id}' not found.")
                if not row[0]:
                    raise ValueError(
                        f"Cannot update biometric templates for '{user_id}': consent_signed is False."
                    )
                # Self-service refresh must not collect biometrics for a suspended/revoked account
                # (status may change between /api/reenroll/start and this commit).
                if reason == "periodic_reenroll" and row[1] != "active":
                    raise ValueError(f"Cannot re-enroll '{user_id}': account status is '{row[1]}'.")

                conn.execute(
                    """
                    DELETE FROM face_embeddings
                    WHERE user_id = %s AND model_version = %s
                    """,
                    (user_id, model_version),
                )
                created_ids = self._insert_embeddings_tx(
                    conn,
                    user_id=user_id,
                    model_version=model_version,
                    embeddings=new_embeddings,
                    dim=cfg.embedding_dim,
                )
                conn.execute(
                    "UPDATE users SET updated_at = NOW() WHERE user_id = %s",
                    (user_id,),
                )
                detail = json.dumps(
                    {
                        "model_version": model_version,
                        "n_embeddings": len(created_ids),
                        "pose_bins": [e.pose_bin for e in new_embeddings],
                        "vector_format": self._vector_format,
                        "is_encrypted": self._encrypt,
                        "reason": reason,
                    }
                )
                conn.execute(
                    """
                    INSERT INTO admin_audit_logs (admin_id, action, target_user_id, detail_json)
                    VALUES (%s, 'UPDATE_EMBEDDINGS', %s, %s)
                    """,
                    (admin_id, user_id, detail),
                )
        return created_ids

    def update_user_status(
        self,
        user_id: str,
        status: str,
        admin_id: str = "system",
    ) -> bool:
        if status not in ("active", "suspended", "revoked"):
            raise ValueError(f"Invalid status '{status}'.")
        with self.pool.connection() as conn:
            with conn.transaction():
                cur = conn.execute(
                    """
                    UPDATE users
                    SET status = %s, updated_at = NOW()
                    WHERE user_id = %s
                    """,
                    (status, user_id),
                )
                if cur.rowcount == 0:
                    return False
                action = "REVOKE" if status == "revoked" else "UPDATE_USER"
                conn.execute(
                    """
                    INSERT INTO admin_audit_logs (admin_id, action, target_user_id, detail_json)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (admin_id, action, user_id, json.dumps({"new_status": status})),
                )
        return True

    def delete_user(self, user_id: str, admin_id: str = "system") -> bool:
        """Hard-delete user (CASCADE wipes all face_embeddings) and audit the erasure."""
        with self.pool.connection() as conn:
            with conn.transaction():
                emb_count = conn.execute(
                    "SELECT COUNT(*) FROM face_embeddings WHERE user_id = %s",
                    (user_id,),
                ).fetchone()[0]
                cur = conn.execute(
                    "DELETE FROM users WHERE user_id = %s",
                    (user_id,),
                )
                if cur.rowcount == 0:
                    return False
                conn.execute(
                    """
                    INSERT INTO admin_audit_logs (admin_id, action, target_user_id, detail_json)
                    VALUES (%s, 'DELETE_USER', %s, %s)
                    """,
                    (
                        admin_id,
                        user_id,
                        json.dumps({"erased_embeddings": int(emb_count), "hard_delete": True}),
                    ),
                )
        return True

    def _insert_access_log_sync(self, event: AccessLogEvent) -> None:
        with self.pool.connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    INSERT INTO access_logs (
                        door_id, claimed_user_id, matched_emb_id, model_version,
                        cosine_score, threshold_used, verdict,
                        latency_db_ms, latency_total_ms
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        event.door_id,
                        event.claimed_user_id,
                        event.matched_emb_id,
                        event.model_version,
                        event.cosine_score,
                        event.threshold_used,
                        event.verdict,
                        event.latency_db_ms,
                        event.latency_total_ms,
                    ),
                )

    def _log_worker(self) -> None:
        assert self._log_queue is not None
        while True:
            item = self._log_queue.get()
            try:
                if item is None:
                    return
                self._insert_access_log_sync(item)
            finally:
                self._log_queue.task_done()

    def log_access(self, event: AccessLogEvent) -> None:
        if self._async_logging and self._log_queue is not None:
            self._log_queue.put(event)
        else:
            self._insert_access_log_sync(event)

    def flush_logs(self) -> None:
        if self._log_queue is not None:
            self._log_queue.join()

    def list_users(self, model_version: str | None = None) -> list[dict]:
        with self.pool.connection() as conn:
            if model_version:
                rows = conn.execute(
                    """
                    SELECT u.user_id, u.full_name, u.role, u.status, u.consent_signed,
                           COUNT(e.embedding_id) AS n_embeddings,
                           ARRAY_AGG(e.pose_bin ORDER BY e.pose_bin)
                               FILTER (WHERE e.pose_bin IS NOT NULL) AS pose_bins
                    FROM users u
                    LEFT JOIN face_embeddings e
                      ON e.user_id = u.user_id
                     AND e.model_version = %s
                     AND e.is_active = TRUE
                    GROUP BY u.user_id
                    ORDER BY u.user_id
                    """,
                    (model_version,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT u.user_id, u.full_name, u.role, u.status, u.consent_signed,
                           COUNT(e.embedding_id) AS n_embeddings,
                           ARRAY_AGG(e.pose_bin ORDER BY e.pose_bin)
                               FILTER (WHERE e.pose_bin IS NOT NULL) AS pose_bins
                    FROM users u
                    LEFT JOIN face_embeddings e
                      ON e.user_id = u.user_id
                     AND e.is_active = TRUE
                    GROUP BY u.user_id
                    ORDER BY u.user_id
                    """
                ).fetchall()
        return [
            {
                "user_id": r[0],
                "full_name": r[1],
                "role": r[2],
                "status": r[3],
                "consent_signed": bool(r[4]),
                "n_embeddings": int(r[5]),
                "pose_bins": list(r[6]) if r[6] else [],
            }
            for r in rows
        ]

    def list_recent_access_logs(self, limit: int = 15) -> list[dict]:
        """Fetch latest 1:1 verification events from access_logs (newest first)."""
        lim = max(1, min(int(limit), 100))
        with self.pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT log_id, door_id, claimed_user_id, matched_emb_id, model_version,
                       cosine_score, threshold_used, verdict,
                       latency_db_ms, latency_total_ms, created_at
                FROM access_logs
                ORDER BY created_at DESC, log_id DESC
                LIMIT %s
                """,
                (lim,),
            ).fetchall()
        return [
            {
                "log_id": int(r[0]),
                "door_id": r[1],
                "claimed_user_id": r[2],
                "matched_emb_id": r[3],
                "model_version": r[4],
                "cosine_score": round(float(r[5]), 4) if r[5] is not None else None,
                "threshold_used": round(float(r[6]), 4),
                "verdict": r[7],
                "latency_db_ms": round(float(r[8]), 2) if r[8] is not None else None,
                "latency_total_ms": round(float(r[9]), 2) if r[9] is not None else None,
                "created_at": r[10].isoformat() if r[10] is not None else None,
            }
            for r in rows
        ]

    def close(self) -> None:
        if self._log_queue is not None and self._log_thread is not None:
            self._log_queue.put(None)
            self._log_thread.join(timeout=5.0)
        self.pool.close()
