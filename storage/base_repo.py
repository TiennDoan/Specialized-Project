"""Abstract FaceRepository contract (Task 3 -> Task 4 interface) for 1:1 verification."""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone

import numpy as np

from .config import TEMPLATE_MAX_AGE_DAYS
from .models import (
    AccessLogEvent,
    EmbeddingInput,
    ModelConfig,
    StoredEmbedding,
    UserInfo,
    VerificationResult,
)
from .vector_codec import storage_gate


class FaceRepository(ABC):
    """Data-access contract for 1:1 face verification & biometric CRUD."""

    @abstractmethod
    def init_schema(self) -> None:
        """Create required tables, indexes, and seed default model_registry entries."""

    @abstractmethod
    def get_model_config(self, model_version: str) -> ModelConfig:
        """Fetch threshold and aggregation configuration for a model_version."""

    @abstractmethod
    def enroll_user(
        self,
        user_info: UserInfo,
        embeddings: list[EmbeddingInput],
        model_version: str,
        admin_id: str = "system",
        overwrite: bool = False,
    ) -> list[str]:
        """Atomically enroll a user and their K angle embeddings (FR-01).

        Returns the list of created embedding_ids.
        """

    @abstractmethod
    def get_user_embeddings(
        self,
        user_id: str,
        model_version: str,
    ) -> tuple[str, list[StoredEmbedding]]:
        """Fetch active embeddings for 1:1 verification (FR-02).

        Returns (lookup_status, templates) where lookup_status is one of:
          - 'OK': active, consented user with >= 1 active embedding for model_version
          - 'USER_NOT_FOUND': user_id does not exist
          - 'USER_INACTIVE': user is suspended/revoked or consent_signed is False
          - 'NO_TEMPLATE_FOR_MODEL': user exists & active, but no template for model_version
        """

    @staticmethod
    def templates_due_for_reenroll(templates: list[StoredEmbedding], now: datetime | None = None) -> bool:
        """True if the oldest template is older than TEMPLATE_MAX_AGE_DAYS (unknown age -> False)."""
        ages = [t.created_at for t in templates if t.created_at is not None]
        if not ages:
            return False
        now = now or datetime.now(timezone.utc)
        return now - min(ages) > timedelta(days=TEMPLATE_MAX_AGE_DAYS)

    @abstractmethod
    def update_user_embeddings(
        self,
        user_id: str,
        new_embeddings: list[EmbeddingInput],
        model_version: str,
        admin_id: str = "system",
        reason: str | None = None,
    ) -> list[str]:
        """Atomically replace a user's active embeddings for a given model_version."""

    @abstractmethod
    def update_user_status(
        self,
        user_id: str,
        status: str,
        admin_id: str = "system",
    ) -> bool:
        """Update user status ('active' | 'suspended' | 'revoked') with audit logging."""

    @abstractmethod
    def delete_user(self, user_id: str, admin_id: str = "system") -> bool:
        """Hard-delete a user and CASCADE-delete all biometric templates (Decree 13/2023).

        Preserves access_logs and records DELETE_USER in admin_audit_logs.
        """

    @abstractmethod
    def log_access(self, event: AccessLogEvent) -> None:
        """Record a 1:1 verification attempt in access_logs."""

    @abstractmethod
    def list_users(self, model_version: str | None = None) -> list[dict]:
        """Return non-sensitive user summaries and enrolled pose counts."""

    @abstractmethod
    def close(self) -> None:
        """Flush pending logs and release database connections."""

    @staticmethod
    def score_probe(
        probe_vector: np.ndarray,
        templates: list[StoredEmbedding],
        aggregation_mode: str = "max",
    ) -> tuple[float, StoredEmbedding, dict[int | None, float]]:
        """Score a probe embedding against K stored templates (max or centroid)."""
        probe = storage_gate(probe_vector)
        if not templates:
            raise ValueError("Cannot score probe against an empty template list.")

        per_pose: dict[int | None, float] = {}
        mat = np.stack([t.vector for t in templates], axis=0)  # (K, 512)
        scores = mat @ probe  # (K,)

        for tmpl, s in zip(templates, scores):
            per_pose[tmpl.pose_bin] = float(s)

        if aggregation_mode == "max":
            best_idx = int(np.argmax(scores))
            return float(scores[best_idx]), templates[best_idx], per_pose

        if aggregation_mode == "centroid":
            centroid = np.mean(mat, axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm <= 0:
                raise ValueError("Stored templates produced zero-norm centroid.")
            centroid = centroid / norm
            score = float(np.dot(centroid, probe))
            best_idx = int(np.argmax(scores))
            return score, templates[best_idx], per_pose

        raise ValueError(f"Unsupported aggregation_mode='{aggregation_mode}'.")

    def verify_1to1(
        self,
        claimed_user_id: str,
        probe_vector: np.ndarray,
        model_version: str,
        door_id: str = "LAPTOP-DEV-01",
        log_event: bool = True,
        ai_latency_ms: float = 0.0,
    ) -> VerificationResult:
        """End-to-end 1:1 verification combining lookup, scoring, and optional logging."""
        import time

        cfg = self.get_model_config(model_version)

        t0 = time.perf_counter()
        lookup_status, templates = self.get_user_embeddings(claimed_user_id, model_version)
        t_db_ms = (time.perf_counter() - t0) * 1000.0

        if lookup_status != "OK":
            verdict = "USER_INACTIVE" if lookup_status == "USER_INACTIVE" else "USER_NOT_FOUND"
            result = VerificationResult(
                claimed_user_id=claimed_user_id,
                verdict=verdict,
                cosine_score=None,
                threshold_used=cfg.threshold_tau,
                latency_db_ms=t_db_ms,
                latency_match_ms=0.0,
            )
            if log_event:
                self.log_access(
                    AccessLogEvent(
                        door_id=door_id,
                        claimed_user_id=claimed_user_id,
                        matched_emb_id=None,
                        model_version=model_version,
                        cosine_score=None,
                        threshold_used=cfg.threshold_tau,
                        verdict=verdict,
                        latency_db_ms=t_db_ms,
                        latency_total_ms=ai_latency_ms + t_db_ms,
                    )
                )
            return result

        t1 = time.perf_counter()
        score, matched, per_pose = self.score_probe(
            probe_vector, templates, aggregation_mode=cfg.aggregation_mode
        )
        t_match_ms = (time.perf_counter() - t1) * 1000.0
        verdict = "ACCEPT" if score >= cfg.threshold_tau else "REJECT"

        result = VerificationResult(
            reenroll_required=verdict == "ACCEPT" and self.templates_due_for_reenroll(templates),
            claimed_user_id=claimed_user_id,
            verdict=verdict,
            cosine_score=score,
            threshold_used=cfg.threshold_tau,
            matched_emb_id=matched.embedding_id,
            matched_pose_bin=matched.pose_bin,
            per_pose_scores=per_pose,
            latency_db_ms=t_db_ms,
            latency_match_ms=t_match_ms,
        )
        if log_event:
            self.log_access(
                AccessLogEvent(
                    door_id=door_id,
                    claimed_user_id=claimed_user_id,
                    matched_emb_id=matched.embedding_id,
                    model_version=model_version,
                    cosine_score=score,
                    threshold_used=cfg.threshold_tau,
                    verdict=verdict,
                    latency_db_ms=t_db_ms,
                    latency_total_ms=ai_latency_ms + t_db_ms + t_match_ms,
                )
            )
        return result
