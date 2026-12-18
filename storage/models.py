"""Data models shared across FaceRepository implementations and the webcam pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np


@dataclass(frozen=True)
class ModelConfig:
    model_version: str
    detector_name: str
    embedder_name: str
    embedding_dim: int
    threshold_tau: float
    aggregation_mode: str  # 'max' | 'centroid'
    expected_k: int = 3
    is_active: bool = True


@dataclass(frozen=True)
class UserInfo:
    user_id: str
    full_name: str
    role: str = "student"           # 'student' | 'faculty' | 'admin'
    department: str | None = None
    status: str = "active"          # 'active' | 'suspended' | 'revoked'
    consent_signed: bool = True
    consent_at: datetime | None = None


@dataclass(frozen=True)
class EmbeddingInput:
    vector: np.ndarray
    pose_bin: int | None            # -15 | 0 | 15 for multi-vector samples; None for centroid
    yaw_deg: float | None = None
    sharpness_score: float | None = None
    det_score: float | None = None
    face_size_px: int | None = None
    embedding_type: str = "sample"  # 'sample' | 'centroid'
    embedding_id: str | None = None


@dataclass(frozen=True)
class StoredEmbedding:
    embedding_id: str
    user_id: str
    model_version: str
    embedding_type: str
    pose_bin: int | None
    vector: np.ndarray
    yaw_deg: float | None = None
    sharpness_score: float | None = None
    det_score: float | None = None
    face_size_px: int | None = None
    created_at: datetime | None = None  # None in JSON mode -> never due for re-enrollment


@dataclass(frozen=True)
class AccessLogEvent:
    door_id: str
    claimed_user_id: str | None
    matched_emb_id: str | None
    model_version: str
    cosine_score: float | None
    threshold_used: float
    verdict: str                    # 'ACCEPT' | 'REJECT' | 'FTA' | 'USER_NOT_FOUND' | 'USER_INACTIVE'
    latency_db_ms: float | None = None
    latency_total_ms: float | None = None


@dataclass(frozen=True)
class VerificationResult:
    claimed_user_id: str
    verdict: str                    # 'ACCEPT' | 'REJECT' | 'USER_NOT_FOUND' | 'USER_INACTIVE' | 'FTA'
    cosine_score: float | None
    threshold_used: float
    matched_emb_id: str | None = None
    matched_pose_bin: int | None = None
    per_pose_scores: dict[int | None, float] = field(default_factory=dict)
    latency_db_ms: float = 0.0
    latency_match_ms: float = 0.0
    reenroll_required: bool = False  # ACCEPT with templates older than TEMPLATE_MAX_AGE_DAYS
