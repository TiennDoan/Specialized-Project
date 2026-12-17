"""Storage layer for Intranet FaceID (Task 3 - A2 PostgreSQL 16, 1:1 multi-vector)."""
from .base_repo import FaceRepository
from .config import StorageSettings, generate_aes_key_b64, load_storage_settings
from .models import (
    AccessLogEvent,
    EmbeddingInput,
    ModelConfig,
    StoredEmbedding,
    UserInfo,
    VerificationResult,
)
from .pg_repo import PostgresFaceRepository
from .vector_codec import EMB_DIM, decode_vector, encode_vector, storage_gate

__all__ = [
    "AccessLogEvent",
    "EMB_DIM",
    "EmbeddingInput",
    "FaceRepository",
    "ModelConfig",
    "PostgresFaceRepository",
    "StorageSettings",
    "StoredEmbedding",
    "UserInfo",
    "VerificationResult",
    "decode_vector",
    "encode_vector",
    "generate_aes_key_b64",
    "load_storage_settings",
    "storage_gate",
]
