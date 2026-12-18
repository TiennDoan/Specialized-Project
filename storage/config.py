"""Configuration loader for Task 3 PostgreSQL storage and AES-256-GCM encryption."""
from __future__ import annotations

import base64
import os
from dataclasses import dataclass

from dotenv import load_dotenv

DEFAULT_MODEL_VERSION = "scrfd500m_mbf_w600k_v1"
TARGET_YAW_BINS: tuple[int, int, int] = (-15, 0, 15)
VALID_VECTOR_FORMATS = ("fp32", "fp16", "int8")
# "6 months": after this, an ACCEPT carries a reminder to re-capture the 3 angles (access still granted).
TEMPLATE_MAX_AGE_DAYS = 180


@dataclass(frozen=True)
class StorageSettings:
    database_url: str
    vector_format: str = "fp32"
    encrypt_vectors: bool = True
    aes_key: bytes | None = None
    door_id: str = "LAPTOP-DEV-01"
    model_version: str = DEFAULT_MODEL_VERSION
    target_yaw_bins: tuple[int, ...] = TARGET_YAW_BINS


def generate_aes_key_b64() -> str:
    """Generate a fresh 256-bit (32-byte) AES-GCM key encoded as base64."""
    return base64.b64encode(os.urandom(32)).decode("ascii")


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def decode_aes_key(key_b64: str) -> bytes:
    """Decode a base64-encoded 32-byte AES-256 key."""
    try:
        key = base64.b64decode(key_b64.strip(), validate=True)
    except Exception as exc:  # noqa: BLE001
        raise ValueError("FACEID_AES_KEY is not valid base64.") from exc
    if len(key) != 32:
        raise ValueError(f"FACEID_AES_KEY must decode to 32 bytes (AES-256), got {len(key)} bytes.")
    return key


def load_storage_settings(env_path: str | None = None) -> StorageSettings:
    """Load PostgreSQL and encryption settings from environment variables / .env."""
    load_dotenv(dotenv_path=env_path, override=False)

    database_url = os.getenv(
        "DATABASE_URL",
        "postgresql://faceid:faceid_dev_pass@127.0.0.1:5432/faceid_db",
    ).strip()

    vector_format = os.getenv("FACEID_VECTOR_FORMAT", "fp32").strip().lower()
    if vector_format not in VALID_VECTOR_FORMATS:
        raise ValueError(
            f"Unsupported FACEID_VECTOR_FORMAT='{vector_format}'. "
            f"Expected one of {VALID_VECTOR_FORMATS}."
        )

    encrypt_vectors = _parse_bool(os.getenv("FACEID_ENCRYPT_VECTORS"), default=True)
    raw_key = os.getenv("FACEID_AES_KEY", "").strip()
    aes_key: bytes | None = None
    if encrypt_vectors:
        if not raw_key or raw_key == "REPLACE_WITH_BASE64_32_BYTE_KEY":
            raise ValueError(
                "FACEID_ENCRYPT_VECTORS=true requires a valid 32-byte base64 FACEID_AES_KEY "
                "in .env or environment variables. Generate one with:\n"
                "  python -c \"import os, base64; print(base64.b64encode(os.urandom(32)).decode())\""
            )
        aes_key = decode_aes_key(raw_key)
    elif raw_key and raw_key != "REPLACE_WITH_BASE64_32_BYTE_KEY":
        # Allow decrypting legacy/encrypted rows even when new writes are plaintext.
        aes_key = decode_aes_key(raw_key)

    door_id = os.getenv("FACEID_DOOR_ID", "LAPTOP-DEV-01").strip() or "LAPTOP-DEV-01"

    return StorageSettings(
        database_url=database_url,
        vector_format=vector_format,
        encrypt_vectors=encrypt_vectors,
        aes_key=aes_key,
        door_id=door_id,
    )
