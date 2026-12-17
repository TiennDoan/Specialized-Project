"""Vector invariants (Storage Gate), serialization (fp32/fp16/int8) & AES-256-GCM codec."""
from __future__ import annotations

import os
import struct

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

EMB_DIM = 512
L2_NORM_TOL = 1e-5
AES_NONCE_BYTES = 12
AES_KEY_BYTES = 32
INT8_HEADER_FMT = "<ff"  # (vmin, scale)
INT8_HEADER_BYTES = struct.calcsize(INT8_HEADER_FMT)


def storage_gate(vec: np.ndarray, dim: int = EMB_DIM) -> np.ndarray:
    """Enforce Task 3 data invariants before writing any embedding to storage.

    Invariants:
      1. 1-D vector with exact dimension (default 512).
      2. All values finite (no NaN / Inf).
      3. Unit L2 norm: | ||v||_2 - 1.0 | < 1e-5.
    """
    arr = np.asarray(vec, dtype=np.float32)
    if arr.shape != (dim,):
        raise ValueError(f"Storage gate failed: expected shape ({dim},), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Storage gate failed: vector contains NaN or Inf.")
    norm = float(np.linalg.norm(arr))
    if abs(norm - 1.0) >= L2_NORM_TOL:
        raise ValueError(f"Storage gate failed: vector is not L2-normalized (norm={norm:.6f}).")
    return arr


def make_aad(user_id: str, model_version: str, embedding_id: str) -> bytes:
    """Associated Authenticated Data binding ciphertext to its owning record."""
    return f"{user_id}|{model_version}|{embedding_id}".encode("utf-8")


def _pack_raw(arr: np.ndarray, vector_format: str) -> bytes:
    fmt = vector_format.lower()
    if fmt == "fp32":
        return arr.astype("<f4", copy=False).tobytes()
    if fmt == "fp16":
        return arr.astype("<f2", copy=False).tobytes()
    if fmt == "int8":
        vmin = float(arr.min())
        vmax = float(arr.max())
        scale = (vmax - vmin) / 255.0 if vmax > vmin else 1.0
        quantized = np.clip(np.round((arr - vmin) / scale), 0, 255).astype(np.uint8)
        return struct.pack(INT8_HEADER_FMT, vmin, scale) + quantized.tobytes()
    raise ValueError(f"Unsupported vector_format='{vector_format}'.")


def _unpack_raw(raw: bytes, vector_format: str, dim: int = EMB_DIM) -> np.ndarray:
    fmt = vector_format.lower()
    if fmt == "fp32":
        expected = dim * 4
        if len(raw) != expected:
            raise ValueError(f"Corrupt fp32 buffer: expected {expected} bytes, got {len(raw)}.")
        return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    if fmt == "fp16":
        expected = dim * 2
        if len(raw) != expected:
            raise ValueError(f"Corrupt fp16 buffer: expected {expected} bytes, got {len(raw)}.")
        return np.frombuffer(raw, dtype="<f2").astype(np.float32, copy=True)
    if fmt == "int8":
        expected = INT8_HEADER_BYTES + dim
        if len(raw) != expected:
            raise ValueError(f"Corrupt int8 buffer: expected {expected} bytes, got {len(raw)}.")
        vmin, scale = struct.unpack(INT8_HEADER_FMT, raw[:INT8_HEADER_BYTES])
        q = np.frombuffer(raw[INT8_HEADER_BYTES:], dtype=np.uint8).astype(np.float32)
        return (vmin + q * scale).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported vector_format='{vector_format}'.")


def encode_vector(
    vec: np.ndarray,
    vector_format: str = "fp32",
    aes_key: bytes | None = None,
    aad: bytes | None = None,
    dim: int = EMB_DIM,
) -> tuple[bytes, bytes | None]:
    """Validate, serialize (fp32/fp16/int8) and optionally encrypt with AES-256-GCM."""
    arr = storage_gate(vec, dim=dim)
    raw = _pack_raw(arr, vector_format)
    if aes_key is None:
        return raw, None
    if len(aes_key) != AES_KEY_BYTES:
        raise ValueError(f"AES-256-GCM requires a {AES_KEY_BYTES}-byte key, got {len(aes_key)}.")
    nonce = os.urandom(AES_NONCE_BYTES)
    ciphertext = AESGCM(aes_key).encrypt(nonce, raw, aad)
    return ciphertext, nonce


def decode_vector(
    data: bytes | memoryview,
    vector_format: str = "fp32",
    is_encrypted: bool = False,
    nonce: bytes | memoryview | None = None,
    aes_key: bytes | None = None,
    aad: bytes | None = None,
    dim: int = EMB_DIM,
) -> np.ndarray:
    """Optionally decrypt (AES-256-GCM) and deserialize a stored vector to float32."""
    raw = bytes(data)
    if is_encrypted:
        if aes_key is None or len(aes_key) != AES_KEY_BYTES:
            raise ValueError("Cannot decrypt encrypted embedding: valid 32-byte aes_key required.")
        if nonce is None:
            raise ValueError("Cannot decrypt encrypted embedding: missing 12-byte nonce.")
        nonce_bytes = bytes(nonce)
        if len(nonce_bytes) != AES_NONCE_BYTES:
            raise ValueError(f"Invalid AES-GCM nonce length: expected 12, got {len(nonce_bytes)}.")
        raw = AESGCM(aes_key).decrypt(nonce_bytes, raw, aad)
    return _unpack_raw(raw, vector_format, dim=dim)
