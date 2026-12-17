"""Task 3 Benchmark for A2 (PostgreSQL 16, 1:1 Multi-Vector K=3 angles: -15, 0, +15).

Runs:
  - Exp 1: 1:1 verification latency (p50 / p95 / p99) at 1, 10, and 50 concurrent threads
           with n=1,000 queries after warm-up (both sync and async access_logs).
  - Exp 4: Vector format quantization error (fp32 / fp16 / int8) + AES-256-GCM decrypt overhead.
  - Exp 5: PostgreSQL disk usage + Docker container RAM & Python RSS against NFR <= 500 MB.

Usage:
  python scripts/bench_pg_1to1.py --scales 100 5000 --queries 1000
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from storage import (  # noqa: E402
    EMB_DIM,
    PostgresFaceRepository,
    StorageSettings,
    decode_vector,
    encode_vector,
    load_storage_settings,
)
from storage.vector_codec import make_aad  # noqa: E402

MODEL_VERSION = "scrfd500m_mbf_w600k_v1"
POSE_BINS = (-15, 0, 15)
BENCH_PREFIX = "__bench_"
RAW_CSV = ROOT / "benchmark_result" / "db_benchmark_raw.csv"


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return (mat / norms).astype(np.float32)


def cleanup_bench_data(repo: PostgresFaceRepository) -> None:
    with repo.pool.connection() as conn:
        with conn.transaction():
            conn.execute("DELETE FROM users WHERE user_id LIKE %s", (BENCH_PREFIX + "%",))
            conn.execute("DELETE FROM access_logs WHERE claimed_user_id LIKE %s", (BENCH_PREFIX + "%",))
            conn.execute("DELETE FROM admin_audit_logs WHERE target_user_id LIKE %s", (BENCH_PREFIX + "%",))


def seed_synthetic_users(
    repo: PostgresFaceRepository,
    n_users: int,
    rng: np.random.Generator,
    vector_format: str,
    encrypt: bool,
    aes_key: bytes | None,
) -> list[str]:
    """Bulk-seed n_users x K=3 pose templates into PostgreSQL via fast COPY."""
    cleanup_bench_data(repo)
    user_ids = [f"{BENCH_PREFIX}{i:06d}" for i in range(n_users)]
    all_vecs = _normalize_rows(rng.standard_normal((n_users * 3, EMB_DIM)).astype(np.float32))
    enc_key = aes_key if encrypt else None

    t0 = time.perf_counter()
    with repo.pool.connection() as conn:
        with conn.transaction():
            with conn.cursor().copy(
                "COPY users (user_id, full_name, role, status, consent_signed, consent_at) FROM STDIN"
            ) as copy_u:
                for uid in user_ids:
                    copy_u.write_row((uid, f"Bench {uid}", "student", "active", True, "2026-12-09T00:00:00Z"))

            with conn.cursor().copy(
                """
                COPY face_embeddings (
                    embedding_id, user_id, model_version, embedding_type, pose_bin,
                    vector_format, is_encrypted, vector_data, encryption_nonce,
                    yaw_deg, sharpness_score, det_score, face_size_px, is_active
                ) FROM STDIN
                """
            ) as copy_e:
                idx = 0
                for uid in user_ids:
                    for pbin in POSE_BINS:
                        emb_id = str(uuid.uuid4())
                        aad = make_aad(uid, MODEL_VERSION, emb_id) if encrypt else None
                        payload, nonce = encode_vector(
                            all_vecs[idx], vector_format=vector_format, aes_key=enc_key, aad=aad
                        )
                        copy_e.write_row(
                            (
                                emb_id,
                                uid,
                                MODEL_VERSION,
                                "sample",
                                pbin,
                                vector_format,
                                encrypt,
                                payload,
                                nonce,
                                float(pbin),
                                150.0,
                                0.92,
                                160,
                                True,
                            )
                        )
                        idx += 1
        conn.execute("ANALYZE users; ANALYZE face_embeddings;")
    print(f"  Seeded {n_users:,} users ({n_users * 3:,} vectors) in {time.perf_counter() - t0:.2f}s")
    return user_ids


def get_pg_disk_mb(repo: PostgresFaceRepository) -> float:
    with repo.pool.connection() as conn:
        total_bytes = conn.execute(
            """
            SELECT
                pg_total_relation_size('users')
              + pg_total_relation_size('face_embeddings')
              + pg_total_relation_size('model_registry')
              + pg_total_relation_size('access_logs')
              + pg_total_relation_size('admin_audit_logs')
            """
        ).fetchone()[0]
    return float(total_bytes) / (1024 * 1024)


def get_docker_mem_mb(container_name: str = "faceid_postgres") -> float | None:
    try:
        out = subprocess.check_output(
            ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container_name],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        used = out.split("/")[0].strip()
        if used.endswith("GiB"):
            return float(used[:-3]) * 1024.0
        if used.endswith("MiB"):
            return float(used[:-3])
        if used.endswith("KiB"):
            return float(used[:-3]) / 1024.0
    except Exception:  # noqa: BLE001
        return None
    return None


def run_exp1_concurrency(
    repo: PostgresFaceRepository,
    user_ids: list[str],
    concurrency: int,
    n_queries: int,
    warmup: int,
    rng: np.random.Generator,
) -> tuple[list[float], int]:
    probes = _normalize_rows(rng.standard_normal((n_queries + warmup, EMB_DIM)).astype(np.float32))
    targets = [user_ids[i] for i in rng.integers(0, len(user_ids), size=n_queries + warmup)]

    # Warm-up
    for i in range(warmup):
        repo.verify_1to1(targets[i], probes[i], MODEL_VERSION, door_id="BENCH", log_event=False)

    latencies: list[float] = []
    errors = 0

    def _one(idx: int) -> float:
        t0 = time.perf_counter_ns()
        repo.verify_1to1(
            targets[warmup + idx],
            probes[warmup + idx],
            MODEL_VERSION,
            door_id="BENCH-D1",
            log_event=True,
        )
        return (time.perf_counter_ns() - t0) / 1e6

    if concurrency == 1:
        for i in range(n_queries):
            try:
                latencies.append(_one(i))
            except Exception:  # noqa: BLE001
                errors += 1
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_one, i) for i in range(n_queries)]
            for fut in concurrent.futures.as_completed(futs):
                try:
                    latencies.append(fut.result())
                except Exception:  # noqa: BLE001
                    errors += 1

    repo.flush_logs()
    return latencies, errors


def run_exp4_quant_and_encryption(rng: np.random.Generator, threshold: float = 0.3372) -> None:
    print("\n=== Experiment 4: Vector Format Quantization (V1-V3) & AES-256-GCM Overhead (V4) ===")
    n_pairs = 2000
    a = _normalize_rows(rng.standard_normal((n_pairs, EMB_DIM)).astype(np.float32))
    # Half impostor, half noisy genuine near threshold
    b = _normalize_rows(rng.standard_normal((n_pairs, EMB_DIM)).astype(np.float32))
    b[: n_pairs // 2] = _normalize_rows(0.6 * a[: n_pairs // 2] + 0.8 * b[: n_pairs // 2])
    baseline_scores = np.sum(a * b, axis=1)
    baseline_accept = baseline_scores >= threshold

    key = os.urandom(32)
    aad = make_aad("2352088", MODEL_VERSION, "bench-emb")

    configs = [
        ("V1 (fp32)", "fp32", None),
        ("V2 (fp16)", "fp16", None),
        ("V3 (int8)", "int8", None),
        ("V4 (fp32+AES-256-GCM)", "fp32", key),
    ]
    print(f"{'Format':24s} | {'Bytes/vec':>9s} | {'|ds| max':>10s} | {'Flip %':>7s} | {'Dec 3-vec p99 (ms)':>18s}")
    print("-" * 82)
    for label, fmt, aes_key in configs:
        errs = []
        flips = 0
        dec_times_3 = []
        byte_len = 0
        # Measure encode/decode accuracy across all pairs
        encoded_samples = []
        for i in range(n_pairs):
            ct, nonce = encode_vector(a[i], vector_format=fmt, aes_key=aes_key, aad=aad if aes_key else None)
            byte_len = len(ct) + (len(nonce) if nonce else 0)
            encoded_samples.append((ct, nonce))
            dec = decode_vector(
                ct, vector_format=fmt, is_encrypted=(aes_key is not None),
                nonce=nonce, aes_key=aes_key, aad=aad if aes_key else None,
            )
            s_q = float(np.dot(dec, b[i]))
            errs.append(abs(float(baseline_scores[i]) - s_q))
            if (s_q >= threshold) != bool(baseline_accept[i]):
                flips += 1

        # Measure 3-vector (K=3) decode/decrypt latency
        for i in range(0, 1500, 3):
            t0 = time.perf_counter_ns()
            for j in range(3):
                ct, nonce = encoded_samples[i + j]
                decode_vector(
                    ct, vector_format=fmt, is_encrypted=(aes_key is not None),
                    nonce=nonce, aes_key=aes_key, aad=aad if aes_key else None,
                )
            dec_times_3.append((time.perf_counter_ns() - t0) / 1e6)

        max_err = max(errs)
        flip_pct = flips / n_pairs * 100.0
        dec_p99 = float(np.percentile(dec_times_3, 99))
        print(f"{label:24s} | {byte_len:9d} | {max_err:10.6f} | {flip_pct:6.3f}% | {dec_p99:18.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 3 Benchmark - PostgreSQL 16 (A2), 1:1 K=3")
    ap.add_argument("--scales", type=int, nargs="+", default=[100, 5000])
    ap.add_argument("--concurrencies", type=int, nargs="+", default=[1, 10, 50])
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--keep-data", action="store_true", help="keep synthetic bench users after run")
    args = ap.parse_args()

    rng = np.random.default_rng(2026)
    settings = load_storage_settings()
    run_exp4_quant_and_encryption(rng)

    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    csv_rows: list[dict] = []

    print("\n=== Experiment 1 & 5: PostgreSQL 16 (A2) 1:1 Verification (K=3, AES-256-GCM) ===")
    print(f"Format={settings.vector_format} | Encrypted={settings.encrypt_vectors} | Queries={args.queries}")

    for async_log in (False, True):
        mode_tag = "async_log" if async_log else "sync_log"
        repo = PostgresFaceRepository(
            settings, min_pool_size=4, max_pool_size=30, async_logging=async_log
        )
        repo.init_schema()
        try:
            for scale in args.scales:
                print(f"\n--- Scale: {scale:,} users (K=3 -> {scale * 3:,} embeddings) [{mode_tag}] ---")
                uids = seed_synthetic_users(
                    repo, scale, rng, settings.vector_format, settings.encrypt_vectors, settings.aes_key
                )
                disk_mb = get_pg_disk_mb(repo)
                pg_ram_mb = get_docker_mem_mb() or 0.0
                py_rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

                for conc in args.concurrencies:
                    lats, errs = run_exp1_concurrency(
                        repo, uids, concurrency=conc, n_queries=args.queries, warmup=args.warmup, rng=rng
                    )
                    p50, p95, p99 = np.percentile(lats, [50, 95, 99])
                    pg_ram_after = get_docker_mem_mb() or pg_ram_mb
                    nfr_ok = "PASS" if (p99 <= 20.0 and errs == 0) else "FAIL"
                    print(
                        f"  threads={conc:2d} | p50={p50:5.2f} ms | p95={p95:5.2f} ms | p99={p99:5.2f} ms "
                        f"| err={errs} | PG_RAM={pg_ram_after:5.1f} MB | Disk={disk_mb:5.2f} MB | {nfr_ok}"
                    )
                    csv_rows.append(
                        {
                            "arch": f"A2_pg16_{mode_tag}",
                            "format": f"{settings.vector_format}+aes" if settings.encrypt_vectors else settings.vector_format,
                            "scale_users": scale,
                            "k_angles": 3,
                            "concurrency": conc,
                            "op_type": "verify_1to1",
                            "cache_state": "warm",
                            "p50_ms": round(float(p50), 3),
                            "p95_ms": round(float(p95), 3),
                            "p99_ms": round(float(p99), 3),
                            "pg_ram_mb": round(float(pg_ram_after), 2),
                            "py_rss_mb": round(float(py_rss_mb), 2),
                            "disk_mb": round(float(disk_mb), 2),
                            "errors": errs,
                            "status": nfr_ok,
                        }
                    )
                if not args.keep_data:
                    cleanup_bench_data(repo)
        finally:
            repo.close()

    with open(RAW_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\nSaved benchmark summary to {RAW_CSV}")


if __name__ == "__main__":
    main()
