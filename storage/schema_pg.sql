-- =============================================================================
-- Intranet FaceID - Task 3 PostgreSQL 16 Schema (A2, 1:1 Verification)
-- Multi-vector 3-angle templates: yaw bins (-15, 0, +15) degrees, K = 3
-- Complies with Decree 13/2023/ND-CP (consent, no raw images, AES-256-GCM,
-- hard delete with CASCADE, decoupled audit/access logs).
-- =============================================================================

-- 1. AI pipeline model registry & decision thresholds
CREATE TABLE IF NOT EXISTS model_registry (
    model_version    VARCHAR(64) PRIMARY KEY,
    detector_name    VARCHAR(64) NOT NULL,
    embedder_name    VARCHAR(64) NOT NULL,
    embedding_dim    INTEGER NOT NULL DEFAULT 512 CHECK (embedding_dim > 0),
    threshold_tau    REAL NOT NULL,
    aggregation_mode VARCHAR(16) NOT NULL DEFAULT 'max'
                     CHECK (aggregation_mode IN ('max', 'centroid')),
    expected_k       INTEGER NOT NULL DEFAULT 3 CHECK (expected_k > 0),
    is_active        BOOLEAN NOT NULL DEFAULT TRUE,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. User profiles (Students, Faculty, Admins) + Consent tracking
CREATE TABLE IF NOT EXISTS users (
    user_id          VARCHAR(32) PRIMARY KEY,
    full_name        VARCHAR(128) NOT NULL,
    role             VARCHAR(16) NOT NULL DEFAULT 'student'
                     CHECK (role IN ('student', 'faculty', 'admin')),
    department       VARCHAR(64),
    status           VARCHAR(16) NOT NULL DEFAULT 'active'
                     CHECK (status IN ('active', 'suspended', 'revoked')),
    consent_signed   BOOLEAN NOT NULL DEFAULT FALSE,
    consent_at       TIMESTAMPTZ,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. Multi-vector face embeddings (K=3 angle samples: -15, 0, +15 deg; or centroid)
CREATE TABLE IF NOT EXISTS face_embeddings (
    embedding_id     VARCHAR(36) PRIMARY KEY,
    user_id          VARCHAR(32) NOT NULL
                     REFERENCES users(user_id) ON DELETE CASCADE,
    model_version    VARCHAR(64) NOT NULL
                     REFERENCES model_registry(model_version),
    embedding_type   VARCHAR(16) NOT NULL DEFAULT 'sample'
                     CHECK (embedding_type IN ('sample', 'centroid')),
    pose_bin         SMALLINT
                     CHECK (pose_bin IS NULL OR pose_bin IN (-15, 0, 15)),
    vector_format    VARCHAR(16) NOT NULL DEFAULT 'fp32'
                     CHECK (vector_format IN ('fp32', 'fp16', 'int8')),
    is_encrypted     BOOLEAN NOT NULL DEFAULT FALSE,
    vector_data      BYTEA NOT NULL,
    encryption_nonce BYTEA,
    yaw_deg          REAL,
    sharpness_score  REAL,
    det_score        REAL,
    face_size_px     INTEGER,
    is_active        BOOLEAN NOT NULL DEFAULT TRUE,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_encryption_nonce CHECK (
        (is_encrypted = FALSE AND encryption_nonce IS NULL)
        OR (is_encrypted = TRUE AND octet_length(encryption_nonce) = 12)
    ),
    CONSTRAINT chk_sample_has_pose_bin CHECK (
        embedding_type <> 'sample' OR pose_bin IS NOT NULL
    )
);

-- Fast O(log N) 1:1 lookup by (user_id, model_version, is_active)
CREATE INDEX IF NOT EXISTS idx_face_emb_lookup
    ON face_embeddings (user_id, model_version, is_active);

-- At most one active embedding per (user_id, model_version, pose_bin)
CREATE UNIQUE INDEX IF NOT EXISTS uq_face_emb_active_pose
    ON face_embeddings (user_id, model_version, pose_bin)
    WHERE is_active = TRUE AND pose_bin IS NOT NULL;

-- 4. 1:1 Verification access logs (no hard FK to users so logs survive hard delete)
CREATE TABLE IF NOT EXISTS access_logs (
    log_id           BIGSERIAL PRIMARY KEY,
    door_id          VARCHAR(32) NOT NULL,
    claimed_user_id  VARCHAR(32),
    matched_emb_id   VARCHAR(36),
    model_version    VARCHAR(64) NOT NULL,
    cosine_score     REAL,
    threshold_used   REAL NOT NULL,
    verdict          VARCHAR(16) NOT NULL
                     CHECK (verdict IN ('ACCEPT', 'REJECT', 'FTA', 'SPOOF', 'USER_NOT_FOUND', 'USER_INACTIVE')),
    latency_db_ms    REAL,
    latency_total_ms REAL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- No migrations: re-apply the verdict CHECK so existing databases accept SPOOF (anti-spoofing).
ALTER TABLE access_logs DROP CONSTRAINT IF EXISTS access_logs_verdict_check;
ALTER TABLE access_logs ADD CONSTRAINT access_logs_verdict_check
    CHECK (verdict IN ('ACCEPT', 'REJECT', 'FTA', 'SPOOF', 'USER_NOT_FOUND', 'USER_INACTIVE'));

CREATE INDEX IF NOT EXISTS idx_access_logs_time
    ON access_logs (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_access_logs_user
    ON access_logs (claimed_user_id, created_at DESC);

-- 5. Admin CRUD audit trail (never stores raw vectors; survives user hard delete)
CREATE TABLE IF NOT EXISTS admin_audit_logs (
    audit_id         BIGSERIAL PRIMARY KEY,
    admin_id         VARCHAR(32) NOT NULL,
    action           VARCHAR(32) NOT NULL
                     CHECK (action IN ('CREATE_USER', 'ENROLL_FACE', 'UPDATE_USER',
                                       'UPDATE_EMBEDDINGS', 'DELETE_USER', 'REVOKE')),
    target_user_id   VARCHAR(32) NOT NULL,
    detail_json      TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_admin_audit_target
    ON admin_audit_logs (target_user_id, created_at DESC);

-- Seed locked Task 1 model pipeline with K=3 multi-vector max aggregation
INSERT INTO model_registry (
    model_version, detector_name, embedder_name, embedding_dim,
    threshold_tau, aggregation_mode, expected_k, is_active
) VALUES (
    'scrfd500m_mbf_w600k_v1', 'scrfd_500m', 'mobilefacenet', 512,
    0.3372, 'max', 3, TRUE
)
ON CONFLICT (model_version) DO NOTHING;
