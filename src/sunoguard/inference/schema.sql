-- SunoGuard AI PostgreSQL Schema (DDL Only)
-- Supports machines, recordings, analyses, model_versions, and maintenance alerts.

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

CREATE TABLE IF NOT EXISTS machines (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name            VARCHAR(128) NOT NULL,
    machine_type    VARCHAR(32)  NOT NULL CHECK (machine_type IN ('valve', 'pump', 'fan', 'slider')),
    machine_model_id VARCHAR(32) NOT NULL DEFAULT 'id_00',
    location        VARCHAR(256),
    facility_name   VARCHAR(256),
    metadata        JSONB        NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_machines_type ON machines (machine_type);

CREATE TABLE IF NOT EXISTS model_versions (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    version_tag         VARCHAR(128) NOT NULL UNIQUE,
    machine_type        VARCHAR(32)  NOT NULL,
    machine_id          VARCHAR(32)  NOT NULL DEFAULT 'all',
    model_type          VARCHAR(64)  NOT NULL,
    artifact_uri        TEXT         NOT NULL,
    model_card          JSONB        NOT NULL,
    warning_threshold   DOUBLE PRECISION NOT NULL,
    critical_threshold  DOUBLE PRECISION NOT NULL,
    roc_auc             DOUBLE PRECISION,
    partial_auc         DOUBLE PRECISION,
    is_active           BOOLEAN      NOT NULL DEFAULT FALSE,
    trained_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_model_versions_active
    ON model_versions (machine_type, machine_id, is_active);

CREATE TABLE IF NOT EXISTS recordings (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    machine_id      UUID         NOT NULL REFERENCES machines (id) ON DELETE CASCADE,
    storage_uri     TEXT         NOT NULL,
    file_sha256     CHAR(64)     NOT NULL,
    original_sr     INTEGER      NOT NULL CHECK (original_sr > 0),
    n_channels      INTEGER      NOT NULL CHECK (n_channels >= 1),
    duration_s      DOUBLE PRECISION NOT NULL CHECK (duration_s > 0),
    device_info     JSONB        NOT NULL DEFAULT '{}'::jsonb,
    recorded_at     TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    uploaded_at     TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_recordings_machine_time
    ON recordings (machine_id, recorded_at DESC);

CREATE TABLE IF NOT EXISTS analyses (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    recording_id        UUID         NOT NULL REFERENCES recordings (id) ON DELETE CASCADE,
    machine_id          UUID         NOT NULL REFERENCES machines (id) ON DELETE CASCADE,
    model_version_id    UUID         NOT NULL REFERENCES model_versions (id),
    anomaly_score       DOUBLE PRECISION NOT NULL,
    health_score        DOUBLE PRECISION NOT NULL CHECK (health_score >= 0 AND health_score <= 100),
    status              VARCHAR(16)  NOT NULL CHECK (status IN ('Healthy', 'Warning', 'Critical')),
    per_frame_errors    JSONB        NOT NULL,
    spectrogram_uri     TEXT,
    heatmap_uri         TEXT,
    waveform_uri        TEXT,
    latency_ms          DOUBLE PRECISION NOT NULL,
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_analyses_machine_created
    ON analyses (machine_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_analyses_status ON analyses (status);

CREATE TABLE IF NOT EXISTS alerts (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    machine_id      UUID         NOT NULL REFERENCES machines (id) ON DELETE CASCADE,
    analysis_id     UUID         NOT NULL REFERENCES analyses (id) ON DELETE CASCADE,
    severity        VARCHAR(16)  NOT NULL CHECK (severity IN ('Warning', 'Critical')),
    message         TEXT         NOT NULL,
    acknowledged    BOOLEAN      NOT NULL DEFAULT FALSE,
    acknowledged_by VARCHAR(128),
    acknowledged_at TIMESTAMPTZ,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_alerts_unacked
    ON alerts (machine_id, acknowledged, created_at DESC);
