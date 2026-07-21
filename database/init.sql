BEGIN;

CREATE TABLE IF NOT EXISTS schema_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

INSERT INTO schema_metadata (key, value)
VALUES ('schema_version', '1.0.0')
ON CONFLICT (key) DO UPDATE
SET value = EXCLUDED.value, updated_at = CURRENT_TIMESTAMP;

CREATE TABLE IF NOT EXISTS triage_audits (
    id BIGSERIAL PRIMARY KEY,
    case_id VARCHAR(64) NOT NULL UNIQUE,

    age NUMERIC(5,1) NOT NULL CHECK (age BETWEEN 0 AND 120),
    heart_rate NUMERIC(5,1) NOT NULL CHECK (heart_rate > 0 AND heart_rate <= 300),
    systolic_blood_pressure NUMERIC(5,1) NOT NULL CHECK (systolic_blood_pressure > 0 AND systolic_blood_pressure <= 350),
    oxygen_saturation NUMERIC(5,1) NOT NULL CHECK (oxygen_saturation BETWEEN 0 AND 100),
    body_temperature NUMERIC(4,2) NOT NULL CHECK (body_temperature BETWEEN 25 AND 45),
    pain_level SMALLINT NOT NULL CHECK (pain_level BETWEEN 0 AND 10),
    chronic_disease_count SMALLINT NOT NULL CHECK (chronic_disease_count >= 0),
    previous_er_visits SMALLINT NOT NULL CHECK (previous_er_visits >= 0),
    arrival_mode VARCHAR(20) NOT NULL CHECK (arrival_mode IN ('walk_in', 'wheelchair', 'ambulance')),

    human_triage_level SMALLINT CHECK (human_triage_level BETWEEN 0 AND 3),
    ai_triage_level SMALLINT CHECK (ai_triage_level BETWEEN 0 AND 3),
    ai_confidence NUMERIC(7,6) CHECK (ai_confidence BETWEEN 0 AND 1),
    comparison_result VARCHAR(20) CHECK (comparison_result IN ('pending', 'agreement', 'undertriage', 'overtriage')),
    undertriage BOOLEAN NOT NULL DEFAULT FALSE,
    requires_review BOOLEAN NOT NULL DEFAULT FALSE,

    model_version VARCHAR(80),
    inference_time_ms NUMERIC(12,3) CHECK (inference_time_ms >= 0),
    total_processing_time_ms NUMERIC(12,3) CHECK (total_processing_time_ms >= 0),
    processing_status VARCHAR(20) NOT NULL DEFAULT 'received'
        CHECK (processing_status IN ('received', 'predicted', 'review', 'rejected', 'failed')),
    error_message TEXT,
    request_payload JSONB NOT NULL DEFAULT '{}'::JSONB,
    response_payload JSONB,

    received_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (completed_at IS NULL OR completed_at >= received_at)
);

COMMENT ON TABLE triage_audits IS
'Auditoría académica de priorización. No representa una decisión clínica definitiva.';
COMMENT ON COLUMN triage_audits.case_id IS
'Identificador idempotente del caso; no debe contener datos personales.';
COMMENT ON COLUMN triage_audits.undertriage IS
'Verdadero cuando la prioridad de IA es mayor que la prioridad humana registrada.';

CREATE TABLE IF NOT EXISTS system_errors (
    id BIGSERIAL PRIMARY KEY,
    case_id VARCHAR(64),
    component VARCHAR(30) NOT NULL CHECK (component IN ('form', 'n8n', 'api', 'model', 'database', 'test_runner')),
    error_type VARCHAR(80) NOT NULL,
    error_message TEXT NOT NULL,
    payload JSONB,
    recoverable BOOLEAN NOT NULL DEFAULT TRUE,
    occurred_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_triage_audits_received_at
    ON triage_audits (received_at DESC);
CREATE INDEX IF NOT EXISTS idx_triage_audits_status
    ON triage_audits (processing_status);
CREATE INDEX IF NOT EXISTS idx_triage_audits_undertriage
    ON triage_audits (undertriage) WHERE undertriage = TRUE;
CREATE INDEX IF NOT EXISTS idx_system_errors_occurred_at
    ON system_errors (occurred_at DESC);

CREATE OR REPLACE FUNCTION set_triage_audit_derived_fields()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at := CURRENT_TIMESTAMP;

    IF NEW.human_triage_level IS NULL OR NEW.ai_triage_level IS NULL THEN
        NEW.comparison_result := 'pending';
        NEW.undertriage := FALSE;
    ELSIF NEW.ai_triage_level > NEW.human_triage_level THEN
        NEW.comparison_result := 'undertriage';
        NEW.undertriage := TRUE;
        NEW.requires_review := TRUE;
    ELSIF NEW.ai_triage_level < NEW.human_triage_level THEN
        NEW.comparison_result := 'overtriage';
        NEW.undertriage := FALSE;
    ELSE
        NEW.comparison_result := 'agreement';
        NEW.undertriage := FALSE;
    END IF;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_triage_audit_derived_fields ON triage_audits;
CREATE TRIGGER trg_triage_audit_derived_fields
BEFORE INSERT OR UPDATE ON triage_audits
FOR EACH ROW EXECUTE FUNCTION set_triage_audit_derived_fields();

CREATE OR REPLACE VIEW operational_summary AS
SELECT
    COUNT(*) AS total_cases,
    COUNT(*) FILTER (WHERE processing_status IN ('predicted', 'review')) AS successful_cases,
    COUNT(*) FILTER (WHERE processing_status IN ('rejected', 'failed')) AS unsuccessful_cases,
    COUNT(*) FILTER (WHERE undertriage) AS undertriage_alerts,
    COUNT(*) FILTER (WHERE requires_review) AS review_cases,
    ROUND(AVG(inference_time_ms), 3) AS avg_inference_time_ms,
    ROUND(AVG(total_processing_time_ms), 3) AS avg_total_processing_time_ms,
    ROUND(PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY total_processing_time_ms)::NUMERIC, 3)
        AS p95_total_processing_time_ms
FROM triage_audits;

COMMIT;

