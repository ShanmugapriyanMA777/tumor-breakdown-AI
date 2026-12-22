-- HistoVision AI — Supabase PostgreSQL Schema & Row-Level Security (RLS)
-- Apply inside Supabase SQL Editor or via psql against your PostgreSQL database.

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

CREATE TABLE IF NOT EXISTS users (
    id VARCHAR(36) PRIMARY KEY DEFAULT gen_random_uuid()::text,
    name VARCHAR(120) NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    role VARCHAR(40) NOT NULL DEFAULT 'researcher' CHECK (role IN ('researcher', 'pathologist', 'admin')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS tissue_images (
    id VARCHAR(36) PRIMARY KEY DEFAULT gen_random_uuid()::text,
    user_id VARCHAR(36) REFERENCES users(id) ON DELETE SET NULL,
    original_filename VARCHAR(255) NOT NULL,
    image_path VARCHAR(512) NOT NULL,
    image_quality_status VARCHAR(32) NOT NULL DEFAULT 'pass',
    quality_score DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    width INTEGER NOT NULL DEFAULT 96,
    height INTEGER NOT NULL DEFAULT 96,
    quality_details JSONB,
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS predictions (
    id VARCHAR(36) PRIMARY KEY DEFAULT gen_random_uuid()::text,
    image_id VARCHAR(36) NOT NULL REFERENCES tissue_images(id) ON DELETE CASCADE,
    batch_id VARCHAR(36),
    model_version VARCHAR(80) NOT NULL,
    model_name VARCHAR(120) NOT NULL,
    predicted_class VARCHAR(32) NOT NULL CHECK (predicted_class IN ('Tumor', 'Normal')),
    tumour_probability DOUBLE PRECISION NOT NULL CHECK (tumour_probability BETWEEN 0.0 AND 1.0),
    normal_probability DOUBLE PRECISION NOT NULL CHECK (normal_probability BETWEEN 0.0 AND 1.0),
    calibrated_confidence DOUBLE PRECISION NOT NULL,
    uncertainty_score DOUBLE PRECISION NOT NULL,
    experimental_risk_index DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    review_status VARCHAR(64) NOT NULL,
    is_uncertain INTEGER NOT NULL DEFAULT 0,
    inference_time_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    research_summary JSONB,
    metadata_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS explainability_results (
    id VARCHAR(36) PRIMARY KEY DEFAULT gen_random_uuid()::text,
    prediction_id VARCHAR(36) UNIQUE NOT NULL REFERENCES predictions(id) ON DELETE CASCADE,
    gradcam_path VARCHAR(512),
    gradcam_plus_path VARCHAR(512),
    integrated_gradients_path VARCHAR(512),
    occlusion_path VARCHAR(512),
    comparison_path VARCHAR(512),
    metrics_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS model_experiments (
    id VARCHAR(36) PRIMARY KEY DEFAULT gen_random_uuid()::text,
    model_name VARCHAR(120) NOT NULL,
    architecture VARCHAR(80) UNIQUE NOT NULL,
    dataset_version VARCHAR(80) NOT NULL,
    training_configuration JSONB,
    validation_metrics JSONB,
    test_metrics JSONB,
    checkpoint_path VARCHAR(512),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_predictions_image ON predictions(image_id);
CREATE INDEX IF NOT EXISTS idx_predictions_batch ON predictions(batch_id);
CREATE INDEX IF NOT EXISTS idx_predictions_class ON predictions(predicted_class);
CREATE INDEX IF NOT EXISTS idx_predictions_review ON predictions(review_status);
CREATE INDEX IF NOT EXISTS idx_images_user ON tissue_images(user_id);

-- Row-Level Security (RLS) policies for Supabase multi-user privacy isolation
ALTER TABLE tissue_images ENABLE ROW LEVEL SECURITY;
ALTER TABLE predictions ENABLE ROW LEVEL SECURITY;
ALTER TABLE explainability_results ENABLE ROW LEVEL SECURITY;
ALTER TABLE model_experiments ENABLE ROW LEVEL SECURITY;

-- Users can read/insert only their own uploaded images (admins may access all via service role)
CREATE POLICY tissue_images_owner_select ON tissue_images
    FOR SELECT USING (auth.uid()::text = user_id);
CREATE POLICY tissue_images_owner_insert ON tissue_images
    FOR INSERT WITH CHECK (auth.uid()::text = user_id);

-- Users can view predictions linked to their images
CREATE POLICY predictions_owner_select ON predictions
    FOR SELECT USING (
        EXISTS (SELECT 1 FROM tissue_images ti WHERE ti.id = predictions.image_id AND ti.user_id = auth.uid()::text)
    );

-- Users can view explainability outputs for their own predictions
CREATE POLICY xai_owner_select ON explainability_results
    FOR SELECT USING (
        EXISTS (
            SELECT 1 FROM predictions p
            JOIN tissue_images ti ON ti.id = p.image_id
            WHERE p.id = explainability_results.prediction_id AND ti.user_id = auth.uid()::text
        )
    );

-- Benchmark experiments are readable by all authenticated researchers
CREATE POLICY experiments_authenticated_read ON model_experiments
    FOR SELECT USING (auth.role() = 'authenticated');
