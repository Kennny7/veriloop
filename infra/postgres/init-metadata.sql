-- VeriLoop YugabyteDB / PostgreSQL bootstrap schema
-- This script is safe to run repeatedly (CREATE ... IF NOT EXISTS).
-- The FastAPI service also auto-creates tables via SQLAlchemy on startup.

CREATE TABLE IF NOT EXISTS laureates (
    id VARCHAR(64) PRIMARY KEY,
    full_name VARCHAR(255) NOT NULL,
    known_name VARCHAR(255) NOT NULL,
    gender VARCHAR(32),
    birth_year INTEGER,
    birth_country VARCHAR(128),
    birth_city VARCHAR(128),
    is_organization BOOLEAN NOT NULL DEFAULT FALSE,
    wikipedia_url TEXT,
    biography_summary TEXT
);

CREATE TABLE IF NOT EXISTS nobel_prizes (
    prize_id VARCHAR(64) PRIMARY KEY,
    award_year INTEGER NOT NULL,
    category VARCHAR(64) NOT NULL,
    category_fullname VARCHAR(255) NOT NULL,
    date_awarded VARCHAR(32),
    prize_amount_adjusted INTEGER
);

CREATE TABLE IF NOT EXISTS prize_awards (
    id VARCHAR(128) PRIMARY KEY,
    prize_id VARCHAR(64) NOT NULL,
    laureate_id VARCHAR(64) NOT NULL,
    award_year INTEGER NOT NULL,
    category VARCHAR(64) NOT NULL,
    portion VARCHAR(16),
    motivation TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_nobel_prizes_year ON nobel_prizes (award_year);
CREATE INDEX IF NOT EXISTS idx_nobel_prizes_category ON nobel_prizes (category);
CREATE INDEX IF NOT EXISTS idx_prize_awards_year_cat ON prize_awards (award_year, category);

CREATE TABLE IF NOT EXISTS documents (
    chunk_id VARCHAR(128) PRIMARY KEY,
    source_id VARCHAR(128) NOT NULL,
    title VARCHAR(512) NOT NULL,
    content TEXT NOT NULL,
    category VARCHAR(128),
    award_year INTEGER,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS metadata_catalog (
    table_name VARCHAR(128) PRIMARY KEY,
    description TEXT NOT NULL,
    allowed_columns_json TEXT NOT NULL,
    sensitive_columns_json TEXT NOT NULL DEFAULT '[]',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS ontology_rules (
    rule_id VARCHAR(64) PRIMARY KEY,
    pattern VARCHAR(300) NOT NULL,
    rule_type VARCHAR(64) NOT NULL,
    instruction TEXT NOT NULL,
    rewrite_hint TEXT NOT NULL DEFAULT '',
    preferred_route VARCHAR(64) NOT NULL DEFAULT '',
    source VARCHAR(64) NOT NULL DEFAULT 'auto_learned',
    hit_count INTEGER NOT NULL DEFAULT 0,
    active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS users (
    user_id VARCHAR(64) PRIMARY KEY,
    email VARCHAR(255) NOT NULL UNIQUE,
    full_name VARCHAR(160) NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    role VARCHAR(32) NOT NULL DEFAULT 'viewer',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS audit_logs (
    trace_id VARCHAR(64) PRIMARY KEY,
    query TEXT NOT NULL,
    route VARCHAR(64) NOT NULL,
    status VARCHAR(64) NOT NULL,
    grounding_score DOUBLE PRECISION NOT NULL,
    iterations INTEGER NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    rule_ids_json TEXT NOT NULL DEFAULT '[]',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
