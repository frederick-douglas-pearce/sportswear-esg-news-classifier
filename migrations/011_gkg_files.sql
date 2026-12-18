-- Migration: Track each GDELT GKG file the bulk collection path has resolved
-- Description: The bulk GDELT path (#392, D076) reads GKG files every 15 minutes' worth at a
--              time and must not skip or repeat one. Each listed file it resolves gets one row:
--              processed (its articles were saved in the same transaction), refused (the parser
--              refused it; not retried, deleting the row re-queues it) or failed (download, md5
--              or an error while saving; retried every run).
--
-- init_db() (create_all) builds the same table from the model, so the bulk path creates it if
-- this migration was not applied; the DB tier tests that both build the same table. Migration 010
-- must already be applied (the bulk path writes collection_runs.source and run_mode).
--
-- Run (stops at the first error, all or nothing):
--   psql -v ON_ERROR_STOP=1 --single-transaction "$DATABASE_URL" -f migrations/011_gkg_files.sql

CREATE TABLE IF NOT EXISTS gkg_files (
    stamp VARCHAR(14) NOT NULL,
    url TEXT NOT NULL,
    size BIGINT NOT NULL,
    md5 VARCHAR(32) NOT NULL,
    status VARCHAR(10) NOT NULL,
    failure VARCHAR(20),
    attempts INTEGER NOT NULL,
    articles_returned INTEGER,
    rows_unparseable INTEGER,
    run_id UUID,
    run_mode VARCHAR(10) NOT NULL,
    processed_at TIMESTAMP WITH TIME ZONE,
    CONSTRAINT gkg_files_pkey PRIMARY KEY (stamp),
    CONSTRAINT ck_gkg_files_status CHECK (status IN ('processed', 'refused', 'failed')),
    CONSTRAINT ck_gkg_files_run_mode CHECK (run_mode IN ('live', 'backfill')),
    CONSTRAINT gkg_files_run_id_fkey FOREIGN KEY (run_id) REFERENCES collection_runs (id)
);

CREATE INDEX IF NOT EXISTS ix_gkg_files_processed_at ON gkg_files (processed_at);

COMMENT ON TABLE gkg_files IS
    'One row per GDELT GKG file the bulk path has resolved (#392, D076); a file''s articles and its processed row commit together';
COMMENT ON COLUMN gkg_files.stamp IS
    'The file''s 14-digit UTC stamp (YYYYMMDDHHMMSS), as GDELT names it; sorts as time';
COMMENT ON COLUMN gkg_files.status IS
    'processed, refused (the parser refused it; never retried) or failed (retried every run)';
COMMENT ON COLUMN gkg_files.failure IS
    'The FetchFailure class of the last failure, or error for an exception while saving; NULL when processed';
COMMENT ON COLUMN gkg_files.articles_returned IS
    'Brand-matched articles the parser returned, before the collector''s filters; NULL unless processed';
COMMENT ON COLUMN gkg_files.run_mode IS
    'live or backfill: a live run''s catch-up starts after the newest live row (D076 §2)';
