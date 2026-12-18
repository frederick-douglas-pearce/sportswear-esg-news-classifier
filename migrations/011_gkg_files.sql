-- Migration: Track each GDELT GKG file the bulk collection path has resolved
-- Description: The bulk GDELT path (#392, D076) reads GKG files every 15 minutes' worth at a
--              time and must not skip or repeat one. Each listed file it resolves gets one row:
--              processed (its articles were saved in the same transaction), refused (the parser
--              refused it, or its listed size is over the parser's limit; not retried, deleting
--              the row re-queues it while its stamp is inside the live window) or failed
--              (download, md5, or an exception while the file was read or saved; retried by
--              later live runs, at most a quarter of each run's file bound, at least one).
--
-- init_db() (create_all) builds the same table from the model, so the bulk path creates it if
-- this migration was not applied; tests/test_gkg_collector_db.py::test_migration_011_builds_what_the_model_builds
-- checks that both build the same table. Migration 010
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
    'processed, refused (not retried; deleting the row re-queues it inside the live window) or failed (retried by later live runs, at most a quarter of each run''s file bound, at least one)';
COMMENT ON COLUMN gkg_files.failure IS
    'The FetchFailure class of the last failure, or error for an exception while the file was read or saved; NULL when processed';
COMMENT ON COLUMN gkg_files.articles_returned IS
    'Brand-matched articles the parser returned, before the collector''s filters; NULL unless processed';
COMMENT ON COLUMN gkg_files.run_mode IS
    'live or backfill, from the run that first claimed the file; never changed (D076 amendment)';

-- Migration 010's comment said a run killed before it completed keeps the insert default 0; a
-- file run now writes NULL from creation (D076 §10, amending D075 §5)
COMMENT ON COLUMN collection_runs.api_calls_made IS
    'Superseded by fetches_attempted: written at completion, the same count for call runs and NULL for file runs; a call run killed before it completed keeps the insert default 0, a file run is NULL from creation (D076 §10)';
