-- Migration: Record each collection run's source and its fetch metrics
-- Description: collection_runs had no source column and no failure counts, so a source failing
--              across runs could not be seen (#387, #391, D075). One run fetches from one
--              source; these columns record which, whether it was a live or a backfill run, and
--              what its fetches returned. Also makes started_at and completed_at time-zone aware:
--              both were written from UTC clocks under a UTC session, so stored values are read
--              as UTC. The collector's init_db() does not add columns to an existing table;
--              apply this before the first run of the new code.
-- Run: psql $DATABASE_URL -f migrations/010_collection_run_source_metrics.sql

-- Nullable with no default: NULL means not recorded (a row written before this migration, or a
-- run killed before it completed), which a default of 0 or '{}' would hide.
ALTER TABLE collection_runs
    ADD COLUMN IF NOT EXISTS source VARCHAR(20),
    ADD COLUMN IF NOT EXISTS run_mode VARCHAR(10),
    ADD COLUMN IF NOT EXISTS fetches_attempted INTEGER,
    ADD COLUMN IF NOT EXISTS fetches_succeeded INTEGER,
    ADD COLUMN IF NOT EXISTS fetch_failures JSONB,
    ADD COLUMN IF NOT EXISTS fetches_retried INTEGER,
    ADD COLUMN IF NOT EXISTS retries_recovered INTEGER,
    ADD COLUMN IF NOT EXISTS articles_returned INTEGER,
    ADD COLUMN IF NOT EXISTS articles_unparseable INTEGER,
    ADD COLUMN IF NOT EXISTS articles_dropped JSONB;

-- Only a column still without a time zone is converted: on one already aware (a table create_all
-- built from the model, which declared started_at aware), AT TIME ZONE would shift its values
-- under a session that is not UTC
DO $$
DECLARE
    col TEXT;
BEGIN
    FOREACH col IN ARRAY ARRAY['started_at', 'completed_at'] LOOP
        IF EXISTS (
            SELECT 1 FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = 'collection_runs'
              AND column_name = col
              AND data_type = 'timestamp without time zone'
        ) THEN
            EXECUTE format(
                'ALTER TABLE collection_runs ALTER COLUMN %I TYPE TIMESTAMP WITH TIME ZONE USING %I AT TIME ZONE ''UTC''',
                col, col
            );
        END IF;
    END LOOP;
END $$;

-- Per-source reads over a span of runs (#396)
CREATE INDEX IF NOT EXISTS ix_collection_runs_source_started_at
ON collection_runs(source, started_at);

COMMENT ON COLUMN collection_runs.source IS
    'The fetch path the run used: newsdata, gdelt (the DOC API) or gdelt_gkg (bulk GKG files). '
    'Not the CLI flag, and not an article''s provenance (raw_response source, D074). NULL: not recorded.';
COMMENT ON COLUMN collection_runs.run_mode IS
    'live, or backfill for a run over past news (gdelt_backfill.py, --start-date), which is not '
    'part of a live source''s health record. NULL: not recorded.';
COMMENT ON COLUMN collection_runs.fetches_attempted IS
    'Fetches made: calls for newsdata and gdelt, files for gdelt_gkg. A retried fetch counts once. '
    'Supersedes api_calls_made.';
COMMENT ON COLUMN collection_runs.fetches_succeeded IS
    'Fetches that returned a usable result. fetches_succeeded plus the sum of fetch_failures is fetches_attempted.';
COMMENT ON COLUMN collection_runs.fetch_failures IS
    'Failed fetches by class (FetchFailure value -> count): rate_limited, http_error, transport, parse, checksum.';
COMMENT ON COLUMN collection_runs.fetches_retried IS
    'Fetches that were retried (NewsData retries once on a transport failure or a 5xx, D072).';
COMMENT ON COLUMN collection_runs.retries_recovered IS
    'Retried fetches whose retry succeeded.';
COMMENT ON COLUMN collection_runs.articles_returned IS
    'Articles successful fetches returned, before the collector''s filters (duplicates, no brand, blocked domains).';
COMMENT ON COLUMN collection_runs.articles_unparseable IS
    'Items the source returned that could not be parsed.';
COMMENT ON COLUMN collection_runs.articles_dropped IS
    'Items the source returned that were left out by rule, by reason (the GKG parser''s non_web, '
    'no_title, no_brand); not the collector''s no-brand filter.';
COMMENT ON COLUMN collection_runs.api_calls_made IS
    'Superseded by fetches_attempted. From migration 010 written from the same count for call runs, NULL for file runs.';
COMMENT ON COLUMN collection_runs.articles_fetched IS
    'Articles inserted as new rows.';
COMMENT ON COLUMN collection_runs.articles_scraped IS
    'Articles the run''s scrape phase scraped from the shared pending queue, whatever source inserted them. Not a measure of the run''s source.';
COMMENT ON COLUMN collection_runs.articles_scrape_failed IS
    'Scrapes that failed or were skipped in the run''s scrape phase (shared pending queue, not per source).';
