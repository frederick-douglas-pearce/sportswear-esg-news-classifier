-- Migration: Record each collection run's source and its fetch metrics
-- Description: collection_runs had no source column and no failure counts, so a source failing
--              across runs could not be seen (#387, #391, D075). One run fetches from one
--              source; these columns record which, whether it was a live or a backfill run, and
--              what its fetches returned. Also makes started_at and completed_at time-zone aware,
--              reading the values already stored as UTC (D075 §12).
--
-- Apply this BEFORE the code that writes these columns reaches the collector: init_db() does not
-- add columns to an existing table, and the new code's first INSERT names source and run_mode.
-- The code before it runs unchanged against a migrated table.
--
-- Before applying, back up (./scripts/backup_db.sh backup) and check that stored timestamps are
-- UTC, since the conversion reads them as UTC and cannot be undone by another migration:
--   SHOW TimeZone;                                   -- expect UTC / Etc/UTC
--   SELECT * FROM pg_db_role_setting;                -- expect no TimeZone override
--   and that the collector's environment sets no PGTZ and no "options=-c timezone" in DATABASE_URL.
--   Right after a cron run, its row's started_at and completed_at should be minutes from
--   now() AT TIME ZONE 'UTC':
--   SELECT max(started_at), max(completed_at), now() AT TIME ZONE 'UTC' FROM collection_runs;
--   Every completed run's duration should be seconds to a few hours, never negative:
--   SELECT min(completed_at - started_at), max(completed_at - started_at)
--   FROM collection_runs WHERE completed_at IS NOT NULL;
--
-- Run (stops at the first error, all or nothing; away from a cron minute):
--   psql -v ON_ERROR_STOP=1 --single-transaction "$DATABASE_URL" -f migrations/010_collection_run_source_metrics.sql

-- Nullable with no default: NULL means not recorded, which a default of 0 or '{}' would hide. A row
-- written before this migration has NULL in every one; a run killed before it completed keeps its
-- source and run_mode (written when the run is created) and has NULL counts.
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
-- under a session that is not UTC. The columns are looked up on the table the unqualified ALTER
-- TABLE resolves to, and the block fails unless both end up aware.
DO $$
DECLARE
    col TEXT;
BEGIN
    FOREACH col IN ARRAY ARRAY['started_at', 'completed_at'] LOOP
        IF (
            SELECT format_type(atttypid, atttypmod) FROM pg_attribute
            WHERE attrelid = 'collection_runs'::regclass AND attname = col AND NOT attisdropped
        ) = 'timestamp without time zone' THEN
            EXECUTE format(
                'ALTER TABLE collection_runs ALTER COLUMN %I TYPE TIMESTAMP WITH TIME ZONE USING %I AT TIME ZONE ''UTC''',
                col, col
            );
        END IF;
    END LOOP;
    -- Both columns present and aware: a column missing, or one of another type the conversion
    -- above skipped (e.g. timestamp(3) without time zone), fails the migration
    IF (
        SELECT count(*) FROM pg_attribute
        WHERE attrelid = 'collection_runs'::regclass
          AND attname IN ('started_at', 'completed_at')
          AND NOT attisdropped
          AND format_type(atttypid, atttypmod) = 'timestamp with time zone'
    ) <> 2 THEN
        RAISE EXCEPTION 'collection_runs.started_at and completed_at must be timestamp with time zone after migration 010';
    END IF;
END $$;

-- Per-source reads over a span of runs (#396)
CREATE INDEX IF NOT EXISTS ix_collection_runs_source_started_at
ON collection_runs(source, started_at);

COMMENT ON COLUMN collection_runs.source IS
    'The fetch path the run used: newsdata, gdelt (the DOC API) or gdelt_gkg (bulk GKG files), '
    'written when the run is created. Not the CLI flag, and not an article''s provenance '
    '(raw_response source, D074). NULL: a row written before migration 010.';
COMMENT ON COLUMN collection_runs.run_mode IS
    'live, or backfill for a run over past news (a run given a start date, e.g. gdelt_backfill.py), '
    'which is not part of a live source''s health record. NULL: a row written before migration 010.';
COMMENT ON COLUMN collection_runs.fetches_attempted IS
    'Fetches that returned a result: calls for newsdata and gdelt, files for gdelt_gkg. A retried '
    'fetch counts once. A fetch that raised ends the run with status failed and is not counted. '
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
    'Superseded by fetches_attempted. From migration 010 written when the run completes: the same '
    'count as fetches_attempted for call runs, NULL for file runs; a run killed before it completed '
    'keeps the insert default 0.';
COMMENT ON COLUMN collection_runs.articles_fetched IS
    'Articles inserted as new rows, counted once their session committed. Before #391 a dry run '
    'also wrote a row, counting the articles it would have saved; from #391 a dry run writes no row.';
COMMENT ON COLUMN collection_runs.articles_scraped IS
    'Articles the run''s scrape phase scraped from the shared pending queue, whatever source '
    'inserted them, counted once the phase committed. Not a measure of the run''s source.';
COMMENT ON COLUMN collection_runs.articles_scrape_failed IS
    'Scrapes that failed or were skipped in the run''s scrape phase (shared pending queue, not per source).';
