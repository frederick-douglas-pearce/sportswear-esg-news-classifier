# Database Reference

This document provides detailed information about the PostgreSQL database schema, queries, and backup procedures.

> **Quick Start:** For a high-level overview, see the [main README](../README.md#database).

## Schema Overview

The database uses PostgreSQL with the pgvector extension for embedding storage.

## Articles Table

Stores article metadata from API + full scraped content + future embeddings:

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `article_id` | String | Unique ID from NewsData.io |
| `title` | Text | Article title |
| `description` | Text | Short description/summary |
| `full_content` | Text | Full scraped article text |
| `url` | String | Article URL |
| `published_at` | DateTime | Publication date |
| `source_name` | String | News source name |
| `brands_mentioned` | Array | Detected brand names |
| `scrape_status` | String | pending/success/failed |
| `labeling_status` | String | pending/labeled/skipped/false_positive/unlabelable |
| `labeled_at` | DateTime | Timestamp when article was labeled |
| `skipped_at` | DateTime | Timestamp when article was skipped (for future relabeling) |
| `embedding` | Vector(1536) | For future semantic search |

## Collection Runs Table

Logs each collection run with statistics for monitoring. A run fetches from one source, and from
migration `010_collection_run_source_metrics.sql` (#391, D075) its row records which and what its
fetches returned. Every column 010 adds is nullable with no default, so NULL means not recorded: a
row written before 010 has NULL in every one, and a run killed before it completed keeps its
`source` and `run_mode` (written when the run is created) with NULL counts. `init_db()` does not add
columns to an existing table, so apply 010 (after the checks in its header) before the code that
writes them reaches the collector. A dry run writes no row.

| Column | Type | Description |
|--------|------|-------------|
| `started_at`, `completed_at` | DateTime (tz) | Time-zone aware from 010; earlier values were UTC and are read as UTC |
| `status` | String | `running`, `success`, `partial` (errors recorded) or `failed` (the run raised) |
| `source` | String | The fetch path: `newsdata` or `gdelt_gkg` (bulk GKG files); `gdelt` on rows from the DOC API, deleted in #393. Not the CLI flag, and not an article's provenance (`raw_response["source"]`, D074) |
| `run_mode` | String | `live`, or `backfill` for a run over past news (rows from the deleted `gdelt_backfill.py`; the GKG backfill, #394), which is not part of a live source's health record. A row that stays `running` was stopped before it completed: by the GDELT cron's wall clock, an out-of-memory kill or a host restart; a `gdelt_gkg` row still `running` after the next scheduled run may also be a run that spanned a host suspend or a manual run, which has no wall clock, and the row does not say which kind of run wrote it (D077) |
| `fetches_attempted` | Integer | Fetches that returned a result: calls for `newsdata` and `gdelt`, files for `gdelt_gkg` (`fetch_failures.SOURCE_UNITS`). A retried fetch counts once; a fetch that raised ends the run `failed` and is not counted |
| `fetches_succeeded` | Integer | Fetches with a usable result; plus the sum of `fetch_failures`, equals `fetches_attempted` |
| `fetch_failures` | JSONB | Failed fetches by class (`rate_limited`, `http_error`, `transport`, `parse`, `checksum`) |
| `fetches_retried`, `retries_recovered` | Integer | Retried fetches (NewsData, once on a transport failure or a 5xx, D072), and those whose retry succeeded |
| `articles_returned` | Integer | Articles successful fetches returned, before the collector's filters |
| `articles_unparseable` | Integer | Items the source returned that could not be parsed |
| `articles_dropped` | JSONB | Items left out by rule, by reason (the GKG parser's `non_web`, `no_title`, `no_brand`); not the collector's no-brand filter |
| `articles_fetched` | Integer | Articles inserted as new rows, counted once their session committed (before #391 a dry run also wrote a row, counting articles it would have saved) |
| `articles_duplicates` | Integer | Articles skipped as duplicates by ID: repeated within the run or already stored |
| `api_calls_made` | Integer | Superseded by `fetches_attempted`: from 010 written when the run completes, the same count for call runs and NULL for file runs; a call run killed before it completed keeps the insert default 0, a file run NULL (written at creation, #392, D076 §10) |
| `articles_scraped`, `articles_scrape_failed` | Integer | The run's scrape phase over the shared pending queue, whatever source inserted the articles, counted once the phase committed; not a measure of the run's source |
| `error_message` | Text | A `partial` run's first five errors; a `failed` run's exception followed by the errors recorded before it (five entries at most, then a count of the rest; D075 §4 as amended by D076) |

## GKG Files Table

`gkg_files` (migration `011_gkg_files.sql`, #392, D076; `init_db()` builds the same table, compared in
`tests/test_gkg_collector_db.py::test_migration_011_builds_what_the_model_builds`) holds
one row per GDELT GKG file the bulk path (`--source gdelt_gkg`) has resolved. A file's articles and
its `processed` row commit in one transaction. Apply 011 before the bulk path runs (010 first).

| Column | Type | Description |
|--------|------|-------------|
| `stamp` | String(14), PK | The file's UTC stamp, `YYYYMMDDHHMMSS`; sorts as time |
| `url`, `size`, `md5` | Text, BigInteger, String | As GDELT listed the file; a `failed` file is retried from them |
| `status` | String | `processed`, `refused` (the parser refused it, or its listed size is over the parser's limit; not retried; deleting the row re-queues it while its stamp is inside the live window) or `failed` (retried by later live runs, at most a quarter of each run's file bound, at least one) |
| `failure` | String | The last failure's class (`rate_limited`, `http_error`, `transport`, `checksum`, `parse`), or `error` for an exception while the file was read or saved; NULL when processed |
| `attempts` | Integer | Times a run read the file |
| `articles_returned` | Integer | Brand-matched articles the parser returned, before the collector's filters; NULL unless processed |
| `rows_unparseable` | Integer | Rows the parser could not read; NULL unless processed |
| `run_id` | UUID, FK | The `collection_runs` row that last resolved the file |
| `run_mode` | String | `live` or `backfill`, from the run that first claimed the file; never changed. A live run's window starts no earlier than the oldest live row, and it retries live rows only |
| `processed_at` | DateTime (tz) | When the row was last resolved |

## Labeling Tables

The labeling pipeline adds several new tables:

### article_chunks

Chunked article text for embeddings and evidence linking:

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `article_id` | UUID | Foreign key to articles |
| `chunk_index` | Integer | Order within article |
| `chunk_text` | Text | Chunk content |
| `char_start`, `char_end` | Integer | Position in full_content |
| `token_count` | Integer | Token count |
| `embedding` | Vector(1536) | OpenAI embedding |

### brand_labels

Per-brand ESG labels with sentiment:

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `article_id` | UUID | Foreign key to articles |
| `brand` | String | Brand name (Nike, Adidas, etc.) |
| `environmental`, `social`, `governance`, `digital_transformation` | Boolean | Category flags |
| `environmental_sentiment`, etc. | SmallInt | Sentiment (-1, 0, 1, or NULL) |
| `confidence_score` | Float | LLM confidence (0-1) |
| `labeled_by` | String | Source (claude-sonnet, human, classifier) |
| `model_version` | String | Model identifier |

### label_evidence

Supporting text excerpts:

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `brand_label_id` | UUID | Foreign key to brand_labels |
| `chunk_id` | UUID | Foreign key to article_chunks (nullable) |
| `category` | String | ESG category |
| `excerpt` | Text | Evidence quote |
| `relevance_score` | Float | Match confidence |

### brand_judgments

What the latest LLM reply judged each sent brand to be (prompt v1.12.0 and later, D037/D038). One
row per sent brand with a content type, on every outcome the LLM decides (labeled or not),
replaced when the article is labeled again. Migration `009_brand_judgments.sql`; the labeling
pipeline's `init_db()` also creates it.

| Column | Type | Description |
|--------|------|-------------|
| `id` | UUID | Primary key |
| `article_id` | UUID | Foreign key to articles (cascade delete) |
| `labeling_run_id` | UUID | Foreign key to labeling_runs: the run that made the call |
| `brand` | String | Brand as sent (`articles.brands_mentioned`), unique per article |
| `content_type` | String | `other_entity`, `mention_only`, `retail_only`, `product`, `financial`, `business`; the last three are sportswear |
| `reasoning` | Text | The reply's reasoning for the type |
| `confidence` | Float | LLM confidence (0-1) |
| `gated_categories` | String[] | ESG categories the reply gave that the type dropped (D037) |
| `prompt_version`, `model` | String | The call's prompt version and model |

### labeling_runs

Tracks labeling batches with statistics and cost estimates.

## Querying the Database

Use these commands to check collection progress and database statistics.

### Quick Stats

```bash
# Total articles collected
docker exec esg_news_db psql -U postgres -d esg_news -c "SELECT COUNT(*) as total_articles FROM articles;"

# Articles by scrape status
docker exec esg_news_db psql -U postgres -d esg_news -c "SELECT scrape_status, COUNT(*) FROM articles GROUP BY scrape_status;"

# Articles pending scrape
docker exec esg_news_db psql -U postgres -d esg_news -c "SELECT COUNT(*) as pending FROM articles WHERE scrape_status = 'pending';"

# Successfully scraped articles (have full text)
docker exec esg_news_db psql -U postgres -d esg_news -c "SELECT COUNT(*) as scraped FROM articles WHERE scrape_status = 'success';"
```

### Detailed Queries

```bash
# Recent collection runs with statistics
docker exec esg_news_db psql -U postgres -d esg_news -c "
SELECT
    (started_at AT TIME ZONE 'UTC')::date as date,
    source,
    run_mode,
    status,
    fetches_attempted,
    fetches_succeeded,
    fetch_failures,
    articles_fetched,
    articles_duplicates,
    articles_scraped,
    articles_scrape_failed
FROM collection_runs
ORDER BY started_at DESC
LIMIT 10;"

# Articles per brand (approximate - checks brands_mentioned array)
docker exec esg_news_db psql -U postgres -d esg_news -c "
SELECT unnest(brands_mentioned) as brand, COUNT(*)
FROM articles
WHERE brands_mentioned IS NOT NULL
GROUP BY brand
ORDER BY count DESC;"

# Articles collected per day
docker exec esg_news_db psql -U postgres -d esg_news -c "
SELECT created_at::date as date, COUNT(*) as articles
FROM articles
GROUP BY created_at::date
ORDER BY date DESC;"

# Sample of recent articles
docker exec esg_news_db psql -U postgres -d esg_news -c "
SELECT LEFT(title, 60) as title, source_name, scrape_status, created_at::date
FROM articles
ORDER BY created_at DESC
LIMIT 10;"
```

### Labeling Queries

```bash
# Labeling statistics
docker exec esg_news_db psql -U postgres -d esg_news -c "
SELECT labeling_status, COUNT(*)
FROM articles
GROUP BY labeling_status;"

# Brand labels by category
docker exec esg_news_db psql -U postgres -d esg_news -c "
SELECT brand,
       COUNT(*) as total_labels,
       SUM(CASE WHEN environmental THEN 1 ELSE 0 END) as environmental,
       SUM(CASE WHEN social THEN 1 ELSE 0 END) as social,
       SUM(CASE WHEN governance THEN 1 ELSE 0 END) as governance,
       SUM(CASE WHEN digital_transformation THEN 1 ELSE 0 END) as digital
FROM brand_labels
GROUP BY brand
ORDER BY total_labels DESC;"

# A brand's product articles (brand_judgments, D038)
docker exec esg_news_db psql -U postgres -d esg_news -c "
SELECT a.published_at::date, LEFT(a.title, 60) as title, LEFT(bj.reasoning, 80) as reasoning
FROM brand_judgments bj
JOIN articles a ON a.id = bj.article_id
WHERE bj.brand = 'Nike' AND bj.content_type = 'product'
ORDER BY a.published_at DESC
LIMIT 10;"

# Recent labeling runs
docker exec esg_news_db psql -U postgres -d esg_news -c "
SELECT started_at::date, status, articles_processed, brands_labeled,
       ROUND(estimated_cost_usd::numeric, 4) as cost
FROM labeling_runs
ORDER BY started_at DESC
LIMIT 5;"

# Evidence excerpts for a brand
docker exec esg_news_db psql -U postgres -d esg_news -c "
SELECT le.category, LEFT(le.excerpt, 80) as evidence, le.relevance_score
FROM label_evidence le
JOIN brand_labels bl ON le.brand_label_id = bl.id
WHERE bl.brand = 'Nike'
LIMIT 10;"
```

### Interactive Database Access

```bash
# Open psql shell for interactive queries
docker exec -it esg_news_db psql -U postgres -d esg_news
```

## Database Backup

The project includes automated backup infrastructure to protect collected and labeled data.

### Backup Commands

```bash
# Create a new backup (compressed, ~25MB)
./scripts/backup_db.sh backup

# List all available backups
./scripts/backup_db.sh list

# Show backup status and disk usage
./scripts/backup_db.sh status

# Restore from a backup file
./scripts/backup_db.sh restore --file backups/daily/esg_news_YYYYMMDD_HHMMSS.sql.gz

# Manually rotate old backups
./scripts/backup_db.sh rotate
```

### Exit Codes

`backup_db.sh` distinguishes *could not check* from *checked, and it is down*.
Intended as the contract for cron and for `src/agent/runner.py`; nothing consumes it
yet, so read it as the definition a future consumer binds to. See
`.claude/specs/decisions.md` (D011) for why the numbers are what they are.

| Code | Meaning | Retry? |
|------|---------|--------|
| `0` | The command did what it says | — |
| `1` | The command failed. Generic: bad arguments, missing archive, `pg_dump`/`gunzip` failure. Where an external command failed, its own reason is on **stderr** | depends on the reason |
| `2` | A query the command needed failed, so a fact it depends on was **never established**. Two paths reach it: the `docker ps` check, and `status`'s database-size query. `unknown` in the [Health Verdict Contract](AGENT.md#health-verdict-contract) — never `healthy` | yes, may heal |
| `3` | Docker answered, and the container is not in its running list. `degraded` in that contract — a check that ran and found a real problem | no — the container must be started |

Two caveats on that table, both load-bearing:

- **The "Retry?" column is guidance, not implemented behaviour.** `run_backup_status()`
  passes `retries=0` and no non-retryable set, and cron does not retry, so nothing acts
  on it today.
- **`src/agent/runner.py` synthesizes `-1`** for a timeout or an exception, so a consumer
  needs a default branch as well as these four.

Why `2` and `3` are separate: the same message (*"Container is not running"*, plus
`docker compose up -d postgres`) used to be printed whether the daemon was down, the
caller was outside the `docker` group, `docker` was missing from `PATH`, or the container
was genuinely stopped — and the remediation is correct only in the last case.

On code `2` the script prints **the failing command's own output** rather than guessing a
cause. `docker` exits `1` for both a stopped daemon and a permissions problem, so those
two are not separable by status at all; a missing binary is the shell's `127`. The
operator diagnoses from the text.

On code `3` the script prints the **running-container listing** and hedges the hint
("if it is stopped"), because "not in the running list" is also what a misconfigured
`CONTAINER_NAME` or a different compose prefix looks like — states where starting the
container changes nothing.

`status` is read-only, so it differs from `backup` and `restore`: it still reports the
backup counts, disk usage and most recent archive it established, prints
`Current database size: could not be determined`, and then exits with the **specific**
code — `2` if a query failed, `3` if Docker confirmed the container absent. It does not
collapse those to one code, and it does not exit `0`, since `ScriptResult.success` is
`exit_code == 0`. `backup` and `restore` exit at the check, because both mutate.

One gap worth knowing, pre-existing and deferred (D011): `status` returns early and exits
`0` when the backup directory does not exist, before either Docker call. So exit `0` from
`status` does not on its own mean Docker was reachable.

### Retention Policy

| Type | Retention | Created |
|------|-----------|---------|
| Daily | 7 days | Every backup |
| Weekly | 4 weeks | Sundays |
| Monthly | 3 months | 1st of month |

After 3 months: ~14 backups, ~350MB disk space.

### Automated Backups

```bash
# Enable daily backups at 2am
./scripts/setup_cron.sh install-backup

# Check backup cron status
./scripts/setup_cron.sh status

# Remove backup cron job
./scripts/setup_cron.sh remove-backup
```

### Restore Process

The restore command includes safety features:
1. Creates a pre-restore backup automatically
2. Requires explicit "yes" confirmation
3. Recreates the database with pgvector extension
4. Verifies record counts after restore

## Environment Variables

### Database Configuration

| Variable | Description | Default |
|----------|-------------|---------|
| `DATABASE_URL` | PostgreSQL connection string | - |
| `POSTGRES_USER` | Database user | `postgres` |
| `POSTGRES_PASSWORD` | Database password | `postgres` |
| `POSTGRES_DB` | Database name | `esg_news` |

### Data Collection

| Variable | Description | Default |
|----------|-------------|---------|
| `NEWSDATA_API_KEY` | NewsData.io API key | Required (for NewsData) |
| `MAX_API_CALLS_PER_DAY` | API rate limit | `200` |
| `SCRAPE_DELAY_SECONDS` | Delay between scrape requests | `2` |
| `GKG_MAX_UNCOMPRESSED_BYTES` | Largest unzipped GKG file the bulk parser reads (#390) | `67108864` |

### LLM Labeling

| Variable | Description | Default |
|----------|-------------|---------|
| `ANTHROPIC_API_KEY` | Anthropic API key for Claude labeling | Required |
| `OPENAI_API_KEY` | OpenAI API key for embeddings | Required |
| `LABELING_MODEL` | Claude model for labeling | `claude-haiku-5-5` (production prompt v1.14.0 was evaluated on it at `LABELING_EFFORT=medium`) |
| `EMBEDDING_MODEL` | OpenAI model for embeddings | `text-embedding-3-small` |
| `LABELING_BATCH_SIZE` | Default articles per labeling batch | `10` |
| `TARGET_CHUNK_TOKENS` | Target tokens per chunk | `500` |
| `MAX_CHUNK_TOKENS` | Maximum tokens per chunk | `800` |
| `MIN_CHUNK_TOKENS` | Minimum tokens per chunk | `100` |

### FP Classifier Pre-filter

| Variable | Description | Default |
|----------|-------------|---------|
| `FP_CLASSIFIER_ENABLED` | Enable FP classifier pre-filter | `false` |
| `FP_CLASSIFIER_URL` | FP classifier API URL | `http://localhost:8000` |
| `FP_SKIP_LLM_THRESHOLD` | Optional override: skip LLM for articles below this probability (0 to 1). Unset, an article is skipped below the threshold the FP API served with its prediction (D035) | unset |
| `FP_CLASSIFIER_TIMEOUT` | FP classifier API timeout (seconds) | `30.0` |

A skipped article's `classifier_predictions.skip_reason` (for an article that reached the per-article
FP check, also written to `articles.labeling_error`; neither is written in a dry run) states the
prediction's stored risk band and its numbers, e.g.
`Uncertain skip (medium risk): probability 0.467 < threshold 0.53`. The band is the FP API's
`confidence_level`, stored as `risk_level`; it is independent of `FP_SKIP_LLM_THRESHOLD`, and the
distance to the threshold is carried by the printed numbers. The probability is printed to 3
decimals unless that would round it to or past the threshold; then it is printed unrounded, so the
`<` is always true (#210). A non-finite probability or threshold is printed with no comparison
(`probability nan, threshold 0.49`). **`skip_reason` is human-readable text, not a filter key** —
query on `action_taken`, `risk_level`, `probability` and `threshold_used`. Rows written before
#116 carry the older "High-confidence false positive" wording whatever their band.

The labeling run summary's `of which not low risk` line counts skips outside the `low` band
(medium, high, or no recognised band), as a subset of `Skipped LLM`. Like the other FP lines it counts
only articles that reached the per-article FP check: an article set aside for too little content or
no brands is not counted there, although, outside a dry run, the batch classifier still recorded a
prediction row for it.
