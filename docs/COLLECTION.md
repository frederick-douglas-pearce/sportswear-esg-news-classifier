# News Collection

This document provides detailed instructions for running the news collection pipeline.

> **Quick Start:** For a quick overview, see the [main README](../README.md#news-collection).

## Overview

The collection pipeline gathers ESG-related news articles from two sources:
- **NewsData.io** - Paid API with real-time news (requires API key)
- **GDELT DOC 2.0** - Free API with 3 months of historical data

All commands use `uv run` to execute within the project's virtual environment. Alternatively, you can activate the venv first with `source .venv/bin/activate` and omit `uv run`.

## Testing (Dry Run Mode)

Before running a full collection, test with a dry run to verify your setup:

```bash
# Basic dry run - shows what would be done without saving
uv run python scripts/collect_news.py --dry-run --max-calls 5

# Dry run with verbose output for debugging
uv run python scripts/collect_news.py --dry-run --max-calls 5 -v
```

**What dry run does:**
- Connects to the NewsData.io API and fetches articles
- Displays statistics about what would be saved
- Does NOT write anything to the database
- Useful for testing API key and connectivity

**Expected output:**
```
2024-12-14 10:00:00 - __main__ - INFO - Starting ESG News Collection
2024-12-14 10:00:01 - src.data_collection.collector - INFO - Starting API collection with 120 queries, max 5 calls
2024-12-14 10:00:05 - src.data_collection.collector - INFO - [DRY RUN] Would save 10 articles
2024-12-14 10:00:05 - __main__ - INFO - Collection complete:
2024-12-14 10:00:05 - __main__ - INFO -   API calls made: 5
2024-12-14 10:00:05 - __main__ - INFO -   New articles: 50
2024-12-14 10:00:05 - __main__ - INFO -   Duplicates skipped: 0
2024-12-14 10:00:05 - __main__ - INFO -   Articles scraped: 0
2024-12-14 10:00:05 - __main__ - INFO -   Scrape failures: 0
```

## Production Collection

```bash
# Run full daily collection using NewsData.io (requires API key)
uv run python scripts/collect_news.py

# Run collection using GDELT (free, no API key needed, 3 months history)
uv run python scripts/collect_news.py --source gdelt

# GDELT with shorter time window (for frequent collection)
uv run python scripts/collect_news.py --source gdelt --timespan 6h

# GDELT historical backfill for specific date range
uv run python scripts/collect_news.py --source gdelt --start-date 2025-10-01 --end-date 2025-10-07

# With custom limits
uv run python scripts/collect_news.py --max-calls 100 --scrape-limit 50

# Verbose mode for monitoring
uv run python scripts/collect_news.py -v
```

## GDELT Historical Backfill

To collect 3 months of historical data from GDELT in weekly batches:

```bash
# Run full 3-month backfill
uv run python scripts/gdelt_backfill.py

# Test first batch only (dry run)
uv run python scripts/gdelt_backfill.py --dry-run --max-calls 5

# Resume from a specific date
uv run python scripts/gdelt_backfill.py --start-from 2025-11-01

# Backfill only 1 month
uv run python scripts/gdelt_backfill.py --months 1
```

## Scheduled Collection (Cron)

Set up automatic collection with two cron jobs:
- **NewsData job**: Fetches from NewsData.io API + scrapes (4x daily, requires API key)
- **GDELT job**: Fetches from GDELT API + scrapes (4x daily, free, no key needed)

```bash
# Install both cron jobs
./scripts/setup_cron.sh install

# Check status
./scripts/setup_cron.sh status

# Remove both cron jobs
./scripts/setup_cron.sh remove

# Install/remove individual jobs
./scripts/setup_cron.sh install-collect   # NewsData only
./scripts/setup_cron.sh install-scrape    # GDELT only
./scripts/setup_cron.sh remove-collect
./scripts/setup_cron.sh remove-scrape

# View logs
tail -f logs/collection_$(date +%Y%m%d).log   # NewsData logs
tail -f logs/gdelt_$(date +%Y%m%d).log        # GDELT logs
```

**Schedule:**
| Time | Job | Description |
|------|-----|-------------|
| 12am, 6am, 12pm, 6pm | NewsData | NewsData.io API (50 calls) + scrape (100 articles) |
| 3am, 9am, 3pm, 9pm | GDELT | GDELT API (6h window) + scrape (100 articles) |

## Scrape-Only Mode

If you have articles already fetched but not yet scraped:

```bash
# Only scrape pending articles (skip API collection)
uv run python scripts/collect_news.py --scrape-only

# With custom limit
uv run python scripts/collect_news.py --scrape-only --scrape-limit 50
```

## Command-Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--source SOURCE` | API source: `newsdata` or `gdelt` | `newsdata` |
| `--dry-run` | Don't save to database, just show what would be done | False |
| `--max-calls N` | Maximum API calls to make | 200 |
| `--scrape-only` | Only scrape pending articles, skip API collection | False |
| `--scrape-limit N` | Maximum articles to scrape | 100 |
| `--timespan SPAN` | GDELT only: relative time window (e.g., `6h`, `1d`, `1w`, `3m`) | `3m` |
| `--start-date DATE` | GDELT only: start date for historical collection (YYYY-MM-DD) | - |
| `--end-date DATE` | GDELT only: end date for historical collection (YYYY-MM-DD) | - |
| `-v, --verbose` | Enable verbose/debug logging | False |

## Failed Calls and Exit Codes

Each API call ("fetch") either returns articles or fails with one class (`src/data_collection/fetch_failures.py`, #387, D072):

| Class | Meaning |
|-------|---------|
| `rate_limited` | HTTP 429 |
| `http_error` | Any other non-success status, and a NewsData 200 whose body reports an error (`status` other than `success`). A GDELT 200 with a plain-text error body is `parse` |
| `transport` | The request did not complete: timeout, connection refused or dropped |
| `parse` | The body is not the expected JSON shape, or every item it returned failed to parse |
| `checksum` | Bulk GKG files only: the file's md5 is not the one GDELT lists for it (#390, D074; the parser returns it, #392 wires it into collection) |

A GDELT body with no `articles` key is an empty result, not a failure. Items that cannot be parsed (no URL or title, or a parse error) are dropped and counted as unparseable articles.

NewsData is called with httpx directly (the `newsdataapi` SDK hid the failure class and slept up to 30 minutes between retries). A NewsData call that fails in transport or with a 5xx is retried once after 30 seconds; a 429 is never retried. GDELT calls are not retried. `--max-calls` and the run's `api_calls` count calls, not HTTP requests: a retried NewsData call counts once and makes two requests. The run records how many calls were retried and how many of those retries recovered.

The API key travels in the request's query string. The collection code never logs it, but httpx logs each request's URL at INFO on the `httpx` logger, so the key stays out of the logs only because `collect_news.py`'s `setup_logging` holds that logger at WARNING (tested through `main` in `tests/test_collection_fetch_failures.py::TestApiKeyStaysOutOfLogs`). Any other caller that builds a `NewsDataClient` with httpx logging at INFO would write the key; moving it to a header is #402, and the key the SDK already wrote to old logs is #400.

The run's summary prints failed calls by class, retried calls (and how many recovered) and the unparseable count, and its `collection_runs` row records them with the run's source (#391, D075; columns in [DATABASE.md](DATABASE.md#collection-runs-table)). How a run ends:

| Exit | When | `collection_runs.status` |
|------|------|--------------------------|
| 0 | Success, including a run where only some calls failed (counted, not errors) | `success` |
| 1 | Configuration error (before any run starts), or the run raised: an exception other than an HTTP request error, an unreadable or wrongly shaped body, or an item that fails to parse. One raised in the API phase ends the run before the scrape phase | `failed`; no row for a configuration error, under `--scrape-only`, or when the run's row was never created |
| 2 | Errors recorded: every call of the source failed (`<source>: all <n> calls failed (...)`), or an article failed to save | `partial` |

uv and argparse also exit 2 on their own errors. `--scrape-only` writes no `collection_runs` row and does not exit 2 (scraping records no errors). A `partial` run writes its first five errors (and a count of the rest) to `collection_runs.error_message`, a `failed` run the exception's text and the counts it reached. A dry run whose every call failed also exits 2; a dry run writes no `collection_runs` row (#391). The cron wrappers log the script's exit code (`set -e` no longer ends them first), and `scripts/gdelt_backfill.py` exits 2 when any batch recorded errors.

## Status Reporting

To check collection and labeling progress:

```bash
uv run python -c "
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import os

load_dotenv()
engine = create_engine(os.getenv('DATABASE_URL'))

with engine.connect() as conn:
    print('=' * 60)
    print('DATA COLLECTION STATUS REPORT')
    print('=' * 60)

    result = conn.execute(text('''
        SELECT COUNT(*) as runs, SUM(articles_fetched) as fetched,
               SUM(articles_scraped) as scraped, SUM(articles_scrape_failed) as failed
        FROM collection_runs WHERE started_at >= NOW() - INTERVAL '7 days'
    '''))
    row = result.fetchone()
    print(f'Last 7 days: {row.runs} runs, {row.fetched} fetched, {row.scraped} scraped, {row.failed} failed')

    # Live runs per source (rows before migration 010 have no source; needs migration 010 applied)
    for r in conn.execute(text('''
        SELECT source, COUNT(*) AS runs, SUM(fetches_attempted) AS attempted,
               SUM(fetches_succeeded) AS succeeded, SUM(articles_fetched) AS new
        FROM collection_runs
        WHERE started_at >= NOW() - INTERVAL '7 days' AND source IS NOT NULL AND run_mode = 'live'
        GROUP BY source ORDER BY source
    ''')):
        print(f'  {r.source}: {r.runs} runs, {r.succeeded}/{r.attempted} fetches succeeded, {r.new} new')

    print('\nLABELING STATUS')
    total = conn.execute(text('SELECT COUNT(*) FROM articles')).scalar()
    for status in ['labeled', 'false_positive', 'skipped', 'pending', 'unlabelable']:
        count = conn.execute(text(f\"SELECT COUNT(*) FROM articles WHERE labeling_status = '{status}'\")).scalar()
        print(f'  {status:<16} {count:>6} ({count/total*100:.1f}%)')
    print(f'  TOTAL           {total:>6}')
"
```

### Labeling Status Definitions

| Status | Description |
|--------|-------------|
| `labeled` | Successfully processed by LLM with ESG categories assigned |
| `false_positive` | Brand name matched but article is not about sportswear |
| `skipped` | Deliberately skipped (insufficient content, duplicate, etc.) |
| `pending` | Awaiting labeling (scraped successfully, ready to process) |
| `unlabelable` | Cannot be labeled (scrape failed, paywall, anti-bot, non-English, or scraped text that names none of the article's brands outside a site's cookie notice: `scrape_status='skipped'`, `scrape_error='No expected brand in scraped content'`, #227, #273) |

### SQL Queries

See `queries/` folder for comprehensive SQL queries:
- `collection_queries.sql` - Collection runs, scrape errors, diagnostics
- `labeling_queries.sql` - Labeling progress, brand labels, historical review
- `article_queries.sql` - Article search, brand analysis, content analysis
- `evidence_queries.sql` - Evidence matching and chunk analysis
- `scorecard_queries.sql` - Scorecard history, brand trends, medal tracking
