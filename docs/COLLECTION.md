# News Collection

This document provides detailed instructions for running the news collection pipeline.

> **Quick Start:** For a quick overview, see the [main README](../README.md#news-collection).

## Overview

The collection pipeline gathers news articles that name one of the tracked brands, from two sources:
- **NewsData.io** - Paid API with real-time news (requires API key)
- **GDELT** - Free bulk Global Knowledge Graph files, one every 15 minutes (`--source gdelt_gkg`)

### How articles are found

Articles are found by brand name. Scheduled collection uses no ESG keywords, so it does not
pre-select ESG stories; the ESG judgment is made later, at labeling.

- **NewsData.io** is searched with the brand names joined by `OR`, in groups that keep each query
  under the API's length limit, in English (`api_client.NewsDataClient`). The `--with-keywords`
  mode, which adds an ESG keyword to each query, is not used by the scheduled job
  (`scripts/cron_collect.sh`).
- **GDELT, since 2026-12-19**, is read from its bulk GKG files of English-language coverage, every
  file once. An article is kept when its title, or one of the organization names or other names
  GDELT extracted from it (`V1ORGANIZATIONS`, `V2.1ALLNAMES`), matches a tracked brand
  (`gkg_parser.py`, with the stricter `brand_match.COLLECTION_PATTERNS`: Columbia Sportswear and
  Brooks Running by full name only).
  A backfill (#394) read the same files for earlier dates, so some articles published before
  2026-12-19 came this way too.
- **GDELT, until 2026-12-19**, was searched through its DOC API with the brand names joined by
  `OR` and an English-source filter. That client was deleted in #393; articles it collected stay
  in the database.

Every article then passes the same filters: articles from blocked domains (`BLOCKED_DOMAINS`) are
dropped at collection, and when the full text is scraped, an article that is not in English or
whose text names none of its brands outside a cookie notice is skipped and never labeled.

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
2024-12-14 10:00:05 - __main__ - INFO -   Fetches (calls): 5
2024-12-14 10:00:05 - __main__ - INFO -   New articles: 50
2024-12-14 10:00:05 - __main__ - INFO -   Duplicate IDs skipped: 0
2024-12-14 10:00:05 - __main__ - INFO -   Duplicate titles skipped: 0
2024-12-14 10:00:05 - __main__ - INFO -   Filtered (no brand): 0
2024-12-14 10:00:05 - __main__ - INFO -   Filtered (blocked domain): 0
2024-12-14 10:00:05 - __main__ - INFO -   Articles scraped: 0
2024-12-14 10:00:05 - __main__ - INFO -   Scrape failures: 0
2024-12-14 10:00:05 - __main__ - INFO -   Failed calls: 0
2024-12-14 10:00:05 - __main__ - INFO -   Retried calls: 0 (0 recovered)
2024-12-14 10:00:05 - __main__ - INFO -   Unparseable articles: 0
```

## Production Collection

```bash
# Run full daily collection using NewsData.io (requires API key)
uv run python scripts/collect_news.py

# Run collection from GDELT's bulk GKG files (free, no API key needed; see below)
uv run python scripts/collect_news.py --source gdelt_gkg

# With custom limits
uv run python scripts/collect_news.py --max-calls 100 --scrape-limit 50

# Verbose mode for monitoring
uv run python scripts/collect_news.py -v
```

## GDELT Bulk GKG Files

GDELT's DOC API refused this host (#387), so GDELT is read from its bulk Global Knowledge Graph
files instead (#388); the DOC client was deleted in #393 (D077). GDELT publishes one GKG file
every 15 minutes; `--source gdelt_gkg` reads the
files due since the last run, each once, oldest first (#392, D076 and its amendment):

```bash
# Read the new GKG files, then scrape (exit 2 on any recorded error)
uv run python scripts/collect_news.py --source gdelt_gkg

# List the files a run would read, download and parse them, and log the articles it would save;
# writes no rows (apply migration 011 first: on a database without it, the run's init_db
# creates the table, #408)
uv run python scripts/collect_news.py --source gdelt_gkg --dry-run --max-files 4

# Scrape pending articles only (no API client, no NewsData key needed)
uv run python scripts/collect_news.py --source gdelt_gkg --scrape-only
```

- **Which files.** The newest file comes from `lastupdate.txt`, and every live run reads the tail of
  `masterfilelist.txt` (about 130 MB whole, so it is read with HTTP Range requests) for its window:
  from `GKG_CATCHUP_MAX_DAYS` (3; 1 to 30, or the run is refused) before now, or from the first live
  file if that is later, to the newest listed file. Every listed file in the window with no
  `gkg_files` row is due, so a file missed below the newest one (a run killed mid-file, a master
  list that lagged) is read on a later run. A first live run reads only the newest file (#394
  backfills history). Retries of `failed` files take at most a quarter of the run's file bound
  (`GKG_MAX_FILES_PER_RUN`, 48, `--max-files`), at least one, oldest first; new files fill the rest;
  what is left is read by later runs. A live run whose last file is older than the catch-up limit
  records the skipped span as an error. If the master list cannot be read, the run records the error
  and still reads the newest file.
- **State.** Each file read gets a `gkg_files` row ([DATABASE.md](DATABASE.md#gkg-files-table)):
  `processed` (its articles were saved in the same transaction, so a run killed mid-file leaves
  neither and a later run reads the file again), `refused` (the parser refused it, or its listed
  size is over what the parser reads; not read again: deleting its row re-queues it while its stamp
  is inside the window, for example after raising `GKG_MAX_UNCOMPRESSED_BYTES`) or `failed`
  (download, md5, or an exception while the file was read or saved; retried by later live runs,
  within the retry share, until it succeeds; a file that keeps failing can be set `refused` by hand
  after inspection). Each article is saved in its own savepoint: one that conflicts with a stored id
  or title counts as a duplicate and never fails its file.
- **One live run at a time.** A live run holds a database advisory lock while it reads files and
  judges days; a second live run records an error ("holds the live lock"), reads no file and exits
  2. Backfill runs (#394) do not take it; once a live row exists, a backfill never reads a file in the
  live window (with none, see D079 §3).
- **Integrity.** Listings are read over HTTPS only, with no redirects and TLS verified, from exactly
  `data.gdeltproject.org`; any line naming a GKG file must be well formed, or the listing is
  refused. A file is trusted on its md5 against the listing (D074 §4). A file listed over the
  parser's size limit is refused without being downloaded; each download asks for the body
  uncompressed, stops past its listed size, must have its body read within 5 minutes, and is retried
  once on a transport failure or a 5xx. The request phase as a whole is bounded by the cron's
  wall clock (below, D077), not by the code. Files are held in memory and dropped; nothing is
  written to disk.
- **Filters.** The parser's articles go through the same filters as the API sources (in-run id and
  title duplicates, no brand, blocked domains) and the same upsert (id and title already stored).
- **Counting.** A file counts as one fetch once it was downloaded and parsed, even if saving it then
  raised.
- **Run errors** (exit 2, `partial`, run-level errors listed first): the live lock held by another
  run; a file that failed or was refused; a file list that could not be read; a stale feed (the
  newest listed file older than `GKG_STALE_AFTER_MINUTES`, 90); a catch-up skip; and a UTC day this
  run completed whose processed files returned no brand-matched article. A day is judged once, by
  the run that completes it: a later file has been read, none of its files is `failed`, tracking
  began before it, and no gap between its files is longer than the stale limit. A day whose
  completing run ends before judging it is left unjudged (accepted; #396 covers yield). No new file
  on a fresh feed is a clean run with no fetch. A run that misses its schedule cannot report itself:
  that is `run_audit`'s and #396's.

The defaults are to be measured in operation (#410).

### Backfill (#394, D079)

`--backfill` reads the GKG files below the live window, from `--start` (a UTC day) up to the
oldest live file (exclusive; `--end`, a UTC day, ends it earlier), through the same per-file path:
each file gets a `gkg_files` row with `run_mode='backfill'`, committed with its articles. It does
not scrape. The DOC API's `scripts/gdelt_backfill.py` was deleted with its client (#393).

```bash
# The plan and a measured sample: files to read, bytes, seconds per file and the read time, a
# candidate estimate (likely high) and its slow-case scrape time; writes no rows
uv run python scripts/collect_news.py --source gdelt_gkg --backfill --start 2026-09-28 --dry-run

# Read the range (all of it, or in --max-files chunks); re-invoke to resume or retry failed files
timeout --kill-after=60 8h uv run python scripts/collect_news.py --source gdelt_gkg --backfill --start 2026-09-28
```

- **Range.** Refused before any run starts (exit 1): no live file and no `--end`; an `--end` after
  today (UTC) or after the oldest live file; a start not before the end; a range over 120 days; a
  start more than 180 days ago (the refusal bound; the tail read reaches further). `--scrape-limit`
  is refused with `--backfill`.
- **Which files.** Every listed file in the range with no `gkg_files` row, oldest first, plus the
  backfill's own `failed` rows (a quarter of `--max-files`, at least one, when given). Every
  resolved row is left. A live run never retries a backfill row.
- **Locks.** A backfill takes its own advisory lock, never the live one: a second backfill records
  an error and reads nothing, and the hourly live run goes on while a backfill reads.
- **Run errors** (exit 2): another backfill holds the backfill lock; a failed or refused file; an
  unreadable file list; 10 failed files in a row, which ends the reading (a network drop; re-invoke
  later; the failed files are retried by later invocations, a quarter of `--max-files` at a time
  when given); a day the backfill touched that is now complete (every
  listed file of the day in the range resolved) with no brand-matched article. The day of an end
  that is not midnight (the oldest live file's, by default) is never judged: the backfill reads only
  its part before the end. No stale-feed or catch-up check.
- **Wall clock.** A manual run has none, so a stalled request would hold its file's transaction;
  wrap an unattended run in `timeout --kill-after=60 <N>h`. A run stopped by it keeps every file it
  committed and leaves its `collection_runs` row `running` (D077 §2).
- **Scrape.** The closing summary prints the exact pending-scrape count with its typical (4 s an
  article, assumed) and slow-case (`SCRAPE_DELAY_SECONDS` plus a 30 s timeout; not a bound) times.
  Scrape with `--scrape-only --scrape-limit <count>` under a `timeout`. Both pending queues are
  taken newest published first (undated rows last), so the hourly cron's scrape takes live rows
  before backfilled ones (D079 §9).

**The owner's run sequence for #314's windows** (D079 §10):

1. `./scripts/backup_db.sh backup`.
2. The dry run above; read its counts and measured read time.
3. The read, in one sitting or `--max-files` chunks, under `timeout`.
4. The scrape: `timeout --kill-after=60 <N>h uv run python scripts/collect_news.py --source gdelt_gkg --scrape-only --scrape-limit <count>`,
   with `<count>` the pending-scrape count the read printed and `<N>` above its typical time;
   re-run for what a timeout leaves.
5. Labeling, not through `daily_labeling` (its run is killed at 1800 s, the FP pre-filter's batch
   call times out at 30 s, and an overlapping manual run labels the same articles twice):
   `./scripts/setup_cron.sh remove-agent-labeling`; compute the worst case (labelable count ×
   `worst_case_call_cost_usd`, `src/labeling/config.py`); loop
   `uv run python scripts/label_articles.py --batch-size 250` until nothing labelable is pending
   (attended, reading `labeling_runs.estimated_cost_usd` between batches, when the worst case is
   over the remaining credit); `./scripts/setup_cron.sh install-agent-labeling` before the next
   06:30 run. Rows a run leaves `failed` (credit used up mid-batch) are recovered with
   `backfill_relabel.py`'s `failed` arm.
6. Check new articles per day over the range and that no backfill `failed` rows are left.
7. A dry pack build before the issue's build day (`build_digest_pack.py --dry-run`): the trend
   window's weekly dedup grows with the backfilled rows.
8. Check the first feed export after labeling (Jekyll YAML and control characters).

## Scheduled Collection (Cron)

Set up automatic collection with two cron jobs:
- **NewsData job**: Fetches from NewsData.io API + scrapes (4x daily, requires API key)
- **GDELT job**: Reads GDELT's bulk GKG files + scrapes (hourly, free, no key needed)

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
| Hourly at :35 | GDELT | Bulk GKG files since the last run (`--source gdelt_gkg`, about 4) + scrape (50 articles), stopped at 50 minutes |

**The GDELT job's wall clock** (#393, D077). `scripts/cron_scrape.sh` runs the bulk path under
`timeout --kill-after=60 3000`, which signals uv and Python both: SIGTERM at 3000 s, SIGKILL 60 s
later. `GDELT_WALL_CLOCK_SECONDS` overrides 3000; the wrapper reads it from its own environment, not from
the project's dotenv file: set it as its own line in the crontab above the job line (e.g. `GDELT_WALL_CLOCK_SECONDS=1800`), which `setup_cron.sh` leaves alone and which applies to the jobs below it (only this wrapper reads it); not as a prefix on the job line, which `install-scrape` replaces. A value that is not a positive
whole number of seconds is logged and exits 2. On a host that stays awake a scheduled run ends before
the next hourly one starts. timeout's timer does not advance while the host is suspended, so a run
that spans a suspend can outlive the next start, as can a manual live run (no wall clock); either
can hold the live lock, and the next scheduled run then records the held lock, exits 2, and still
runs its scrape phase. A run stopped at the wall clock loses the file it was reading (its transaction
and `gkg_files` claim roll back with the connection, and the live lock is released), keeps every file
and scrape it had committed (each scrape commits on its own), and its `collection_runs` row stays
`running`. A `running` row is inferred stopped, not known to be: it may be a run that spanned a
suspend, a manual run still going, or a run ended by the wall clock, an out-of-memory kill, a host restart
or an interrupted manual run (Ctrl-C)
(#396 chooses its rule). Two scrape phases can overlap (a run refused the live lock still scrapes);
an article's scrape result is written only while it is still `pending`, so the first committed write
wins. The log's finish line names exit 124 (the wall clock) and 137 (SIGKILL: the backstop, or out
of memory). Moving from the DOC API's job: `./scripts/setup_cron.sh install-scrape` replaces the
crontab's live lines naming the script unless they are exactly the entry (another schedule, a
duplicate, a prefix on the job line; comment lines are not counted, but a replacement removes them
too), and `status` then lists every such line (until then the old entry runs the bulk path at the old times).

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
| `--source SOURCE` | `newsdata` or `gdelt_gkg` (bulk GKG files) | `newsdata` |
| `--dry-run` | Don't save to database, just show what would be done | False |
| `--max-calls N` | Maximum API calls to make (not with `gdelt_gkg`) | 200 |
| `--max-files N` | `gdelt_gkg` only, not with `--scrape-only`: most GKG files one run reads | 48 (`GKG_MAX_FILES_PER_RUN`); a backfill: every file in its range |
| `--backfill` | `gdelt_gkg` only, not with `--scrape-only`: read the files below the live window (needs `--start`) | False |
| `--start DATE` / `--end DATE` | `--backfill` only: first UTC day to read; the UTC day it stops before | — / the oldest live file |
| `--sample-files N` | `--backfill --dry-run` only: files read to measure | 96 |
| `--with-keywords` | Search with brand + keyword combinations (not with `gdelt_gkg`) | False |
| `--scrape-only` | Only scrape pending articles, skip API collection | False |
| `--scrape-limit N` | Maximum articles to scrape | 100 |
| `-v, --verbose` | Enable verbose/debug logging | False |

## Failed Calls and Exit Codes

Each fetch (a NewsData call or a GKG file) either returns articles or fails with one class (`src/data_collection/fetch_failures.py`, #387, D072):

| Class | Meaning |
|-------|---------|
| `rate_limited` | HTTP 429 |
| `http_error` | Any other non-success status, and a NewsData 200 whose body reports an error (`status` other than `success`); a GKG download whose body is not its listed size, or sent with a Content-Encoding other than identity (a GKG listing sent that way is refused as a run error, D076) |
| `transport` | The request did not complete: timeout, connection refused or dropped |
| `parse` | NewsData: the body is not the expected JSON shape, or every item it returned failed to parse. GKG file: the zip is refused (unreadable, a member count other than one, an unexpected member name or compression, or a declared unzipped size over `GKG_MAX_UNCOMPRESSED_BYTES`), or every row was unparseable (D074) |
| `checksum` | Bulk GKG files only: the file's md5 is not the one GDELT lists for it (#390, D074) |

A NewsData item that cannot be parsed (no URL or title, or a parse error) is dropped and counted as an unparseable article. A GKG row that cannot be built (not 27 fields, or a URL or title that cannot be stored) is counted as unparseable; a row that is not a web article, has no title, or names no tracked brand is left out and counted by reason in `collection_runs.articles_dropped` (D074).

NewsData is called with httpx directly (the `newsdataapi` SDK hid the failure class and slept up to 30 minutes between retries). A NewsData call that fails in transport or with a 5xx is retried once after 30 seconds; a 429 is never retried. `--max-calls` and the run's `api_calls` count calls, not HTTP requests: a retried NewsData call counts once and makes two requests. The run records how many calls were retried and how many of those retries recovered.

The API key travels in NewsData's `X-ACCESS-KEY` request header, the method its [authentication docs](https://newsdata.io/documentation/api-authentication) recommend, and in no URL (#402). httpx logs each request's method, URL and status at INFO on the `httpx` logger and httpcore's DEBUG trace prints no header values, so a caller that builds a `NewsDataClient` under any logging level writes no key (`tests/test_collection_fetch_failures.py::TestApiKeyStaysOutOfLogs`, also through `main`). `collect_news.py`'s `setup_logging` still holds the `httpx` logger at WARNING, now only to keep a request line per call out of the logs. If NewsData stopped reading the header, every call would get a 401, counted `http_error`, and the run would exit 2. The key the `newsdataapi` SDK wrote to logs before #387 is #400.

The run's summary prints failed calls by class, retried calls (and how many recovered) and the unparseable count, and its `collection_runs` row records them with the run's source (#391, D075; columns in [DATABASE.md](DATABASE.md#collection-runs-table)). How a run ends:

| Exit | When | `collection_runs.status` |
|------|------|--------------------------|
| 0 | Success, including a run where only some calls failed (counted, not errors) | `success` |
| 1 | Configuration error (before any run starts), or the run raised: an exception other than an HTTP request error, an unreadable or wrongly shaped body, or an item that fails to parse. One raised in the API phase ends the run before the scrape phase | `failed`; no row for a configuration error, under `--scrape-only`, or when the run's row was never created |
| 2 | Errors recorded: every call of the source failed (`<source>: all <n> calls failed (...)`; `files` for `gdelt_gkg`), or an article failed to save; for `gdelt_gkg` also the run errors listed under [GDELT Bulk GKG Files](#gdelt-bulk-gkg-files) | `partial` |

uv and argparse also exit 2 on their own errors. `--scrape-only` writes no `collection_runs` row and does not exit 2 (scraping records no errors). A `partial` run writes its first five errors (and a count of the rest) to `collection_runs.error_message`, a `failed` run the exception's text followed by the errors recorded before it (five entries at most, then a count of the rest) and the counts it reached. A dry run whose every call failed also exits 2; a dry run writes no `collection_runs` row (#391). The cron wrappers log the script's exit code (`set -e` no longer ends them first; `tests/test_cron_wrappers.py`, #403).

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
