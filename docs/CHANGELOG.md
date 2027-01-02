# Changelog

This document tracks significant changes to the ESG News Classifier pipeline, including new features, policy updates, and migrations.

## 2027

### 2027-01-02: run_audit flags a degrading collection source (#396, D082)

- `run_audit` gains `check_source_health` and `send_source_health_alerts`. Each watched source (`newsdata`, `gdelt_gkg`) is judged from its live `collection_runs` rows by `src/agent/source_health.py`: `failure_rate` (failed over attempted fetches across `AGENT_SOURCE_HEALTH_SPAN_HOURS`, above `AGENT_SOURCE_MAX_FAILURE_RATE`), `no_yield` (no terminal run that saved a new article in `AGENT_SOURCE_NO_YIELD_HOURS`, including no terminal run; always judged) and `low_yield` (new articles per successful fetch in the last 24 h below `AGENT_SOURCE_YIELD_RATIO` times the median of `AGENT_SOURCE_BASELINE_DAYS` earlier 24 h windows).
- A terminal run is any status but `running`, so `partial` and `failed` runs count through their fetch counts. A `running` row is never a run; its count is reported. A condition without the data to judge it is listed with its reason and does not change the verdict.
- A degraded source alerts (`notifications.send_source_health_notification`: source, conditions, observed values, thresholds) every audit window and lets the run complete. A check that cannot run makes every watched source `unknown`, sends a check-failure alert and fails the run: `run_audit` now fails during a database outage, after its archive checks have run and alerted.
- Source verdicts use `source_health_<source>` subjects, `SOURCES_KEY` and their own `source_health_summary`; `audit_summary` stays workflows only and goes non-healthy when a source is degraded, unknown or unchecked.
- `source_health_sources` and `source_health_retired` (code-only) must together equal `SOURCE_UNITS`. The check selects counts only and never reads `error_message`.
- D082 amends D075's consequence for #396 (stale `running` rows, `failed` runs, a NULL source) and fixes how yield is computed (new articles per successful fetch). #80's collection half stays open.
- Tests: `tests/conftest.py` replaces `run_audit._read_source_runs` for every test, unconditionally, with a reader that raises, so no test reaches a real database through the workflow.

### 2027-01-01: The series method is recorded, and the launch post states it (#437, D081)

- D081 records how an issue is made. Counts, charts, tags and quotes are pack-backed: they can be re-derived from the repository, and code checks the code-written ones other than the OG card's (#349) and the quotes. A detail the owner adds from the full text of a cited article is source-backed: the owner checks it against the article under `claims_verified`, no script checks it, and it only elaborates an item the pack holds. Quotes stay verbatim from pack excerpts. Claude Code drafts the title and the owner's note and makes the brand-section edits the owner asks for.
- The launch post's steps 6 and 7, "How to check an issue" and the AI-use paragraph describe this method. Its three dated Update notes at the top are replaced by a `## Revisions` section at the end, one dated line per change. From issue 2 on, an issue says how it was made only when it departs from the launch post's method. `AI-DISCLOSURE.md` points to the launch post for how an issue is drafted.
- The `sustainability-review` skill adds step 6d (details from a full article, the source-backed list), the interim full-text copy scan at checklist item 7 until #438 lands, and the cited-article check at item 8.

## 2026

### 2026-12-28: A dry run reports what rewriting stored titles would change (#430 PR 1)

- `scripts/rewrite_stored_titles.py --dry-run` reads one read-only snapshot and reports every row whose title differs from `stored_title(title)` (`padded`, `not_normalized`, or both; by source), and every collision group: rows sharing PostgreSQL's `lower()` of their rewritten titles, which `ix_articles_title_lower` would refuse, so duplicates the pre-#412 check missed. The candidate is computed in Python (`str.strip()` strips all Unicode whitespace, `btrim` spaces only) and lowered in PostgreSQL, the index's expression, so the rewrite meets no group the dry run did not predict.
- Each group lists each row's id, source (read off `raw_response`: `gdelt_gkg`, `gdelt`, `newsdata`), `published_at`, labeling status and labels, how many rows are labeled and whether their labels agree (the scorecard dedup's label guard), whether it falls in the digest's window or trend window (default: 14 and 91 days ending the most recent Sunday on or before yesterday, UTC), and any `HUMAN_RULINGS`, `FP_EVAL_HOLDOUTS` or eval-case row. Exit 1 with any group. `--dry-run` is required: the rewrite is #430's second PR.
- Logic in `src/data_collection/title_rewrite.py`; `eval_case_ids` moved from `scripts/triage_no_brand_content.py` to `provenance.py` (re-exported).
- Run on 2026-12-28: 424 of 20,476 rows would change (406 padded, 18 not normalized: decomposed accents ftfy composes), and no collision group, so #430 does not block #314.

### 2026-12-28: The title check runs on the value stored (#412)

- `Database.upsert_article` checked an incoming title before normalizing it and stripped it in the check but not in the INSERT, so a title differing from a stored one only by an HTML entity, mojibake, decomposed accents, a ligature or a C1 control, a padded title identical to a padded stored one, or a title PostgreSQL's `lower()` matches to a stored one and Python's does not (final sigma) passed the check and hit `ix_articles_title_lower` at insert. Since #411 the savepoint counted those as duplicates; now the check finds them.
- `text_normalize.stored_title` (`normalize_text`, then stripped) is the rule `upsert_article` stores titles by (`scripts/repair_text_encoding.py` still writes `normalize_text` unstripped; #430). `upsert_article` stores it and compares `lower(title)` in SQL against `lower()` of it and of the normalized title before stripping, which keeps a padded title identical to a padded row stored earlier a duplicate. New titles are stored stripped; stored rows are not rewritten (#430). A second whitespace-only title is a duplicate.
- `collector.normalize_title`, the in-run dedup key, is `stored_title` lowercased, so in-run and stored dedup read the same text. D076 amendment §3 carries a dated amendment.
- Tests through `upsert_article` against PostgreSQL, one per class, each first showing the old check missed it; a padded row stored before the change; the savepoint backstop against the real index.

### 2026-12-28: NewsData's API key is sent in a header, not the URL (#402)

- `NewsDataClient` sends the key in NewsData's documented `X-ACCESS-KEY` header (`api_client.NEWSDATA_KEY_HEADER`) and no longer as the `apikey` query parameter, so no request URL holds it: httpx's INFO request line, an exception's text and an error that quotes the URL cannot carry it, whatever the caller's logging setup. Previously the key stayed out of the logs only because `collect_news.py` held the `httpx` logger at WARNING (#387, D072).
- Tests pin the header on every request (retries included), no `apikey` in any URL, and no key in the logs of a client built outside `collect_news.main()` with httpx at DEBUG; they fail against the previous client. A local probe over a real socket confirmed httpcore's DEBUG trace prints no header values.
- If NewsData stopped reading the header, every call would get a 401 (`http_error`) and the run would exit 2. Rotating the key and removing it from old logs is #400.

### 2026-12-27: The digest pack counts the skips outside the judged count by reason, and the funnel refuses the ones its caption does not describe (#420, D080)

- **Pack schema 1.3**: `funnel.skips_outside_judged` counts the window's `skipped` articles with no sportswear `brand_judgments` row (outside `esg_share.judged_articles`) by class, assigned by who judged the skip first (`human_ruled`, `llm_judged_without_row`, `unattributed`), then, for an unjudged skip, by its stored reason (`insufficient_content`, `no_brands_mentioned`, `no_verdict`, `brand_unjudged`). No earlier field changes. `pack.sportswear_judged_ids` is the one judged rule the ESG share, the funnel and the weekly chart read.
- **Refusal**: `charts.funnel_values` (the funnel chart, the view-4 methods footer, the OG card) refuses a pack holding a class the caption's remainder sentence does not describe (all but `insufficient_content` and `no_brands_mentioned`), a 1.3 section that is not exactly 1.3's classes or does not add up, and a pack before 1.3 with any skip outside the judged count. A `human_ruled` refusal names #426 (counting a human sportswear ruling as judged). Closes D065's #386 residual.
- **Readers**: `changes.READABLE_SCHEMA_VERSIONS` and `VIEW_4_SCHEMA_VERSIONS` read 1.3; views 1-3 drop the section and view 4 sends no funnel, so no prompt view sends it. `build_digest_pack.py`'s summary prints the section and any refusal, before a paid draft. Drafts built before 1.3 must be rebuilt.
- **Draft gate**: `draft_digest.py` writes every view's methods footer before any call, dry run and `--from-draft` included, and refuses (exit 1) a pack whose footer cannot be written; for view 4 that is the footer `render` writes, so a pack the funnel refuses no longer reaches a paid draft. Views 1-3's footer does not call `charts.funnel_values` (it reads only `funnel.collected`), so they gain no funnel refusal. The `sustainability-review` skill's step 3 treats a `REFUSED:` summary line as a no-go (D080 §5, amended).

### 2026-12-26: The methods footer and launch post describe collection without brand-name queries (#395, D077 amended)

- **Footer**: both branches of `draft.methods_footer` (view 4 and views 1-3) state `draft.COLLECTION_SENTENCE`: "Collection finds articles by brand name in GDELT's news data and NewsData.io's search, not by ESG keywords. What those sources hold and match is a sample of the coverage, not all of it", linked to `docs/COLLECTION.md` (`COLLECTION_DOCS_URL`). The sentence holds for the DOC API's search and for the bulk GKG files. No view-4 digest post is committed, so no committed post changes; the captured site-build fixture keeps the old footer (it is production markup, not compared with `methods_footer`).
- **Launch post**: step 1 says articles are found by brand name and links the same document; the coverage limit reads "what GDELT's records and NewsData.io's search matched to these brand names"; an Update note (2026-12-26) names the switch to bulk files on 2026-12-19. The OG card's source row ("GDELT, NewsData.io") is unchanged.
- **Collection docs**: `docs/COLLECTION.md`'s Overview, the footer's and the post's link target, says how each source finds articles (NewsData.io's `OR`-grouped brand-name queries with no ESG keywords on the scheduled job; GDELT's bulk files matched on the title and extracted names since 2026-12-19, and its DOC API's brand-name search until then), and the filters every article then passes; it and `README.md` no longer call the collected articles "ESG-related".

### 2026-12-23: A GKG backfill reads below the live window, and both pending queues are taken newest published first (#394, D079)

- **Backfill**: `collect_news.py --source gdelt_gkg --backfill --start YYYY-MM-DD [--end] [--max-files N]` (`GkgCollector.backfill`) reads the listed GKG files from the start day up to the oldest live `gkg_files` row (exclusive) through the live path's claim, read and save, each row `run_mode='backfill'`, one `collection_runs` row with `run_mode='backfill'`. It plans by set difference (`plan_backfill`), retries only backfill `failed` rows, never reads a stamp with a live row, takes its own advisory lock (`BACKFILL_LOCK_KEY`, never the live one), stops after 10 failed files in a row, judges only the days it touched that are now complete (`backfill_days_to_judge`, by listed stamps; never the day of an end that is not midnight, which it reads only part of), and does not scrape. Resuming is re-invoking.
- **Refusals** (`BackfillRefused`, exit 1, before any run starts): no live row and no `--end`; an `--end` after today (UTC) or after the oldest live row; a start not before the end; a range over 120 days; a start more than 180 days ago. `--scrape-limit` with `--backfill` exits 1. `GkgFeed.since` takes `max_bytes` and `start_bytes` (the backfill passes `BACKFILL_TAIL_MAX_BYTES`, 8 MiB); live runs keep the defaults.
- **Dry run**: no lock and no row; files listed, resolved, to read, retries and bytes; `--sample-files` (96) files spread over the planned files read to measure seconds per file and the extrapolated read time; candidates as an estimate from the sample, likely high, with slow-case (not a bound) and typical scrape times. A real run's summary prints the exact pending-scrape count with both times.
- **Queue order**: `database.newest_published_first` (`published_at DESC NULLS LAST, created_at DESC NULLS LAST, id`) orders both `get_articles_pending_scrape` and `get_articles_pending_labeling`, so live rows are scraped and labeled before backfilled ones and `daily_labeling` labels the newest first; no time-zone conversion, so the order is the same in any session time zone and on either `created_at` type. Title dedup in a labeling batch keeps the earliest published copy (`_deduplicate_by_title` chooses survivors over an oldest-first copy and returns the batch in its newest-first order). Residuals in D079 §9; D076 §8 amended.
- **Labeling**: no cost cap in code; the owner's procedure (cron off, worst case first, `--batch-size 250` loop, cron back on) is in `docs/COLLECTION.md` and D079 §10. #394 stays open until the owner's backfill is scraped and labeled.
- **Also**: `scraper.REQUEST_TIMEOUT_SECONDS` names the scraper's 30 s timeout; `Database.count_articles_pending_scrape`; the `test_db` fixture deletes `gkg_files` rows before `collection_runs`.

### 2026-12-22: The digest funnel caption names Digital and does not call the remainder a judgment (#386, D065 amended)

- **Categories**: `charts.funnel_caption`, the funnel chart's caption and the view-4 methods footer's funnel (one wording), says the third count's articles were "about environmental, social, governance or digital topics". The count, `esg_share.labeled_judged_articles`, is unchanged and includes Digital-only articles.
- **Remainder**: a new sentence states the articles between the first and second counts, "The other <n> were not about the brands, could not be read, or repeated another article's headline." (singular at 1, left out at 0), so articles never judged (`unlabelable`, `deduplicated`) are not read as judged not to be about the brands.
- **Refusals** (`charts.funnel_values`, which the funnel chart, the view-4 methods footer and the OG card all read, so they refuse together): an article in a labeling status the sentence does not describe (outside `charts.FUNNEL_STATUSES`: `labeled`, `skipped`, `false_positive`, `unlabelable`, `deduplicated`; so `pending` and `failed`), a labeled article outside the third count (`funnel.by_status.labeled` above `esg_share.labeled_judged_articles`), and counts out of order (judged above collected, labeled above judged). A pack built while window articles are still pending or failed is refused until they are labeled or resolved. Accepted residual: skips outside the judged count, which the pack does not separate by reason.
- **Unchanged**: the short labels keep "ESG" (`charts.FUNNEL_LABELS`, the OG card's left panel, the weekly chart), the views 1-3 footer, and the pack. No digest post is committed, so nothing is re-rendered; the launch post's funnel description stays true and #395 re-checks it.

### 2026-12-21: pages-sync refuses a run behind a later change to the publisher's inputs (#320, D078)

- **Guard**: a `sync` step, `Guard — refuse a run behind a later posts/ change`, runs after detect and before the PAT preflight, the Pages clone and the transform. It fetches `main` (anonymous, blobless) into `refs/pages-sync/main` and refuses the run:
  - when a commit in `<sha>..main` changes `posts/` or `tooling/publish-to-pages.py` (the error names the newest such commit and the count);
  - when those paths differ between the sha's tree and main's (a merge resolution `rev-list` does not list);
  - when the sha is not on `main`;
  - when the fetch or any check fails.

  Dry runs are exempt.
- **Why its own fetch**: with `fetch-depth: 0`, `actions/checkout` fetches again with `+<sha>:refs/remotes/origin/main` when `main` has moved, so `origin/main` is always the run's sha.
- **Checkout**: the source checkout takes `fetch-depth: 0` and `filter: blob:none` (history without file contents), still with no persisted credential.
- **After a refusal**: dispatch from `main`. No newer run is promised: a change to `tooling/publish-to-pages.py` alone triggers none, and a re-run can cancel the pending one. A dispatch pushes nothing if the site already has `main`'s posts.
- **Scope**: every publishing run is checked, not only re-runs. A re-run of a run created before this change has no guard. #320's second criterion now names the publisher's inputs (owner).
- **Tests**: `tests/test_pages_sync_guard.py` runs the step against a local bare remote, in a full clone whose refs are set the way `actions/checkout` leaves them (`origin/main` at the sha). It pins the step's place, condition and environment, and the ref it compares against.

### 2026-12-21: The GDELT cron runs at minute 35 (#410, D077 amended)

- **Schedule**: `setup_cron.sh` schedules `cron_scrape.sh` hourly at :35 instead of :30. GDELT lists each 15-minute GKG file before it serves it, and a run starting at :30 asked for the :30 file about 3 s later: 4 of the first 27 bulk runs got HTTP 404 on it and exited 2 (`partial`), each file processed by the next run. :35 gives the newest file 5 minutes. A 404 on the newest file can still happen if GDELT publishes late; #410 counts them before deciding whether that 404 should stop being a run error.
- **Owner**: reinstall the job (`./scripts/setup_cron.sh install-scrape`), which replaces the installed :30 entry; `status` reports the :30 entry as not what `install-scrape` writes until then.

### 2026-12-19: The GDELT cron runs the bulk path, and the DOC client is deleted (#393, D077)

- **Cron**: `scripts/cron_scrape.sh` runs `collect_news.py --source gdelt_gkg --scrape-limit 50` (`--frozen --no-sync` kept, #51) under `timeout --kill-after=60 3000`: SIGTERM at 3000 s, SIGKILL 60 s later. `GDELT_WALL_CLOCK_SECONDS` in the wrapper's own environment (the wrapper does not read the project's dotenv file; set it as its own line in the crontab above the job line (e.g. `GDELT_WALL_CLOCK_SECONDS=1800`), which `setup_cron.sh` leaves alone and which applies to the jobs below it (only this wrapper reads it); not as a prefix on the job line, which `install-scrape` replaces) overrides 3000; a value that is not a positive whole number of seconds is logged and exits 2. `setup_cron.sh` schedules it hourly at :30; `install-scrape` (and `install`) replaces the crontab's live lines naming the script unless they are exactly the entry (another schedule, a duplicate, a prefix on the job line; comment lines are not counted, but a replacement removes them too), and `status` then lists every such line. The owner reinstalls the job: `./scripts/setup_cron.sh install-scrape`.
- **A run stopped at the wall clock**: SIGTERM reaches uv and Python (no `--foreground`); the file being read rolls back with its `gkg_files` claim, the live lock is released, and the run's `collection_runs` row stays `running`. On a host that stays awake a scheduled run ends before the next starts; a run that spans a suspend (timeout's timer does not advance) or a manual live run can outlive it, hold the lock, and make the next scheduled run exit 2, which still scrapes. A `running` row is inferred stopped, not known to be; #396 chooses its rule. The log names exit 124 (wall clock) and 137 (SIGKILL: backstop or out of memory).
- **Scrape phase**: `scrape_pending` commits each article's update in its own session, so a stopped or failing phase keeps the scrapes before it (amends D075 §10). `update_article_content` writes only a row still `pending` (one UPDATE), so when two scrape phases overlap the first committed write wins; a later one writes nothing and is counted as neither scraped nor failed.
- **Deleted**: `src/data_collection/gdelt_client.py`, `scripts/gdelt_backfill.py`, `tests/test_gdelt_client.py`, `GDELT_TIMESPAN`, `GDELT_MAX_RECORDS`, and `collect_news.py`'s `--timespan`, `--start-date`, `--end-date`; `--source gdelt` is refused. `NewsCollector` is NewsData only (no `source` parameter), and `collector.run_mode_for` is deleted: a NewsData run is always `live` (amends D075 §6). `SOURCE_UNITS` keeps `gdelt` for stored rows.
- **Tests**: `tests/test_cron_wrappers.py` checks each wrapper's returned and logged exit code with a stub `uv` (#403), the GDELT command, its wall clock and refused values, and `setup_cron.sh` with a stub `crontab`; the NewsCollector tests that used the DOC client run on NewsData.

### 2026-12-18: The bulk GDELT path reads each GKG file once, in order (#392, D076)

- **Command**: `collect_news.py --source gdelt_gkg` (with `--max-files`, `--dry-run`, `--scrape-limit`, `--scrape-only`; the call options are refused with it) reads the GKG files due, oldest first, then scrapes. `--source gdelt` stays the DOC API until #393 switches the cron. A run is recorded in `collection_runs` with source `gdelt_gkg`. A dry run writes no rows; apply 011 before one, since a run's `init_db` creates a missing table (#408).
- **Migration**: `migrations/011_gkg_files.sql` adds `gkg_files`, one row per file resolved: `processed`, `refused` (not retried; deleting the row re-queues it inside the live window) or `failed` (retried by later live runs, at most a quarter of each run's file bound, at least one). `init_db()` builds the same table (`tests/test_gkg_collector_db.py::test_migration_011_builds_what_the_model_builds`). It also corrects 010's comment on `collection_runs.api_calls_made`. Apply 011 (after 010) before the bulk path runs.
- **Which files**: every listed file with no row inside the live window (from `GKG_CATCHUP_MAX_DAYS`, 3, bounded 1 to 30, before now, or the first live file if later, to the newest listed file), so a file missed below the newest one is read on a later run; plus `failed` live rows, which take at most a quarter of a run's `GKG_MAX_FILES_PER_RUN` (48), at least one, oldest first. A first live run reads only the newest file; a backlog past the window is reported. The window starts no earlier than the table's oldest live row. The run settings are checked before a run starts (a file bound and a stale limit of at least 1). Errors a run recorded are kept, and logged, even when it then raises.
- **Failed-run record, both collectors (amends D075 §4)**: a failed run's `error_message` is its exception followed by the errors recorded before it, five entries at most (`collector.run_lifecycle`); NewsData and DOC API runs included, so an all-calls-failed error recorded before a raising scrape phase is no longer lost.
- **State**: a file's articles and its `processed` row commit in one transaction, so a run killed mid-file leaves neither; an exception rolls that file back, marks it `failed` and moves on (and if that record fails too, the run ends `failed`). Each article is saved in its own savepoint: one that conflicts with a stored id or title (a title equal to a stored one only once normalized included) counts as a duplicate instead of failing its file. This applies to the API sources too, whose batch now really goes on after such a conflict (owner approved). A row keeps the run mode it was claimed under.
- **One live run at a time**: a live run holds a PostgreSQL advisory lock while it reads files and judges days; a second live run records an error and reads nothing. Backfill runs do not take it.
- **Listing and download** (`src/data_collection/gkg_feed.py`): `lastupdate.txt`, and the tail of `masterfilelist.txt` by HTTP Range requests, over HTTPS only, no redirects, TLS verified, host pinned, a 206 with a matching `Content-Range` required, a malformed GKG line or a stamp listed twice differently refused, every body uncompressed (`Accept-Encoding: identity`) and read within 5 minutes of the start of its read (after the headers). A file listed over the parser's size limit is refused unread; each download stops past its listed size, is retried once on a transport failure or a 5xx, never reports `parse`, and stays in memory.
- **Run errors** (exit 2, `partial`, run-level first): the live lock held; a failed or refused file; a file list that could not be read (the run still reads the newest file); a stale feed (`GKG_STALE_AFTER_MINUTES`, 90); a catch-up skip; and a UTC day the run completed with no brand-matched article. No new file on a fresh feed is a clean run.
- **Counting**: a file counts as one fetch once it was downloaded and parsed, even if saving it then raised.
- **Shared code**: the collector's filters, upserts, scrape phase and run lifecycle are module-level functions in `collector.py` (`filter_articles`, `save_articles`, `scrape_pending`, `run_lifecycle`) that `NewsCollector` and `GkgCollector` both call; counts are added after the caller's commit (D075 §10). The all-failed error and the no-fetch log name the unit (`files` for `gdelt_gkg`).
- **Amends D075 §5**: a file run's `api_calls_made` is NULL from creation, so a killed file run does not read as 0 calls.
- **Follow-ups**: the defaults and the retry share are to be measured in operation (#410); `upsert_article`'s title check before normalization is #412; dry runs and `init_db` are #408's; #394 backfills through this path below the live window.

### 2026-12-17: Each collection run records its source and its fetches (#391, D075)

- **Migration**: `migrations/010_collection_run_source_metrics.sql` adds `source`, `run_mode`, `fetches_attempted`, `fetches_succeeded`, `fetch_failures` (JSONB by class), `fetches_retried`, `retries_recovered`, `articles_returned`, `articles_unparseable` and `articles_dropped` (JSONB by reason) to `collection_runs`, nullable with no default (NULL: not recorded), with an index on `(source, started_at)`, and makes `started_at` and `completed_at` time-zone aware: a column still naive is converted reading its values as UTC, and the migration fails unless both end up aware. **Apply it to the database before this code reaches the collector** (the new code fails at its first INSERT on an unmigrated table; the code before it runs unchanged on a migrated one): back up, run the checks in the migration's header, then `psql -v ON_ERROR_STOP=1 --single-transaction`. A database-tier test applies 010 twice to a frozen copy of the pre-010 table (naive, and with `started_at` already aware), under a session that is not UTC, and compares the result with what `create_all` builds from the model.
- **Source**: `newsdata`, `gdelt` (the DOC API) or `gdelt_gkg` (`fetch_failures.SOURCE_UNITS`, which also gives each source's fetch unit: calls, or files for `gdelt_gkg`), written when the run is created, so a run that raises or is killed still has it. The caller creating the run passes the fetch path: `collect_daily_news` writes `NewsCollector.source`, the fetch path for both call sources, and #392's bulk path passes `gdelt_gkg` whatever its CLI flag. A run's source is a different field from an article's provenance (D074 §2). `run_mode` is `backfill` for a run given a start date (`gdelt_backfill.py`, `--start-date`) and `live` otherwise; `create_collection_run` takes `source` and `run_mode` keyword-only with no default.
- **Counting**: `SourceRunMetrics.record` (`fetch_failures.py`) counts each fetch's `FetchResult` once; `CollectionStats.api_calls`, `fetch_failures` and `articles_unparseable` read from it, so `api_calls` is this run's calls, not the client's lifetime counter. `FetchResult.retried` marks a retried NewsData fetch, and the run counts retried fetches and recovered retries (D072 §2's open question). A fetch that raised is not counted; the run ends `failed`. `api_calls_made` is written at completion from the same count for call runs and NULL for file runs.
- **Exception path**: the run's stats are owned by `collect_daily_news`, so a run that raises writes the counts it reached with status `failed`; an article counts as new, and a scrape as scraped or failed, only once its session commits.
- **Dry run**: `--dry-run` writes no `collection_runs` row (it wrote one whose new-article count was articles it would have saved).
- **Readers**: `daily_labeling`'s 24-hour counts are deliberately updated: still one row per run (tested against PostgreSQL), but a dry run writes no row (`test_a_dry_run_writes_no_run_row`) and a failed run contributes the articles it committed (`test_the_counts_reached_are_written`). `queries/collection_queries.sql`, `docs/COLLECTION.md` and the `esg-status` skill show live runs per source, once 010 is applied.

### 2026-12-16: A parser turns one GDELT GKG file into article records (#390, D074)

- **Parser**: `src/data_collection/gkg_parser.py`'s `parse_gkg_file(data, expected_md5)` reads one GKG 2.1 zip from memory and returns a `FetchResult`: the brand-matched web articles as `ArticleData`, or the failure that refused the file. No network, no database; fetching, state and saving are #392's, and nothing calls it yet.
- **Matching**: the title, and each entry of `V1ORGANIZATIONS` and `V2.1ALLNAMES` one name at a time, against `brand_match.COLLECTION_PATTERNS` (`collection_brands_in_text`): the scraped-text patterns with Columbia Sportswear and Brooks Running counted only by their full names. Each collection pattern is one of the brand's `BRAND_PATTERNS`, so the scraped-text test stays at least as wide. Altra Running keeps its bare "Altra" (owner).
- **Records**: `article_id` is md5(url), as on the DOC path; `language` `en`, `country` empty, `published_at` the file's `V2.1DATE`. `raw_response` is `{"source": "gdelt_gkg", "gkg_record_id", "gkg_date", "matched_by": {"title", "organizations", "all_names"}}`, so #398 can compare the matchers.
- **Refused or counted**: an md5 mismatch is the new `checksum` failure class; an unreadable zip, a member count other than one, an unexpected member name, a member compressed other than stored or deflate, or a declared unzipped size over `GKG_MAX_UNCOMPRESSED_BYTES` (default 64 MiB) is `parse`, and the member is read no further than its declared size, so memory stays within the cap; a malformed row (field count, an unstorable URL or title) is counted in `unparseable`, and a file of only malformed rows is `parse`; non-web, untitled and brandless rows are counted in the new `FetchResult.dropped`.

### 2026-12-16: Brand patterns no longer match "lining" or a lowercase "on cloud"/"on running" (#397, D073)

- **Li-Ning**: a separator is required between "Li" and "Ning" (a space or a hyphen form), or the run-together `LiNing` in that casing, so "lining" no longer matches ("relining", which never matched, is now tested too).
- **On Running**: the `On` token keeps its casing (`On` or `ON`, scoped inside each pattern with `(?-i:...)`), the word after it any case, so "on cloud", "on running", "on holding" and other casings of "On" ("on Running", "oN Cloud") no longer match while "On Cloud", "On running shoes" and "ON RUNNING" do.
- **Accepted residuals**: a sentence-initial, all-caps or title-case phrase ("On running days", "Doubles Down On Cloud"); the personal name "Li Ning" still matches, and a run-together "Lining"/"LINING" meant as the brand no longer does (collection's key is `li-ning`).
- **Invariant**: D044's "the brand test is never narrower than collection extraction" now exempts On Running with "On" in any casing but "On" or "ON" (`FIRST_WORD_CASED` in `tests/test_brand_match.py`); the collection extractors are unchanged. An article collected on a lowercase "on running" alone is skipped at the scrape as naming no brand, unless its scraped text names On Running in a form the patterns still match (the brand's own forms, or an accepted residual).
- **Follow-on**: D073 directs #390's GKG title matching to take its patterns from `brand_match`. Stored rows are the owner's triage (dry run, then the move after a backup); #287 keeps its corpus research.

### 2026-12-16: Collection counts failed calls by class, and a source whose every call failed fails the run (#387, D072)

- **Classes**: `src/data_collection/fetch_failures.py` defines `FetchFailure` (`rate_limited`, `http_error`, `transport`, `parse`) and `FetchResult`, which both clients' `search_news` now return. Only httpx request errors and JSON or shape errors are classified, and an item that fails to parse is counted; any other exception now propagates (the clients used to log and swallow every exception): the run is recorded `failed`, exits 1 and skips scraping. A call whose items all fail to parse is a `parse` failure; a GDELT body with no `articles` key is an empty result.
- **Run outcome**: `CollectionStats` gains `fetch_failures` (by class) and `articles_unparseable`. A run in which only some calls failed exits 0 with the counts; a run in which every call of its source failed records `<source>: all <n> calls failed (...)` in its errors, so it exits 2 and its `collection_runs` row is `partial`. A `partial` run writes its first five errors to `error_message` (a `failed` run keeps writing the exception's text). `collect_daily_news` builds its combined stats with `dataclasses.replace`, so `articles_blocked_domain` is no longer dropped.
- **NewsData**: called with httpx directly; the `newsdataapi` SDK is removed (it retried failures itself, up to 30 minutes apart, and raised one generic exception). One retry after 30 s on a transport failure or a 5xx, none on a 429; a retried call counts once against `--max-calls`. The query encodes spaces as `%20`, as the SDK did. The collection code never logs the key; httpx logs request URLs at INFO, so `collect_news.py` holding the `httpx` logger at WARNING is what keeps the key out of the logs (tested through `main`). Moving the key to a header is #402; the key the SDK wrote to existing logs is #400.
- **Cron and backfill**: `cron_collect.sh` and `cron_scrape.sh` log the script's exit code instead of ending under `set -e` first; `gdelt_backfill.py` exits 2 when a batch recorded errors. The "Failed collection runs" query in `queries/collection_queries.sql` selects `status <> 'success'`.
- **Docs**: `docs/COLLECTION.md` → Failed Calls and Exit Codes; D072. Follow-ups: #402 (key in a header), #403 (cron wrapper tests), retry counts on #391.

### 2026-12-13: A post is built into the Pages site before it publishes (#342)

- **Workflow**: `.github/workflows/site-build-check.yml` checks out the public Pages repo's `main` with no `token:` input (the job's read-only `GITHUB_TOKEN`, not persisted), copies every dated post in with `tooling/publish-to-pages.py` (same arguments and interpreter as `pages-sync`), builds the site with its own recipe (Ruby 3.3, `bundle install --jobs 4`, `JEKYLL_ENV=production bundle exec jekyll build`) plus `--future`, on Python 3.12 (`pages-sync`'s; the site builds on 3.13) with no pip cache, and runs the checker. It runs on pull requests that touch a post or the publishing code (path-filtered) and, as `build-check`, inside `pages-sync`, whose `sync` job now needs it: nothing is pushed unless the site built with the posts (Pages `main` as of the check's checkout; `sync` clones it again). A tripwire fails when the site's `deploy.yml` no longer contains one of the recipe's four key strings; pull requests upload the built site as an artifact.
- **Checker**: `tooling/check-site-build.py` (stdlib) reads the built pages, because `jekyll build` exits 0 on a missing layout, unreadable frontmatter or a skipped post: a build-log warning or error naming the post, the page at its permalink with its title, its `og:image` and the image file, and on a `digest` post the chart figures (each with an `<svg>`), citation tokens and anchors, brand headings, Sources entries and brand row against the source, with no footnote markup. It compares elements, not comments.
- **Credentials**: the check names no environment and no secret, persists no credential and has `contents: read`; `tests/test_site_build_workflow.py` pins that, the `build-check` call's shape, that neither job has an `if:`, and that a failed build piped through `tee` still fails the step. `sync`'s steps are unchanged.
- **Frontmatter contract**: `title` and `description` may not contain `"`; the site writes both into meta tags unescaped (`tests/test_posts_frontmatter.py`).
- **Trust and recovery**: on a publish the check runs the Pages repo's Gemfile and plugins in this repo's Actions; D071's threat statement says what that code can reach (this repo's cache scope, not the PAT). A failed publish is recovered by a dispatch from `main`; #320's re-run guard now blocks #314.
- **Docs**: `posts/README.md` → The site build check, owner setup steps 5 and 6; D071; dated amendments to D064 and D065 (feed reading is a manual check in #314's acceptance list). Follow-ups: #380, #381.

### 2026-12-13: A brand chart names the mixed mark only when it draws one (#367)

- **Legend and caption**: `charts.brand_context_svg` lists the mixed key (an outlined square half filled) in a brand chart's legend, and "a half-filled square mixed" in its figcaption, only when the chart has a `conflicting` item. The negative, neutral and positive keys are unchanged; on a chart with no mixed mark the ring's key moves to the first column of the second legend line, and the legend keeps its three-per-line grid and the chart its height.
- **Markup**: legend labels carry `class="dc-legend-label"`, so tests can read them.
- **Posts**: no digest post is committed, so no committed chart block changes. D064 §4 carries a dated amendment.

### 2026-12-12: The digest check reports article text copied without quotation marks (#370, D070)

- **`COPY`**: in every view, `digest_issue.py check` and the committed-post check in `tests/test_posts_frontmatter.py` report a run of 8 or more words of prose (`claims.COPY_MIN_WORDS`, the owner's threshold) that a window article's title, description, lede or excerpt, or a positive item's title, holds verbatim, with each source's citation key, field and URL. `check` lists each run under its sentence; the committed-post check lists each run. Runs from several sources that overlap are one finding.
- **What is read**: the unit as a reader sees it: an inline link's brackets and target are blanked, so its text joins the words around it. Quote spans as `_quotes` returns them, citation tokens and generated headings are cut as boundaries, so no run joins across them. Single-quoted text is prose. A view-4 tag line equal to code's, chart blocks, the Sources list, the brand row, HTML comments and the code-written tail are not read.
- **Dropped quotation marks**: a quote whose matched excerpt passage holds a quotation mark the quote left out (`claims.drops_marks`) is a `QUOTE` finding, unless an excerpt it matched holds the passage without one (another excerpt, or the same excerpt elsewhere) or the quote is already reported as nested. The committed-post check lists each reason a quote fails on its own line.
- **One word rule**: `claims.tokens` is defined through `token_spans`, which gives each word's core span; its output is unchanged, pinned against the previous rule in the tests.
- **Skill**: the claim-check reader's list (c) is retired; the owner rules on each `COPY` finding (rewrite or drop; a run from an excerpt may be quoted, and the re-run quote check decides), and the ruling is recorded.
- **Coupling**: lowering the threshold, changing `tokens` or `_NESTED`, or adding a source kind re-checks committed posts (#375).

### 2026-12-12: The digest OG card follows the reader-facing format (#365, D069)

- **Left panel, `This issue`**: the funnel chart's three labels and counts (`charts.FUNNEL_LABELS`, `charts.funnel_values`), then `dedup.after` as "ESG, after removing duplicates", the count the view-4 methods footer states. Plain counts; the v0.2.x "x of y" and "none judged" wording is gone.
- **Right panel, `Brands in this issue`**: each window brand in the post's order (`refs.alphabetical`) with its ESG items in this issue, one per article and topic, the count its brand chart caption states (`charts.brand_window_items`, read through the same `_brand_rows` and `_window_count` the caption uses). More than six brands: the five with the most items and "and <k> more brands". No brand: "No brand with ESG items". The panels are padded to equal row counts. Revises D060's trend-category panel, which v0.3.x posts no longer state.
- **Schema and window**: a card needs a schema 1.1 pack or later (`charts.chart_table`). The left sublabel's day count is derived from the window dates, and a pack whose `window.days` differs from them is refused.
- **Module direction**: `card.py` depends on `charts.py`, never the reverse. The category list and the date and count helpers moved into `charts.py`; chart output is unchanged.
- **#349**: its criteria are revised on the issue. No card figure depends on the trend table, so "another trend table" becomes "another pack".

### 2026-12-12: A view-4 digest file's tail is checked (#335, D068)

- **`LAYOUT`**: from the `## Sources` line to the end of the file, a view-4 working copy or post must be exactly what the render step writes (`render.tail_text`): `## Sources`, the refs block, `## The last <n> weeks`, the weekly chart block and the methods footer (`draft.methods_footer`), byte for byte with one newline after the footer and nothing else. Block contents stay with `REFS` and `CHART`; every other differing line is reported (`postcheck.layout`), by `digest_issue.py check` and by the committed-post check in `tests/test_posts_frontmatter.py`.
- **No footer cut on view 4**: `check_text` blanks the tail (when its `## Sources` line is unique) before the claim check, which no longer stops reading at a methods footer, so a footer-like block above `## Sources` is reported as unparsed rather than hiding the brand sections below it. Liquid and kramdown syntax is still looked for in the tail (`SYNTAX`). Views 1-3 keep the cut at the last footer.
- **Wording changes after publishing**: a change to the view-4 footer wording, the funnel caption it reuses or the tail's headings fails committed view-4 posts (a new prompt version does not). The repair path and the policy for published posts are #375's.
- **`check_text(text, pack, trend_days, *, prompt, post)`** takes the loaded digest prompt in place of `view4`; `refs.bounds` is the one lookup of the bounding headings, shared by `refs.sections` and the tail check.
- **Methods footer (view 4)** now names the FP pre-filter, at the owner's direction: "Before a language model reads an article, a machine-learning classifier filters out articles that use a brand's name for something else, such as the animal for Puma, or mention the brand only in passing."
- The review-round deferrals from #361 move to #373, which does not block #314.

### 2026-12-11: Digest prompt v0.3.1 is production (#361, D067)

- The owner promoted **v0.3.1** on the brand-section claim check's run over its five drafts: every draft resolves its numbered references, and what it still flags (quotes, and one uncited segment in a working copy made before `render` refused one) is fixed in the post PR (D066 §2). v0.2.3 is superseded.
- `scripts/draft_digest.py` without `--version` drafts under view 4, which needs a pack of schema 1.2 or later; tests that draft from earlier packs name v0.2.3.
- Not yet publishable: #365 (OG card), #370 (unquoted copying), #342 (site build) and #335 (methods footer and post-Sources layout checks) still block the first view-4 post.

### 2026-12-11: The digest claim check reads brand sections (#361, D067)

- **Brand sections** (`refs.sections`, the one reader): a view-4 post's region between `## What the news said` and `## Sources` (each with a blank line on each side), split only at generated brand headings. Any other heading or rule there (also in a list item), text before the first brand heading, a comment sharing a line with text anywhere after the frontmatter, a brand heading without its blank lines (blank as kramdown reads it: spaces, tabs, form feeds, vertical tabs) or outside the region, and window brand headings missing, repeated or out of order are reported. Any other heading added inside the region never ends a section; a second `## What the news said` or `## Sources` is reported, and no section is read. The claim check and the chart check take its line ranges.
- **`digest_issue.py check`** on a view-4 file reports (`SECTION`) a tag line that differs from the pack's labels, a paragraph or list item with text after its last citation token, a citation of an article not labeled for the section's brand (or a positive item's key), a quote whose excerpt is not stored under the section's brand naming it, an indented code line, and above the methods footer an inline link (the Sources list holds the only article links), citation-like text that is not a token (`[^1]`, `[3]`, `[ 3 ]`, `［3］`, `[a4]`), a backtick and three tildes in a row (a fence at any indent or after a list marker). A brand chart outside its brand's section is `CHART`. Only a paragraph's tail is read for citations: a sentence rule flagged the multi-sentence segments the model cites with one token, and the owner's read covers a sentence inserted before a later token. A view-4 file with no `digest_trend_days` is refused.
- **Nested quotes**: in every view a quote that holds a quotation of its own (an opening or doubled single quote, or an inner double quote) is a finding, for the owner to cut it to the speaker's words; a closing single quote alone is read as an apostrophe. A quote whose inner marks were dropped is #370's.
- **Line handling**: the claim check keeps every line in place (a comment becomes the line breaks it held), splits lines on `\n` alone and reads a lone carriage return as a line break.
- **`--context`** searches a quote in a brand section for the section's brand.
- **`src/digest/postcheck.py`**: `check_text`, the check's order without I/O. The claim check takes the tag lines and sections from its caller, so it imports no renderer.
- **Committed posts**: `tests/test_posts_frontmatter.py` runs `check_text` on committed digest posts against their committed packs (citations, quotes and brand sections; a citation token on an earlier view fails) and checks brand-chart placement. Checking the methods footer and the layout after `## Sources` is #335's.
- **Drafts**: `draft.build_request` checks a previous pack as the predecessor in every view, view 4 included.
- The markup renders as written under the site's kramdown (2.5.2, kramdown-parser-gfm 1.1.0, GFM input); the probe's run is recorded on PR #371.

### 2026-12-10: Digest prompt v0.3.1 candidate; render refuses an uncited segment (#360 PR2, D066)

The paid evaluation of the reader-facing prompt (#360's second PR):

- **Back-issue and first-issue drafts** under v0.3.0, then v0.3.1, from packs rebuilt at schema 1.2 with a 91-day trend table, each rendered, run through `digest_issue.py check` and read by a fresh reader (the skill's 6b). Findings and the comparison: `docs/ESG_DIGEST_SERIES.md`, decision 11.
- **Prompt v0.3.1**, registered as the **candidate** (v0.3.0 superseded, never promoted; production stays v0.2.3; promotion is #361's): v0.3.0's system prompt with rules against what its drafts got wrong (no article as a sentence's subject, attribution kept when made to a person or an organization, and articles that disagree given version by version, each cited; no added place, date, organization name or link between stories; qualifiers, scope, venue and verbs kept; facts only unmarked text states left out or kept with its subject; quotes hold only the speaker's words; the three-word reuse ban covers unmarked descriptions and ledes; a headline that names no brand, nor a product or person that identifies one, and no word on the volume of news; American English). View, reply schema, user template and model settings unchanged (`tests/test_digest_render.py`).
- **Prompting stops at rule text** (owner, D066): residual errors are caught by `check`, the 6b reader and the owner, and fixed in the post PR; a further version changes the model's input through the architect gate (#369), with v0.3.1's known defects (D066 §5).
- **`digest_issue.py render`** refuses a segment with a letter or digit and no citation key: the claim check never sees whether a segment is cited.
- Hiding the chart legend's mixed mark when a chart has none is #367; a quote holding a quotation of its own, and a citation check on post-PR edits, are #361's; a check for passages copied without quotation marks is #370 (blocks #314).

### 2026-12-10: Digest prompt v0.3.0 candidate, pack schema 1.2 and numbered references (#360, D065)

The reader-facing format (D062) gets its prompt, the post code writes around the reply, and the citation markup #361's check will resolve:

- **Pack schema 1.2**: each window article gains its feed `description` (at most 600 characters) and a `lede`, the opening of its scraped text without a cookie notice (whole paragraphs, else sentences, else words, at most 1,200 characters), `null` when absent. Views 1-3 drop both, so v0.2.x requests are unchanged for the same data. Not the full text: committed packs are public.
- **View 4** (`prompt_view_v4`): the window's articles by citation key (`a1`... in pack order), with title, source, date, description, lede and excerpts, each text marked per brand by whether it names it, and the window brands as a list, alphabetical ignoring case, with their articles and story groups (members labeled for that brand only). Fallback positive items get `p1`... keys for the owner-note scaffold; view 4 sends no positive item. No URL, funnel, share, tally, trend row or positive item. Refused for a pack before 1.2.
- **Prompt v0.3.0**, registered as a **candidate** (production stays v0.2.3; promotion is #361's): structured output under `reply_schema.json`, a working headline with no brand and, per brand, paragraphs of segments, each a plain text and the keys it cites. Same model and settings as v0.2.3; folds in #339's surviving items. Its raw draft is the reply JSON byte for byte, with no footer; a reply not of the schema's shape is not written.
- **`digest_issue.py render`** (`src/digest/render.py`) writes the working copy from a view-4 raw draft: headline and owner-note scaffold comments (the scaffold lists the pack's positive items with citation tokens), chart marker pairs, the "Brands in this issue" row, alphabetical brand sections with headings, tags and the model's paragraphs, the Sources list and the methods footer. It refuses a reply whose brands, keys or strings the pack does not admit.
- **`digest_issue.py refs`** (`src/digest/refs.py`) numbers citation tokens by first citation and writes the Sources list and brand row between markers; a cited article whose URL is not a plain http(s) link is refused. `check` on a view-4 file reports what it would change (`REFS`) and refuses a raw view-4 draft; on any other file it reports a refs or nav marker and any citation token, and blanks nothing; on a post it reports a left headline or owner-note comment (`PLACEHOLDER`, also in `tests/test_posts_frontmatter.py`). Grammar in `posts/README.md`.
- **Claim check**: a citation token's articles count as its paragraph's links, an unknown key is reported, and tokens and the exact generated headings of the pack's brands are masked before quotes are paired (any other heading is prose). The methods footer pattern also accepts `_Methods._`, the form Prettier leaves.
- **Charts**: a brand chart's caption says "too few to call a trend" for a category below the pack's `min_n`; the view-4 methods footer states the funnel in the funnel caption's words (`charts.funnel_caption`).
- The OG card's redesign for this format is #365. The paid back-issue and first-issue drafts are #360's second PR.

### 2026-12-09: Digest charts drawn from the pack (#359, D064)

The reader-facing format's charts (D062) are inline SVG in the post body, generated from the issue's pack and checked against it, so every plotted value is a pack field:

- `src/digest/charts.py` draws the window's funnel (articles that mentioned a tracked brand, about the brands, about ESG topics, counted before near-duplicate removal), the trend window's weekly totals (articles about the brands per week ending Sunday, the ESG part in color, the window's weeks outlined (dashed), after near-duplicate removal; `collected` is not plotted) and, for each brand with items in the window, its items as marks in a row per category, grouped by sentiment and told by shape as well as hue (negative a filled square, neutral a hollow square, positive a circle, mixed a half-filled outlined square), with the window's items ringed. The weekly chart sets the ESG part off with a gap and outlines this issue's weeks. Each chart has a title, and a caption that states every number in words.
- Text, axes and outlines are `currentColor`, so the charts follow the site's light/dark toggle; the fixed fills clear 3:1 against both site backgrounds. Each chart is drawn on a 360-unit canvas shown at most 432px wide, so its text reads at phone width. No `<style>` element, ids prefixed `digest-chart-`, no blank line inside a block, nothing Jekyll reads as Liquid, kramdown syntax or an emoji shortcode.
- `scripts/digest_issue.py charts --pack <pack> --post <post> --write` fills the blocks between `<!-- digest-chart: <id> -->` and `<!-- /digest-chart -->` markers (ids `funnel`, `weekly`, `brand:<Brand>`), leaving every byte outside them unchanged; the trend table and pack hash come from the post's frontmatter. `--preview` writes a page showing each chart on both backgrounds and at a phone's width.
- `digest_issue.py check` verifies the charts before the claim check (`CHART` findings): a post on a schema 1.1 pack must hold exactly the expected charts, each equal to what the pack generates; a draft has only its non-empty blocks verified, though an empty pair's id is still checked once the draft records `digest_trend_days`. The claim check reads the text with the blocks blanked, line numbers kept; `src/digest/claims.py` is unchanged.
- `tests/test_posts_frontmatter.py` checks each committed digest post's charts against its committed pack.
- The publisher is unchanged: the charts travel in the post body. The `sustainability-review` skill's post-PR checklist places the markers and fills them after the humanizer commit; prompt v0.3.0 (#360) is to emit the markers. A production site build and how feed readers show the charts are #342.

### 2026-12-09: Digest pack schema 1.1: story groups, brand items, weekly totals (#358, D063)

The digest data pack (`scripts/build_digest_pack.py`, `src/digest/pack.py`) moves to schema 1.1 for the reader-facing format (D062). It adds sections and changes no 1.0 field:

- `story_groups`: the window's deduplicated articles that cover one story, by text similarity alone (threshold 0.70, no label guard). Grouping is anchor-based: newest first, each anchor takes every later article at or above the threshold to it, so groups do not chain. The dry-run summary lists each group's titles for the owner to check. #360's prompt (view 4) is to write a group as one story; views 1-3 leave groups out.
- `brand_items`, in each trend table: every deduplicated (article, brand, category) item of each brand that has an item in the window, brands below `min_n` included, with `in_window` marking the window's. The brand context counts these items (the scorecard's unit), not story groups.
- `weekly`, in each trend table: collected, judged and ESG articles per week ending Sunday, after near-duplicate removal. Labeled articles, judged skips and the rest are deduplicated as separate classes, so every week has ESG <= judged <= collected. ESG means labeled with a sportswear judgment (the ESG share's numerator). Every calendar week is listed; a partial week says so in `days_in_trend`. The funnel chart counts before near-duplicate removal and the weekly chart after, so the two do not sum to each other.

The trend window default is 91 days (13 weeks ending Sunday), and a trend table shorter than the window is refused. A build embeds every article once (`embedding_text` in `src/scorecard/dedup.py` is the one text rule, used by the scorecard dedup too) and deduplicates the labeled articles once, over the longest trend table: the window and every trend table read their kept sets, counts and removed pairs off that pass, so they cannot disagree. `check_pack` reads 1.0 and 1.1; prompt views 1-3 drop the new sections, so a 1.1 pack's v0.2.x request differs from a 1.0 pack's only in `schema_version`; #360's view 4 reads them.

### 2026-12-09: The digest's reader-facing format (#357, D062)

The Sportswear Sustainability Review is written as news for nontechnical readers, organized by brand: a working headline the model proposes (no brand named), the owner's opening note carrying the positive items, a three-number funnel chart, links to each brand's section, alphabetical brand sections that summarize the coverage with numbered citations to one source list, per-brand trend-window context as unit squares with counts, a weekly chart across all brands, and the full pipeline funnel in the methods footer. The trend window becomes 91 days (13 weeks ending Sunday). Spec only: the pack (#358), charts (#359), prompt v0.3.0 (#360) and claim check (#361) implement it, and the first digest (#314) waits for them. Recorded as decision 10 in `docs/ESG_DIGEST_SERIES.md`.

### 2026-12-08: Digest cadence: Sunday window end, Tuesday issue (#355, D061)

A Sportswear Sustainability Review window ends on a Sunday (UTC), and the issue is built and published on the Tuesday after, once the Tuesday 06:30 `daily_labeling` run has labeled Sunday's tail. A Monday build would miss the part of Sunday that is scraped Monday morning. In `issue` mode the `sustainability-review` skill defaults its window end to the most recent Sunday on or before yesterday (UTC), and flags a non-Sunday end or an early run. `build_digest_pack.py` is unchanged. Recorded as decision 9 in `docs/ESG_DIGEST_SERIES.md`.

### 2026-12-05: The series OG card (#343, D060)

The Sportswear Sustainability Review's share card is settled. The chassis shared with the sibling series (template, palette, wordmark, `tooling/render-og-card.py`'s code) is unchanged, and its two-panel specimen carries the series frame under the title `Sportswear Sustainability` / `Review · <window end>`. A digest issue's card shows the issue's own counts, each one field of its data pack: the window's funnel on the left (articles collected, judged articles, "labeled of judged" articles with ESG content as counts rather than a percent, and the deduplicated n), and on the right each ESG category's brand items over the trend window, only where they reach the pack's minimum n, the gate the post's trends section uses. `scripts/digest_issue.py card` generates the brief from the pack (`src/digest/card.py`, filling `tooling/og-card.digest.toml`); it refuses a pack whose hash does not match, an existing output without `--force`, and a pack with several trend tables unless `--trend-days` names the post's. The figures are claims, checked with the post under `claims_verified`; checking a committed brief against its pack is #349. The subhead's "about 50 sportswear and outdoor brands" is the template's fixed description, not a pack field. The launch post's brief is `posts/images/sustainability-review-launch/og-card.toml`. The skill's post-PR checklist generates and renders the card.

### 2026-12-05: Series posts turn MathJax off (#344, D059)

Every post under `posts/` now carries `enable_math: false`, a required field in the frontmatter contract (`tests/test_posts_frontmatter.py`). The Pages site loads MathJax unless a page sets it, and MathJax reads the text between two `$` signs as inline math, so a digest paragraph with two dollar figures would have rendered as math. The contract takes exactly one unquoted `enable_math: false` line: a quoted `"false"` (a string to Jekyll), another spelling, or a second `enable_math` line is refused. There is no opt-in. The field governs the post's own page only: the title also appears on `/blog/`, the archive pages and other posts' related-posts lists, and the description on `/blog/`, where MathJax stays on, so the contract also refuses any `$` in `title` or `description`. The publisher copies the field unchanged; `tests/test_publish_dry_run.py` checks with `--dry-run` that the planned post keeps it.

### 2026-12-05: Liquid and kramdown syntax in digest posts (#337, D058)

`scripts/digest_issue.py check` reports Liquid and kramdown syntax in a digest draft or post: `jekyll_syntax` in `src/digest/claims.py` finds each `{{` (Liquid output), `{%` (Liquid tag), `{::` (kramdown extension), `{:` (kramdown attribute list) and `$$` (kramdown math) on every line after the frontmatter, HTML comments and the methods footer included, since Jekyll processes all of them. Each is listed as `SYNTAX (line n)` with its file line, counted in the report header, and makes the check exit 1; it is a finding class apart from `unparsed`, since the remedy is always to remove or rewrite it. The frontmatter is not scanned. `strip_frontmatter_and_footer` and the new scan share one frontmatter rule, which now recognizes an empty block. The publisher is unchanged (detection, not escaping). Single-dollar MathJax math on posts is #344.

### 2026-12-05: Digest prompt v0.2.3 and view 3 (#331, D057)

Digest prompt v0.2.3 is production. It reads a new view 3 (`prompt_view_v3` in `src/digest/changes.py`): view 2 with each excerpt marked by whether it names the brand it is stored under (`{"text", "names_brand"}`, computed with `claims.names_brand`, the quote check's own brand test) and without the 14-day ESG share's sentiment split, which is counted before near-duplicate removal. The prompt quotes only excerpts that name their brand, in a paragraph naming that brand; it describes the others in its own words, keeping their subject and naming the brand only in the label sentence. It also copies link addresses exactly, names the brand in each article's label sentence (rule 9's fallback template and rule 6's industry rows do not yet; those and other rule conflicts found in review are v0.2.4, #339), and fixes v0.2.1's known gaps (rule 1's exceptions, the brand share's judged-articles gate, a null trend-window share). v0.2.2, the first view-3 version, and v0.2.3 each re-drafted the five back-issue inputs; the owner promoted v0.2.3 after reading the drafts and their claim checks. `scripts/digest_issue.py check --write-input` now writes the request's system prompt beside its user message, and the skill's claim-check reader lists brand-credited paraphrases and reused wording of unmarked excerpts for the owner. Golden request hashes for v0.2.2 and v0.2.3 are pinned in `tests/test_digest_views.py`, with a second fixture that has articles, so the excerpt marking reaches the pinned bytes.

### 2026-12-05: The sustainability-review skill (#313, D056)

`.claude/skills/sustainability-review/SKILL.md` runs one issue of the Sportswear Sustainability Review end to end and stops before the post PR: the previous issue's pack from `origin/main` (`scripts/digest_issue.py predecessor`), one pack build with the owner's go/no-go on it, the draft under the production digest prompt, a working copy beside the raw draft, and the claim check. `scripts/digest_issue.py check` (`src/digest/claims.py`) reports as findings (exit 1) links outside the pack, quotes that are not verbatim (whole words, in order) in an excerpt of the linked article stored under a brand that both the excerpt and the paragraph name, and any quote mark, URL or link syntax it cannot account for (it fails closed); a fresh read-only reader checks every other claim against the request input and reports to the owner; the owner checks every quoted excerpt against its category and brand, with `check --context` printing each flagged excerpt's passage in the article's stored text and the nearest mention of the brand. A failing quote is removed, and a paraphrase replaces it only after the owner confirms the company in the source article. Follow-ups: CI enforcement on committed digest posts (#335), marking brand-naming excerpts in the prompt view (proposed on #331).

### 2026-12-04: Digest post pack hashes checked against committed packs (#329, D055)

The frontmatter contract now checks digest posts together against the packs committed under `data/digest_packs/` (`_digest_series_problems` in `tests/test_posts_frontmatter.py`, run by the required `test` job). Each committed pack (`*.json` directly in the directory; `drafts/` is never read) must be a regular file (not a symlink) that parses as a JSON object with no duplicate keys, its body must be in canonical form (no float digits past `FLOAT_DIGITS`) and its `content_sha256` must equal `src.digest.pack.content_hash` recomputed from that body (formatting and key order are not checked), its window dates must be strict `YYYY-MM-DD` with `start <= end`, and its filename must be `<window.end>.json`. Each digest post's `digest_pack_sha256` and non-`none` `digest_previous_pack_sha256` must name a verified pack. The series is ordered by post `date` with its UTC offset: the first post says `none`, each later post names the previous post's pack, windows advance (a gap is allowed), and every committed pack is claimed by exactly one post. A pack that fails matches no post; if any digest post cannot be placed (an unparseable date, or two posts at one instant), the order-dependent checks are skipped for the whole series, and the run still fails. `check_pack` is not used, so a later schema change cannot fail published history. The live test is vacuous until #314 commits the first post and pack; a battery of synthetic packs and posts, each wrong in one way, checks the complaints.

### 2026-12-04: Digest trend window, minimum n and trend levels (#312 PR2, D054)

Back-issue packs settle the trend window (90 days) and minimum n (5), and digest prompt v0.2.1, now production, reports the trend window's current levels rather than changes since the previous issue: consecutive 90-day windows overlap by about 85%, so changes between issues were small: at most 2 items in a sentiment bucket, 3 in a row or category total, and 1.5 percentage points in the industry share. Evidence and decisions: `docs/ESG_DIGEST_SERIES.md` (decisions 4 and 5).

- **Views fixed by version:** a digest version's `config.json` `"view"` selects what its user template reads (absent = 1, unknown refused). View 1 (v0.1.0) is unchanged: the pack view and `trend_changes`. View 2 (v0.2.0, v0.2.1) sends `prompt_view_v2` (the trend table without `tallies`, `esg_share`, `esg_share_by_brand`, `below_min_n` or `rank_movement`) and `trend_levels_json`.
- **Trend levels:** `trend_levels` in `src/digest/changes.py` (pure) gives (brand, category) and category rows with at least `min_n` deduplicated brand items, the industry ESG share with its judged and labeled article counts, per-brand shares where labeled articles reach `share_min_labeled` (3, pinned in the version's `config.json`), and counts of what each gate left out.
- **Previous pack:** under view 2 it is checked as the series predecessor (`check_predecessor`) and only its window reaches the prompt; `digest_previous_pack_sha256` stays required on digest posts.
- **Defaults:** `DEFAULT_TREND_DAYS = (90,)`, `DEFAULT_MIN_N = 5` (`src/digest/pack.py`); a built pack's own arguments still govern.
- **Tests:** `tests/test_digest_views.py` pins v0.1.0's, v0.2.0's and v0.2.1's request sha256 on fixed packs (v0.1.0's taken on the code before this change), and covers levels gates, view selection and refusals.
- **Prompt v0.2.1 is production:** v0.2.0 with citation rules tightened after a claim check of the back-issue drafts (no counting of list entries, Bright spots cited with their source, nothing from outside the input, quotes and qualifiers kept). The owner promoted it after reading its drafts; v0.1.0 and v0.2.0 are superseded and still regenerate. v0.2.1's known gaps (rule 7's 14-day sentiment split is counted before dedup; rule 1's and line 5's wording; no rule for a null trend-window share) are fixed in v0.2.2 (#331), which blocks the first digest.
- **Methods footer** names the labeling prompt versions behind the trend window as well as the issue's window.

### 2026-12-04: Digest prompt v0.1.0 and the draft script (#312 PR1, D053)

`scripts/draft_digest.py` drafts one Sportswear Sustainability Review issue from its data pack under a versioned prompt in `prompts/digest/`.

- **Pinned request:** a digest prompt version's `config.json` pins the model, max_tokens and effort (v0.1.0: `claude-sonnet-5-5`, 16000, `medium`); the script has no override. `--max-cost` is required for a paid call and refused before it when the worst case exceeds it; `--dry-run` prints the request summary and bound and reports every refusal a real run would make. Exit codes: 1 refused before the call, 2 unusable reply, 3 API error, 4 the reply could not be written (its text is printed so it is kept); the footer and output directory are prepared before the call.
- **Numbers from code:** the prompt reads the pack's `prompt_view` (one trend table; dedup removed pairs, duplicate lists and row counts left out) and a trend-changes block from `src/digest/changes.py`. n is the per-(brand, category) trend tally and `min_n` the packs' own; `changed` rows reach it on both sides with a different count, `crossed_min_n` rows reach it on one side only. Both packs' windows and `prompt_versions` are carried, and `labels_may_differ` (the two sides' prompt-version lists differ, a proxy measured later in #328) lets a post say when relabeling may explain a change. A pack with another `schema_version` or a body that does not match its `content_sha256`, two packs with different `min_n`, or a previous window that does not end first are refused.
- **Regeneration:** the raw draft in gitignored `social/drafts/` records the version, model, both packs' paths and `content_sha256`, trend days, `min_n`, prompt hashes and the request's sha256. `--from-draft` rebuilds the request and refuses any mismatch, a prompt edited in place included. The methods footer is written by code from the pack. A truncated, refused or empty reply writes nothing.
- **Post contract:** a `digest` post carries `digest_prompt_version`, `digest_model`, `digest_trend_days`, `digest_pack_sha256` and `digest_previous_pack_sha256` (`none` for the first issue), required on digest posts only and stripped on publish (`DROP_FIELDS`); the version must be registered and the model the one it pins. Checking the pack hashes against committed packs is #329, before the first digest post.
- **Refactor:** `src/labeling/messages.py` holds the one Messages API request builder and reply reader, used by the labeler, the daily LLM analysis and the draft; their requests are unchanged.
- **Tests:** `tests/test_digest_changes.py`, `tests/test_draft_digest.py` (mocked client; v0.1.0's prompt hashes pinned), and digest cases in `tests/test_posts_frontmatter.py` and `tests/test_publish_to_pages.py`.
- **Next:** back-issues, the trend window and the minimum n are #312's second PR.

### 2026-12-03: The digest data pack (#311, D052)

`scripts/build_digest_pack.py` builds the JSON a Sportswear Sustainability Review issue states its numbers from; #312's prompt reads numbers from it and never counts rows.

- **Contents:** the window; the funnel (every status, `skipped` split judged/unjudged/unattributed by `derive_label_source`); labeled articles deduplicated with the scorecard's dedup, each with per-brand, per-category sentiment and its top excerpts by rerank score; distinct (article, brand, category) tallies; the ESG share; 90- and 60-day trend tables keyed by brand then category, each with its own `label_duplicates`, per-brand shares for brands with at least `--min-n` judged articles, and scorecard rank movement from stored 14-day snapshots (refused when a snapshot ranks two spellings of one brand); positive items, falling back to the longest trend window; provenance (arguments, query fields, row counts, prompt versions of LLM-written labels with a `spans_promotion` flag, and counts of rows a person wrote and of LLM rows with no recorded version). Dedup settings and removed pairs are in each `dedup` section.
- **Units (D052):** categories and sentiments come from the `brand_labels` columns of `labeled` articles only, so a stale label on another status is never counted. A brand with duplicate label rows (#201) counts once per category and is listed in `label_duplicates`; disagreeing sentiments count `conflicting`. Pack tallies therefore differ from the scorecard's per-row points wherever duplicates exist.
- **ESG share:** denominator `labeled` or `skipped` articles with a judgment whose content type is sportswear per `CONTENT_TYPE_RULES`; numerator the labeled ones among them; labeled articles outside it reported apart as `labeled_without_judgment` (no judgment row) and `labeled_judged_not_sportswear` (every judgment not sportswear); `null`, not 0, when nothing was judged.
- **Determinism:** the same database state, arguments and environment (embedding model and library versions, `DEDUP_*`, `NOVELTY_EMBEDDING_MODEL`) give the same bytes. Canonical JSON (sorted keys, rounded floats, every list built in a fixed order with ids breaking ties), no build time or builder commit in the hashed body, the loader in one repeatable-read read-only transaction, `--end` a complete UTC day (default yesterday; today or later refused; `--start` and `--days` are alternatives).
- **Storage:** a pack is published only when the post PR commits it as `data/digest_packs/<end>.json` on `main`; drafts and back-issues go to the gitignored `data/digest_packs/drafts/`, the CLI's default, and an existing file is not overwritten without `--force`.
- **Refactor:** `deduplicate_articles` and `get_article_labels` moved to `src/scorecard/dedup.py`, re-exported by `scripts/export_website_feed.py`, with an optional `embed` and `removed_pairs`; behavior unchanged.
- **Tests:** `tests/test_digest_pack.py`, a unit tier on plain records with an injected embedder and a `RUN_DB_TESTS` tier on fixture rows.

### 2026-12-03: `pages-sync` keeps no persisted credential, and a dry run cannot cancel a publish (#318, D051)

Hardening deferred from #317's review, landed before the first post (#314). The publisher's logic is unchanged; the workflow now differs from `claude-code-loop`'s, and a re-port must keep these changes.

- **Credentials:** every checkout in the four ported workflows sets `persist-credentials: false`. The Pages PAT authenticates the clone, then the Publish step copies it into an unexported shell variable and unsets it, so neither the publisher nor any other child process inherits it. That guards against accidents, not hostile code: a same-user process in the step can still read the shell's starting environment from `/proc/<pid>/environ`; the boundary against hostile code is that only reviewed `main` runs in the `pages-sync` environment. After the dry-run exit it builds the auth header (`base64 -w0`, masked) and passes it, as `GIT_CONFIG_*` environment on one command, to `git push` and the reconcile `git fetch` only. Nothing is written to git config.
- **Concurrency:** the group is `pages-sync-publish` for a run that can publish (on `main`, not a dry-run dispatch) and `pages-sync-dry-run` otherwise, so neither a dry run nor a refused dispatch from another ref can replace a pending real publish. Accepted gap: Actions compares refs ignoring case, so a branch named `Main` would land in the publish group. A re-run of an old failed publish keeps its original commit and can still replace a pending newer one; `posts/README.md` says to dispatch from `main` instead, and a guard is #320.
- **Action majors:** checkout and setup-python v6, as the rest of the repo; setup-node v7, as the Pages site uses (no other workflow here uses setup-node), on Node 22, a supported LTS (Node 20 is past end of life).
- **Tests (`tests/test_pages_sync_guard.py`):** the concurrency expression pinned and evaluated for each trigger; no checkout persisting a credential; the secret named only by the preflight, the Pages checkout and the Publish step; the token's copy and unset; nothing exported in Publish; `git_remote` called only with `push` and `fetch`; the header masked before its first `git_remote` call; every `actions/*` `uses` value in `.github/workflows/`, read from the parsed YAML, on one major per action, failing on any whose major it cannot read; and the Publish script run against a local bare remote with its first push rejected, checking that only `push` and `fetch` received the header and no other child saw the token or its encoding, that it decodes to the token, that nothing reached git config, and that the token never reached the output. The dry-run ordering test now also requires the credential to be built after the dry-run exit.
- **Docs:** `posts/README.md`'s credential paragraph states the new behavior and adds the re-run note.

### 2026-12-02: Publishing machinery for the Sportswear Sustainability Review (#310, D050)

Ported from `claude-code-loop` with its logic unchanged, so a post merged to `posts/` reaches the Pages site's `_posts/` with its OG card, as the three sibling series' posts do. No post ships in this change: `pages-sync` stays inert until a dated post exists.

- **Tooling (`tooling/`, stdlib-only except the card renderer, which declares Pillow in a PEP-723 header):** `publish-to-pages.py` (frontmatter transform, OG-card copy, and the shared-namespace guard that refuses to overwrite a target another publisher's sync wrote), `check-og-cards.py`, `check-humanizer-pass.py`, `attestation.py`, `render-og-card.py` with its template and example brief. The sync commit subject and author are byte-identical to the siblings', since their guards parse them.
- **Workflows:** `pages-sync.yml` (publishes from `main`; a run from another ref must be a dry run), `og-card-guard.yml`, `humanizer-guard.yml`, `prettier.yml` (pinned to the site's Prettier 3.9.10 and plugin-liquid 1.11.4).
- **Frontmatter contract:** loop's closed, all-required field set without `claude_code_version_verified`; category exactly `["sportswear-sustainability-review"]`; one kind tag, `launch` or `digest`.
- **Tests:** loop's publisher, guard and contract tests, collected by pytest; `tests/test_pages_sync_guard.py` (the guard's bash under `bash -e`, the guard's and Publish step's identical `DRY_RUN` expressions, pushes on `main` only, the guard first and unconditional) and `tests/test_publish_dry_run.py` (the `detect` step and the gate on every later step on an empty `posts/`, the publisher's `--dry-run` CLI on a fixture post). PyYAML joins the `dev` extra.
- **Licenses and disclosure:** root `LICENSE` (MIT, excluding `posts/`), `LICENSE-prose.md` (CC BY 4.0 for `posts/`), both stating that third-party article text and excerpts are licensed by neither; `AI-DISCLOSURE.md`.
- **Docs:** `posts/README.md` (spec and owner setup); `docs/ESG_DIGEST_SERIES.md` updated for the 2026-12-01 decisions (title and slug, the `sustainability-review` skill name, build order linked to #310 to #314, decision 1 met, `trends` a topic tag).
- **Not in this change:** the feed export's push has no retry, and a rejected push can leave its worktree unable to fast-forward (#316). Workflow hardening (persisted credentials, action majors, dry-run concurrency) is #318, which blocks the first post; publisher hardening goes upstream as claude-code-loop#432.

### 2026-11-30: Candidate prompt v1.15.0 states #289's rulings and #282's whole-article criterion, and fails its eval (#290, D049)

`prompts/labeling/v1.15.0/` is v1.14.0 with the owner's rulings from #289's spot-check and #282's whole-article sale-listing criterion stated in the system prompt, with #300's sale corrections as cases; the user prompt and reply schema are unchanged. Sale, deal and shopping pieces are judged on the whole article (v1.14.0's one-sentence threshold and its sale-listing genre prior are withdrawn); a released special or commemorative edition is `product` with a line each; licensed team merch is `retail_only`; a reported results story with a breakdown and the company's reasons is `financial`, while results or guidance on their own and a preview that only asks a question are `mention_only`; a product named in passing, and an event named after its title sponsor unless the story is about the brand's role in it, are `mention_only`. Production stays v1.14.0.

- **Cases:** `prompts/labeling/eval_cases/owner_rulings_289.json`, every case owner-ruled and repeated five times, #289's short-skip review rows included; `RULING_FAMILIES` adds D049's corrections (falsifier for v1.15.0 against v1.14.0) and guards. `aa37cad0`, `0956d655`, `05b0ed9e`, `8b0719e4`, `afe77d4c`, `14ff9195` and `817009ec` are read, not barred.
- **Roll-up:** a family can carry a per-case bar (`min_passed_replies`; 4 for D049's): every case is listed with its `answered` and `passed_replies` and whether it met the bar, missed it, or is read, not counted (fewer than four answered replies), and the falsifier verdict is given from the bar's rate. The every-reply rate and D040's and D046's families are unchanged. `94a563b7` rules no categories in both case files.
- **Eval (D049 §6):** run from `5dc6619` (report `v1.14.0_vs_v1.15.0_20261201T030544Z`). v1.15.0 does not meet D049's bar: 10 of 20 correction cases meet the per-case bar (v1.14.0: 8), and one reply stopped at `max_tokens`. Passing mentions, sponsor-named events, the results story with depth and the D049 guards improved; the short results items stayed `financial`, and the whole-article wording moved some sale pieces ruled `product` toward `retail_only`. The owner kept v1.15.0 as the evaluated record, its hashes pinned; it is not promoted and production stays v1.14.0.

### 2026-11-30: The sale-listing boundary is judged on the whole article (#282)

The owner ruled #282's question (record on #282): whether a sale, deal or shopping piece is `product` or `retail_only` is judged on the whole article. A sentence-level test can't separate the ruled cases. It is `product` when describing or evaluating the brand's products is a substantial part of the piece (named items or a category), or when it presents a distinct release (special, commemorative, seasonal or collaboration edition). It is `retail_only` when the piece mainly gives where to buy and prices, with stock features or general brand praise; ordinary licensed team merch is `retail_only`. The next prompt version states it (#290).

- **`cf7846a7` re-ruled `skipped` → `false_positive`:** a Patagonia sale guide whose only product content is general durability and repairability praise. Its `HUMAN_RULINGS` entry changes; the owner applies it with `fix_label.py update --manual` after a backup.
- **`0956d655` stays `product`**, at the edge: category build details (insulated mid-layers, waterproof breathable shells). It is likely to stay hard to classify.

### 2026-11-30: The owner's review of #300's relabel (#300)

`HUMAN_RULINGS` adds 41 rulings (record on #300): every row the relabel changed (26) and a seeded sample (seed 300) of 15 of the 86 that stayed `skipped`. #300's gate is met: every changed row is human-ruled before any relabel under a later prompt.

- **Agreements:** 0 of 15 wrong.
- **Changed rows:** 7 of 26 corrected.
  - **5 sale pieces → `skipped` (product).** Each describes how the products are built: Skechers, Athleta, Timberland, New Balance, Vuori. v1.14.0 decides this boundary inconsistently: two tomsguide roundups with the same format and depth of build detail were typed `product` and `retail_only` (#282, #290).
  - **`7985c231` → `skipped`:** the brand's popularity is the story's subject, so it is not `mention_only`.
  - **`500cc028` → `skipped`:** a paid casting call is not Social; its LLM label is deleted.
- **Confirmed:** the ASICS Invitational rows are `false_positive`, an event named after its sponsor (#290 ruling 3). This reverses their 2026-01-11 correction.

Applied with `fix_label.py update --manual` after the backup `esg_news_20261129_221853`.

### 2026-11-30: Relabel the early free-text skip corrections (#300)

`scripts/backfill_relabel.py --mode 300-relabel` relabels the unattributed skips `293-relabel` leaves out: the free-text corrections from the early review sessions (112, written 2025-12-28 to 2026-02-19, one with no `skipped_at`), which were held to the earliest labeling prompts (`relabel_300_arm`). Human rulings are left out, and a later write, a reply-form reason or a judgment is a possible hand move. `unattributed_skip_reason` is the candidate test the two modes share, and they split the unattributed skips. Dry-run worst case $0.75. The owner reviews the rows whose verdict disagrees with `skipped`.

#293's run (2026-11-30): 396 rows under v1.14.0, no failures, $0.90; 62 moved to `false_positive`, 10 to `labeled`, 324 stayed `skipped`. The seeded spot-check sample of the 62 is on #293.

### 2026-11-30: The owner's spot-check of #293's relabel (#293)

`HUMAN_RULINGS` adds 20 rulings (record on #293). They come from a seeded sample (seed 293) of the 62 rows the relabel moved `skipped` → `false_positive`, stratified by arm (8 of 24 no-reason, 12 of 38 reclassified), plus one of the 10 rows moved to `labeled`:

- **17 confirmed** `false_positive`.
- **`589c9967` corrected to `skipped`:** a Hoka sale piece that describes the shoe's build (D046 R1, #290 ruling 5, the #282 boundary).
- **`98183e96` ruled `labeled`, Environmental +1:** a Decathlon bike trade-in that feeds its Second Life resale scheme, in a deals blog. Policy: an ESG initiative reported in substance is labeled, whatever the article's genre or the brand's commercial motive. The test is the depth of the reporting, not its share of the article. A point for #290.
- **`2d5ff799` (scraped text unlike its title) ruled `unlabelable`** and left out, since no export reads that status.

The sample is 1 wrong of 19 judgeable rows. Applied with `fix_label.py update --manual` after the backup `esg_news_20261129_214715`.

### 2026-11-29: Relabel the old-era unattributed skips (#293)

`scripts/backfill_relabel.py --mode 293-relabel` relabels `skipped` rows whose stored reason no pipeline writes and that no relabel has judged, under the production prompt, with its own run tag, `--max-cost` spend and `--report` (`relabel_293_arm` in `src/data_collection/provenance.py`).

- **Selected:** rows skipped before 2026-02-01 (`OLD_ERA_END`) with no reason (`relabel_293_no_reason`, 209 on 2026-11-29) or with the 2026-01-11 batch reclassification's reason (`relabel_293_reclassified`, 187), and no `brand_judgments` row.
- **Left out:** human rulings (10); as possible hand moves (113), the free-text corrections (which may be human rulings; the owner decides whether they join `HUMAN_RULINGS`), a no-reason skip written from 2026-02-01 on (one, 2026-09-12), and a row with a judgment. The dry run lists them by reason.
- **The pass ends without a bound:** a reply writes a pipeline reason or another status, which takes the row out; a transient failure keeps the row in. A reply that is not `labeled` deletes the old pipeline's labels (185 of the no-reason rows carry them).
- Dry-run worst case $2.62 for 396 rows. The owner runs it; a seeded spot-check of the relabeled rows follows, before they reach a retrain.

### 2026-11-29: An FP skip reason's `<` is always true (#210)

`_fp_skip_reason` (`src/labeling/pipeline.py`) printed the probability to 3 decimals and the threshold unrounded, so a probability just below the threshold could round to or past it (`probability 0.530 < threshold 0.53` for p = 0.52989...). The probability is still printed to 3 decimals unless that makes the printed comparison false; then it is printed unrounded (`repr`, which keeps the order of floats). A non-finite probability or threshold is printed with no comparison (`probability nan, threshold 0.49`). The skip decision is unchanged, and rows already written keep their wording.

### 2026-11-28: #154 PR2's retrain, not promoted

- **The keyword-sweep negatives are human rulings.** All 8 `rule` rows (`cleanup_false_positives.py`'s sweep: the animal, the Ford Puma, Puma Exploration, the Patagonia region) were ruled `false_positive` by the owner after the first retrain failed the Puma gate with 3 animal-puma negatives in its data. They are in `HUMAN_RULINGS`, applied with `fix_label.py update --manual` after the backup `esg_news_20261128_021134`.
- **Promotion-gate holdouts.** `FP_EVAL_HOLDOUTS` (`src/data_collection/provenance.py`) names the articles a promotion gate scores; the FP export leaves them out before any other test, whatever their source or flags, and prints the count per gate. Today: #154's three wildlife-puma articles, which until now stayed out only because they were classifier-only negatives, so `--include-classifier-labels` would have trained on them.
- **The export** (`data/fp_training_data.jsonl`) has 4,951 records (3,587 positive, 1,364 negative): the 8 rulings and 10 rows labeled since 2026-11-26.
- **The retrain is not promoted.** fp1–fp3 were re-run headless on it (fp2's RandomForest now runs with `n_jobs=1` inside its grid search, which parallelizes, instead of nesting a second pool). The candidate passes the Puma gate, with test F2 0.971, recall 0.989 and precision 0.906 (0.905 at its 99%-recall threshold), and is no better than v2.4.0's model; `models/` keeps v2.4.0's bytes (`docs/MLOPS.md`). Its false positives and the bar for a promotion are #295.
- **The FP classifier's precision is left where it is (#295, D048).** Its false positives at 99% recall are finance pieces, incidental brand mentions and sale listings, articles whose label depends on the brand's role, which TF-IDF/LSA features do not represent. A learning curve gives about 1 point of precision per doubling of the data, and length and brand-mention features do not move precision at 99% recall. The LLM downstream catches what the classifier passes, so no further work goes into it. Findings: `docs/MLOPS.md`, D048.

### 2026-11-26: #154 PR2's training data

- **The training data file.** `data/fp_training_data.jsonl`, the path the notebooks and scripts read, now holds #154 PR2's export: 4,933 records (3,579 positive, 1,354 negative). v2.4.0's training data is kept as `data/fp_training_data_v2_4_0_ref.jsonl` (with a `.gitignore` exception): 1,634 records from `51edccb`, the last version of the file before v2.4.0 was created. The file it replaced (2,318 records, `55c3b87`) trained no registered model. See `docs/MLOPS.md`.
- **`model_training`'s export step moves the file it exported onto the standard file.** It used to copy the newest `data/<dataset>_*.jsonl`, a pattern the committed reference file, the standard file itself and the FP census files also match. It now exports to a temporary file in `<project_root>/data/` (absolute, so the agent's own working directory does not matter; removed first, so an earlier attempt's partial file cannot stand in) and moves it onto the standard file with `os.replace`, which is atomic and leaves no copy behind. A failed export, or one that exits 0 without writing a file (no records), returns `StepFailure`, so the run is `FAILED`; `notify_and_pause` then reports nothing as ready and does not pause for the notebooks.
- **Skips with a not-sportswear reason stay in the export.** A rule leaving out `skipped` rows whose stored reason is a reply's not-sportswear judgment was withdrawn in review: `fix_label.py update --status skipped` without `--manual` keeps that reason, so the rule would drop human corrections. The 10 such rows, all moved by hand in 2026-02 and 2026-04, were ruled one by one on #154 under D046 and added to `HUMAN_RULINGS` (applied with `fix_label.py update --manual` after the backup `esg_news_20261126_022222`): 7 stay `skipped` (analysis that judges the brand, a product review), 3 move to `false_positive` (a price move with no reason, a data-only earnings preview, a dividend template).
- The `unattributed` positives are kept. Relabeling the ~400 with no reason or the batch reclassification reason is #293.

### 2026-11-25: The FP export leaves out #289's FM stratum (#154 PR2)

`scripts/export_training_data.py --dataset fp` now leaves out the unreviewed rows of a relabel stratum whose spot-check measured an error rate in the exclude band. One stratum is listed (`EXCLUDED_STRATA` in `src/data_collection/provenance.py`): the rows #248's targeted relabel moved from `false_positive` to `skipped` (#289: 4 of 25 sampled rows wrong). On 2026-11-25 that is 152 rows.

- **Membership is derived, not stored.** The stratum is the pass #289 measured: the `248-relabel` runs that started before 2026-11-23 (56 runs on 2026-11-22), so a later invocation of the mode adds no row. A row is in it while it holds that pass's verdict: the pass recorded `false_positive` as its prior status (first record, `provenance.first_prior`, which the backfill report and `tried_reasons` now share), it is `skipped` now at the reason a judged reply writes, and its `brand_judgments` rows come from the pass's runs alone. A status move, a hand move, or a later run's judgment (#290's prompt, for instance) takes it out, and it is then exported as any other row.
- **Human rulings win.** The 25 reviewed rows are in `HUMAN_RULINGS` and are kept, with `label_source: human`.
- **The exclusion is beside `label_source`, not a source.** The LLM decided these rows, so their source stays `llm`. A row a source exclusion already leaves out (`unjudged`, say) is counted there only.
- The export prints `Excluded spot-checked relabel strata` with a count per stratum and its record. `--include-spot-check-strata` keeps them, each with a `spot_check_stratum` field.

### 2026-11-23: The owner's spot-check of #248's targeted relabel (#289)

The owner reviewed a seeded sample of the 1,389 rows #248 relabeled under v1.14.0, stratified by arm and by whether the row's status moved (100 rows). Claude wrote a verdict on every card before the owner ruled. The decision rule was fixed before the strata after SM were reviewed: #232's bands as rates, judged per stratum.

| Stratum | Errors | Outcome for #154 PR2 |
|---|---|---|
| SM `skipped` → `false_positive` | 1/17 (census) | Trains, with its correction |
| FM `false_positive` → `skipped` | 4/25 | Excluded: the 152 unreviewed rows are left out |
| FK kept `false_positive` | 1/25 | Trains as is |
| SK kept `skipped` | 2/33 | Review band |

The SK follow-up covered every SK row not sampled whose text is under 1,500 characters. Under 1,000 characters, 6 of 16 were wrong; at 1,000–1,500, 0 of 11. The remaining 305 SK rows train as is.

All 127 rulings, confirmations included, were applied with `fix_label.py update --manual` after backups, and they are now in `HUMAN_RULINGS`. The policy points are #290. The eval's two new labels (`05b0ed9e`, `8b0719e4`) contradict the owner's #249 rulings and join #290 as guard cases. The Allbirds read moves to #282.

### 2026-11-22: #248's targeted relabel ran; the owner ruled the rows it moved to labeled (#248)

`backfill_relabel.py --mode 248-relabel` relabeled all 1,389 candidates under v1.14.0 (56 runs, no
failed calls, $3.20 tagged spend), after a backup. Of the 999 `false_positive` rows, 177 moved to
`skipped` (100 of the 280 typed `retail_only`) and 7 to `labeled`; of the 390 `financial` skips,
17 moved to `false_positive` and 8 to `labeled`. The owner read the 15 now `labeled` and ruled 6
(record on #248): two template or supplier pieces are `false_positive` (`mention_only`), three are
`skipped` with no category (a one-item headline list kept out of the FP negatives on purpose), and
one keeps its Social 0 label. They were written with `fix_label.py update --manual` after a backup,
their LLM brand labels deleted on the five negatives, and added to `HUMAN_RULINGS`. The other 9 keep
their LLM labels. A seeded spot-check of the changed rows follows, before #154 PR2. The relabel
also surfaced #287: On Running's pattern matches the phrase "on running".

### 2026-11-21: A brand named only in a site's cookie notice does not count as named (#273)

reebok.com store pages were stored as `success` with the site's cookie and privacy notice as their
whole text. The notice names the brand, so #227's brand check passed them and the labeler judged a
cookie notice. The brand test is now `brand_match.brands_in_article_text` (D047): the brand
patterns over the text without its cookie-notice paragraphs. A paragraph is part of a notice when it
contains "cookie" and one of `CONSENT_NOTICE_MARKERS` (phrases in which a site states its own cookie
use: "we use cookies", "this website uses cookies", "this site uses cookies", "accept all
cookies"), ignoring case; paragraphs are split on blank lines. The markers are narrow on purpose: a
news paragraph about cookie tracking read as a notice would be dropped, and its article with it when
no other paragraph names the brand, while a missed notice costs one LLM call. A news paragraph
quoting a site's banner verbatim is still dropped. The scraper and
`provenance.select_no_brand_content` use it, so such a scrape is stored as #227 stores a no-brand
scrape (`scrape_status='skipped'`, `SCRAPE_NO_BRAND_ERROR`, `unlabelable`, content kept), and
`scripts/triage_no_brand_content.py` moves the stored rows like it, with #227's exclusions and
manifest. Pages are not blocked at collection.

The owner runs `triage_no_brand_content.py --dry-run`, then the move after a backup, before #154
PR2 and before `fp_census.py --queue --force`.

### 2026-11-21: Prompt v1.14.0 is production; a targeted relabel of the rows it decides differently (#248)

The owner accepted v1.14.0's eval against v1.13.0 as meeting D046's bar, with the reads in D046 §6
(report `v1.13.0_vs_v1.14.0_20261121T063814Z`, commit `633cf65`, and a 5-repeat check of its
misses). The registry's production moves to v1.14.0 and v1.13.0 is superseded. The evaluated hashes
(`817934a576fe` / `f9e786d07439`, schema `96064689a1f3`) are pinned in
`tests/test_prompt_v1_14_0.py`, so a change to v1.14.0's files fails until a new eval runs.

`scripts/backfill_relabel.py --mode 248-relabel` (D046 §5) relabels, of the rows
`--mode 245-relabel` would select, `false_positive` rows with a `retail_only` or `mention_only`
judgment, then `skipped` rows with a `financial` judgment and no `business` or `product` one. Human
rulings, human labels and possible hand moves stay out (`relabel_248_arm` takes `relabel_arm`'s
decision for a targeted row). A row already judged under the production version (by this pass or by
the daily run), or outside the two classes, is not a candidate and is not counted as left out, so
the dry run's counts are the targeted rows not yet judged under v1.14.0, and the pass ends when it
selects none. Runs are tagged `248-relabel`, with their own `--max-cost`
spend and `--report`. Each batch's run config records the content types each row had
(`prior_content_types`); the report breaks transitions down by them and lists every relabeled row
whose status is now `labeled`, since a pipeline `labeled` write stores brand labels the scorecard
and the feed read.

- Rows labeled for a severance line (R6) are not in the cohort; their labels stay until a relabel
  of `labeled` rows.
- The daily LLM analysis (D042) is given v1.14.0's instructions, so until rows judged under v1.13.0
  leave its window it can flag them where the two versions differ.
- `--mode 245-relabel` would now select every LLM-decided row without a v1.14.0 judgment; making it
  refuse is #283.

### 2026-11-20: Candidate prompt v1.14.0 states the owner's rulings from #232's spot-check (#248)

The owner's spot-check of the #245 relabel (#232) found `false_positive` rows wrong in two classes
v1.13.0 decides, and #248 found template stock and filing pages typed `financial`. Candidate
v1.14.0 (D046) changes only the system prompt:

- a sale or deal piece that describes the product is `product`, even when its genre is a deal
  listing; otherwise v1.13.0's Product-article wording stands, since no sentence-level wording
  separated a fit or comfort line from a listing's attributes on the ruled cases (D046);
- the brand's own marketing campaign, a story whose subject is its own sponsorship or an
  athlete's deal with it, or sourced demand data about it is `business` with no category; the "ESG content decides first" sentence on marketing
  activations no longer overrides that;
- `financial` needs a judgment or analysis about the brand, however brief and even in a list of
  companies or a market wrap; a price move or results against consensus alone, a filing notice, a
  short summary of reported figures, or a preview or options page that only fills in data is
  `mention_only`, and so is a rating or price-target change with no reason given. The market-wrap
  bullet that made a one-line reason `mention_only` is rewritten, and the `financial` heading no
  longer requires the brand to be the article's subject;
- a line of employee severance costs in reported results is not job cuts (narrows D040 ruling 1).

The cases are in `prompts/labeling/eval_cases/owner_rulings_232.json`, every one an owner ruling,
split into corrections (rows v1.13.0 got wrong) and guards (rows it got right). The sale-listing
boundary rows `aa37cad0` (in that file, outside every roll-up family) and `94a563b7` (in
`product_and_stability.json`) are read, not barred: neither counts as a new miss; #238's two R3
futures wraps in `product_and_stability.json` join the corrections. `57acb8be` (#249's Digital +1
row) is a case outside the roll-up, read rather than barred, since no v1.14.0 text addresses it
(#280). The comparison report's
owner-ruling roll-up is now per family (`RULING_FAMILIES` in `src/evaluation/comparator.py`),
each with the falsifier pair its decision fixed: D040's rulings, D046's corrections and D046's
guards (no falsifier; a computed list of new misses is #281). A family whose falsifier applies to
the pair is shown even with no case. Production stays v1.13.0 until the eval meets D046's bar; promotion and a
targeted relabel are #248's second PR.

### 2026-11-20: Eval cases and human rulings are checked against each other both ways (#275)

The check that compared eval cases with `HUMAN_RULINGS` read only `product_and_stability.json`, only
ids already in `HUMAN_RULINGS`, and only one direction, so a not-sportswear case on an article ruled
`skipped`, or an owner ruling recorded in a case note but never added to `HUMAN_RULINGS`, passed. A
case now declares `owner_ruled` (D045): `true` when its expectation is the owner's ruling, which must
be in `HUMAN_RULINGS` at the status the expectation maps to; `false` for a ruled multi-brand article
whose named brand's expectation is not the article's ruling; and a case on a ruled article must say
which. `case_ruling_disagreements` in `scripts/compare_prompts.py` decides it; the test suite runs it
over every case file, and `compare_prompts.py` refuses a paid run on a disagreement (a dry run warns).
Every case in `owner_rulings_192.json` is declared, and in `product_and_stability.json` every case
on a ruled article. The product cases whose notes recorded an owner ruling from #118 and #215 are
added to `HUMAN_RULINGS` at their stored status, which their expectation maps to; two whose notes
recorded a no-category correction but no sportswear ruling (`22a41460`, `3c8017cb`) and one that
recorded a sportswear ruling but no category ruling (`cfe9e317`) were ruled by the owner on #275,
sportswear with no ESG category, and their cases carry it. A case declaring `false` on an
article with fewer than two brands is refused when the comparison builds it. After a backup, the
owner stores the human marker on the added rulings with `fix_label.py update --manual` and deletes
the non-human brand labels left on the `skipped` ones (`delete_llm_brand_labels`), as #238 did.

### 2026-11-20: A paid prompt eval refuses untracked prompt and case files (#239)

`scripts/compare_prompts.py` refused a paid run only when tracked files differed from the commit,
so a new candidate prompt directory or case file, untracked until added, passed, and the report
recorded a commit that did not hold what ran. `git_state()` now also counts a file under
`prompts/labeling/` that git does not track (ignored files included) and a `--case-file` that git
does not track (untracked, ignored, or outside the repository) as uncommitted, and the refusal names
them. Case files are matched literally, so a name with `[` or `*` is not read as a pattern. A
tracked file flagged `skip-worktree` or `assume-unchanged` is not checked; the prompt and case-file
hashes still record what ran. A paid run is also refused when git cannot
report the tree's state or name the commit; a dry run warns and goes on. The prompt directory is
named from the repository root (`:/prompts/labeling`) and case files by absolute path, because the
script runs git from `scripts/`, where a relative pathspec matches nothing.

### 2026-11-18: Eval-case articles agree with their stored labels (#238)

A read-only check of every article in `prompts/labeling/eval_cases/` against its stored status
found seven whose case expectation and stored status disagreed. #238 also named `19832789`, whose
stored status the #245 relabel had since brought into line but whose case had not been. The owner
ruled all eight (record on #238), under #215's Product rulings, #230 ruling 1 and the policy rulings
recorded on #248:

- **Stored `false_positive`, ruled sportswear with no ESG category:** three sale pieces that
  describe the product (`442282ca`, `bcc52f23` Skechers; `6ec5fd75` Brooks). Their cases already
  expected sportswear.
- **Case expected "not sportswear", ruled sportswear with no ESG category:** the Timberland gift
  guide (`eb5aa27c`, it describes the boots' build), Lululemon's "We Made Too Much" piece
  (`02ffd32e`, its growth plan and inventory strategy are business; moved from `product_false` to
  `no_category`), and two Zerohedge futures wraps whose analysis of the brand makes them `financial`
  (`a7eeaa13` for Nike, `b8891fbc` for Adidas). The case expectations change; the stored `skipped`
  status stays.
- **`19832789`** (Nike's planned 2027 layoffs) is Social −1 only, as `a70e6272`'s and `fbefe459`'s
  job cuts are (#230 ruling 1). The #245 relabel had already labeled it so; its label is now the
  owner's, in `fbefe459`'s shape, with its exact-quote evidence kept. Its case leaves
  `financial_gray` for `partial_categories` and `ruling_1` and expects `social` at −1.

All eight are in `HUMAN_RULINGS` and stored with `fix_label.py update --manual` after a backup.
The Haiku 4.5 Governance −1 brand labels left on the two futures wraps are deleted
(`delete_llm_brand_labels`), since neither article is `labeled`. `tests/test_compare_prompts.py`
pins the changed verdicts, `19832789`'s categories, the ruled sentiments
(`test_expected_sentiments_are_pinned`), the moved cases' strata, the eight rulings in
`HUMAN_RULINGS` (`test_human_rulings_hold_the_238_rulings`), and that `product_true` and
`product_false` cases expect the verdict their stratum names (`test_product_strata_name_their_verdict`).
The general case-against-ruling check is #275.

### 2026-11-18: The relabeled cohorts' spot-check is recorded as human rulings (#232)

The owner reviewed a seeded random 50 of the `false_positive` rows and 50 of the judged `skipped`
rows that the #245 relabel wrote and #154 PR2's default FP export reads (`HUMAN_RULINGS` ids left
out). The population, seed and sampled ids were posted on #232 before any ruling, with the decision
rule; the error rates, their intervals and the decision for #154 PR2 are on #232.

**`HUMAN_RULINGS` adds 99 rulings.** Seven `false_positive` rows are corrected to `skipped`: three
sale pieces that describe the product, and four articles about the brand's own marketing,
sponsorship or consumer demand. The other 92 confirm their stored status. Every listed ruling went
through `fix_label.py update` (`--manual`, so the stored reason is the status's human marker)
after a backup. One row, whose stored text is a site's cookie notice, was ruled `unlabelable`
(set with `--clear-reason`) and is left out of the list, since no export reads that status (#273).
A test now fails on a duplicate key in the `HUMAN_RULINGS` literal, which Python would otherwise
collapse silently (`test_rulings_literal_has_no_duplicate_keys`).

The owner's policy rulings from the review are posted on #248 for the next prompt version.

### 2026-11-09: A scrape whose text names none of its brands is skipped (#227, D044)

The scraper already checked that scraped content names one of the brands collection extracted for
the article (from its title, and for NewsData also its description and content field), but only
warned, so the article was stored as `success` and labeled with content that does not name the
brand. Such a scrape is now stored with `scrape_status='skipped'`, `scrape_error='No expected brand
in scraped content'` (`SCRAPE_NO_BRAND_ERROR`), `labeling_status='unlabelable'`, and its content,
and is not re-scraped. The brand patterns moved to `src/data_collection/brand_match.py`, with a
curly apostrophe for Arc'teryx, Unicode hyphens for Li-Ning and K-Swiss, "On Holding" for On
Running, and `361°` matched before a space. `tests/test_brand_match.py` checks them against the
collection-time extractors for every brand in `BRANDS`.

`scripts/triage_no_brand_content.py` moves stored rows like it to the same state and deletes their
brand labels. Before committing it writes `data/no_brand_triage_<UTC>.jsonl`, refusing an existing
path, with each moved row's prior status, reason and scrape fields and the number of labels
deleted; the labels themselves are restored only from the backup. Human rulings, human labels,
possible hand moves, eval-case articles and other statuses are left out and counted by reason;
possible hand moves and eval-case articles are listed by id. `--dry-run` writes nothing. The owner
runs it on the production database, after a backup, before #154 PR2's retrain. Multi-brand articles
that name only some of their brands are #270; title duplicates of a moved article are #272.

### 2026-11-09: The required `test` check runs the database tier (#258, D043)

`.github/workflows/ci.yml`'s `test` job runs pytest with `RUN_DB_TESTS=1` against a
`pgvector/pgvector:pg16` service (the `docker-compose.yml` image) on port 5432 with no `esg_news`
database; the database tests reach it through `TEST_DATABASE_URL`. The workflow sets no
`DATABASE_URL`, and the code's defaults for it name `localhost:5434/esg_news`, which the runner does
not serve. The pytest step fails if `DATABASE_URL` is set in its environment, and a step after it
fails the job if `junit.xml` is missing or empty, or contains the skip reason the database tests
give when `RUN_DB_TESTS` is not `1`. That step does not catch database tests deselected, ignored or
skipped with other wording (#269). The tier checks the schema `create_all` builds, not the
migrations.

`ScorecardSnapshot.period_start` and `period_end` were `DateTime` in the model and `DATE` in
`migrations/006_scorecard_history.sql`, so the type a database got depended on which created the
table. They are now `Date`, and `test_get_latest_snapshot` asserts both after a round trip.
`create_all` does not alter an existing table, so a table it built while they were `DateTime` keeps
`timestamp` columns, and an ORM read of them there returns a `datetime`; the production table has
`timestamp` columns, and #267 converts them with a migration.

### 2026-11-09: Scorecard DB tests no longer depend on the calendar (#259)

`tests/test_scorecard_database.py` dated its snapshots in February 2026, while
`get_brand_score_history`, `get_medal_history` and `get_deduplication_stats` keep only snapshots
whose `period_end` is within `days` of today (UTC), so with `RUN_DB_TESTS=1` those three tests failed
once the calendar moved past the window. The fixture's period now ends 2 days ago, and the dates the
windowed tests save and compare against are computed from today's UTC date, the clock the queries
use. Each of the three tests also saves a snapshot ending 5 days before its window, with other
values, and keeps its assertions, so it fails if the cutoff filter is removed or inverted. No change
to `src/scorecard/`. Unblocks #258 (the DB tier in CI).

### 2026-11-08: A second opinion on the FP negatives only the classifier decided (#155 PR1)

`scripts/fp_census.py` sends each `fp_classifier` row of the FP export (#154, D030) with sufficient
content to the labeler, under the production prompt, and appends what the reply decides to
`data/fp_census_<model>.jsonl` (gitignored, `data/fp_census_*`); it reads the database and writes
nothing to it. The default model is `claude-sonnet-5-5` at effort `medium`, a model other than the
production labeler's, and `LABELING_MODELS` gains its spec. A parsed reply's verdict is `positive`,
`negative` or `unjudged` as `dispose_reply` decides it; a call with no usable reply is `failed`, and
a refusal is recorded as failed, with no fallback model. A run needs a positive `--max-cost`, counted
over every record in the file, and stops at it, after a call that cost more than its worst case, and
after 3 failed calls in a row; a re-run calls again only an article whose last call got no reply.
`--queue` checks the records against the live cohort (`--partial` to queue an incomplete census),
summarizes disagreement by probability band, month and the owner-attested cutoff, and writes the
review queue (disagreements, rows with no verdict, a uniform sample of agreements per band, a
pre-cutoff census or sample, each section nearest its own threshold first) and its design file
(`src/evaluation/fp_census.py`); an existing queue is replaced only with `--force`. The review is
#155 PR2; caching the labeling prompt is #262, and counting timed-out calls in spend is #264.

### 2026-11-08: Agent processes no longer build the labeling settings at import (#211)

`src/labeling/__init__.py` reads its package attributes (`LabelingPipeline`, `labeling_settings`,
...) from their submodules on access (a module `__getattr__`) instead of importing the submodules
behind them at import. The agent imports `src.labeling.exit_codes` (`src/agent/runner.py`,
`src/agent/workflows/daily_labeling.py`), which ran that file, so every agent process built
`labeling_settings` at import, and one unparseable labeling setting (a non-number in
`LABELING_BATCH_SIZE`, for example) stopped every agent workflow, `run_audit` included. Importing
the agent no longer loads `src.labeling.config`; `tests/test_labeling_import_isolation.py` pins it.
`from src.labeling import X` and every `src.labeling.<module>` import work as before; a submodule
is no longer an attribute of the bare package until it is imported. The same shape in `src.mlops`
is #260.

### 2026-11-04: The daily LLM analysis judges labels against the current policy (#252, D042)

**The analyst gets the rules the labeler gets.** Its system prompt wraps the labeling system prompt,
rendered as `ArticleLabeler` renders it (`LABELING_PROMPT_VERSION`, else the registry's production
version, with the brand list from `BRANDS`), in `<labeling_instructions>` as reference material.
There is no fallback prompt: a version that does not load fails the analysis. The hard-coded
14-brand list is gone, and the stale status definitions are replaced by a list of what each
status means by who decided it, with a note that the analyst sees a 300-character snippet and no
evidence while the labeler read the full article.
- **Who decided each sample.** `provenance.derive_label_source` names the decider (labeler, FP
  classifier, unjudged, unattributed, keyword rule), shown with the stored reason. Rows a human
  decided are left out: a `HUMAN_RULINGS` id at its ruled status, a human marker as the reason, or
  an article with a human brand label (`provenance.human_label_criterion`, now shared with the
  backfill cohorts).
- **Samples carry the judgment.** One line per brand, sent brands first: its `brand_judgments`
  content type and reasoning (marked when judged under another prompt version), or "not judged",
  the categories its content type dropped, and for a labeled article the categories and
  sentiments in `brand_labels` (the labeled sample never carried its categories). Labels and
  judgments are matched by `normalize_brand`. A failed sample query raises `SampleQueryError`, and
  `run_llm_analysis` reports the analysis failed. The false_positive sample selects by
  `skipped_at`, which a false positive does not write: only a row skipped in the window and later
  relabeled `false_positive` is sampled, ordered by its skip time (#256).
- **Haiku 5.5.** `AGENT_LLM_MODEL` defaults to `claude-haiku-5-5` and is the daily analysis's only:
  experiment reflection keeps its own Haiku 4.5 default until #257 ports it. The request comes from
  the model's `labeling_model_spec`: temperature only where the model accepts sampling, `effort`
  (`ANALYSIS_EFFORT`, `medium`) only where it accepts effort, and `max_tokens` the larger of 8000
  and the model's default. A model with no spec is refused before any call. Replies are read by
  text block; an empty, thinking-only, refused or truncated reply is a failure.
- `src/agent/llm.py` imports nothing from `src.labeling` or `src.data_collection` at module level,
  pinned by `tests/test_agent_llm_current_policy.py::test_llm_module_imports_nothing_from_labeling_or_data_collection_at_module_level`
  (the agent package still imports `src.labeling` through its runner until #211).

### 2026-11-04: #248's template stock pages are recorded as human rulings

**`HUMAN_RULINGS` adds 7 `false_positive` rulings (147 in all).** These are the template or
contentless stock pages that v1.13.0 judged `financial` while its own reasoning called them templates.
Under ruling 6 they are `mention_only`. The #245 relabel had moved them to `skipped`, so they would
have trained #154 PR2 as positives. They are stored with `FP_REASON_MANUAL`, after a database backup.
Prompt v1.14.0 takes them as eval cases after the retrain (#248).

### 2026-11-03: The owner's review of the #245 relabel is recorded as human rulings (#249)

**`HUMAN_RULINGS` adds 30 owner rulings (140 in all).** They come from a random 30 (seed 2451) of the
225 `business` rows that the #245 relabel moved from `labeled` to `skipped`.
- **29 confirmed `skipped`:** sportswear, no ESG category. They are stored with `MANUAL_SKIP_REASON`
  (`fix_label.py update --manual`). `3f929135` (Decathlon in India) is borderline on its
  supply-chain angle.
- **`57acb8be` is `labeled`:** a human Adidas label, Digital Transformation +1, for Adidas's shift
  of marketing spend to digital channels, DTC e-commerce and apps. Two evidence excerpts are
  matched exactly to their chunks. v1.13.0 had judged it `business` with no category.
- **No pattern of missed controversy or litigation categories was found.** One Digital miss in 30.
- **Applied after a database backup (2026-11-03 23:29).** All 140 rulings match their stored status.

### 2026-11-02: A failed labeling run fails `daily_labeling` (#77, #241's report half)

**A labeling run that failed, or did no work with articles pending, now fails the workflow, so
#75's failure-streak escalation counts it.** The 2026-11-01 run labeled 0 of 7 pending articles
(OpenAI credit exhausted), exited 1 on all four attempts, and archived `status: completed` with
exit 0.
- **`run_labeling` returns `StepFailure`** on any non-zero exit of `label_articles.py`. That
  includes exit 2 (partial failure), by the owner's decision on #77. The quality check, report
  and email still run on the same context.
- **`check_labeling_quality` returns `StepFailure`** on a clean exit that processed, failed and
  deduplicated nothing while labelable articles (pending, scraped, with content) were pending.
- **Failures are counted per article.** `_read_run_outcomes` counts each article once across
  retries: the failures each run did not leave pending, plus the last run's pending ones.
  `failed_attempts` keeps the old sum. Replayed on 2026-11-01: 7 failed, not 28.
- **Rates.** The error and false-positive rates are over every attempted article (labeled +
  skipped + false positive + failed). An exception, such as 11-01's embedding error, is not in `articles_processed`, so that
  run read 0%. A rate with no denominator, or from degraded counts, is `unknown`, not 0%.
- **Report and email.**
  - A failed run's email subject is "Daily Labeling FAILED", with severity `error` and the cause.
  - The summary says what the exit code means, and how many articles are still pending.
  - The LLM-analysis skip reason is printed.
  - "batch cannot be re-run" is gone.

### 2026-11-02: Relabel rows stored under an earlier prompt (#245, D041)

**`scripts/backfill_relabel.py --mode 245-relabel` relabels the LLM-decided rows stored under a
prompt before the production version, overriding D040 §5's "no backfill relabel".**
- **Cohort** (`relabel_arm`), in run order:
  - `labeled` rows judged under an earlier version, or before D038 wrote judgments;
  - `skipped` and `false_positive` rows judged under an earlier version.
  
  Human rulings, human-reviewed labels, deterministic skips, negatives the LLM did not decide, and
  possible hand moves are left out. A possible hand move is a `labeled` row with a reason or no
  label, a skip at a reason no pipeline writes, or a negative not in a reply's form. On
  2026-11-02 the cohort was 4,037 rows.
- **The pass ends on the judgment.** A row with a `brand_judgments` row under the production
  version is done. No time bound is kept.
- **Tag `245-relabel`.** `--max-cost`, the spend so far and `--report` count only this tag's runs.
  The default mode is still `192-backfill`, and is unchanged.
- **Labels on a negative reply.** A reply that is not `labeled` deletes the article's brand labels
  that no human wrote or reviewed, and their evidence by cascade (`delete_llm_brand_labels`). A
  human's labels are kept.
### 2026-11-02: Prompt v1.13.0 is production (#230 PR2, D040)

**v1.13.0, which states the owner's rulings from #192's review, replaces v1.12.0 as the production
labeling prompt.** It met D040's bar in eval run 2 against v1.12.0 on Haiku 5.5 at effort medium
(report `v1.12.0_vs_v1.13.0_20261101T100534Z`, commit `10405fc`; hashes `dc8d18caea25` /
`f9e786d07439`, schema `96064689a1f3`).
- **Results.** No parse failures, refusals or truncated replies, and 100% every-brand compliance.
  v1.13.0 passed 42 of 48 owner-ruling cases (v1.12.0: 16, below D040's 85% falsifier) and 25 of 27
  ruled-category cases (v1.12.0: 14). Its sportswear-verdict accuracy was 92.5% (v1.12.0: 77.4%).
- **Pinned.** `tests/test_owner_rulings_prompt.py` pins the evaluated hashes; changing v1.13.0's
  files means a new eval. v1.12.0 is `superseded`, and its hashes stay pinned.
- **Stored labels.** Rows labeled before the promotion stay under v1.12.0 or earlier policy. #245
  relabels them under v1.13.0, overriding D040 §5.

### 2026-10-31: Candidate prompt v1.13.0 states the owner's rulings from #192's review (#230, D040)

**Candidate v1.13.0 states eight policy rulings the owner made in #192's backfill review; production
stays v1.12.0 until its contrastive eval against v1.12.0 meets D040's bar.** Only the system prompt
changes; the user prompt and reply schema are v1.12.0's.
- **Rulings.** Job cuts the brand announces or carries out are Social, usually -1, wherever the
  article reports them, automation-driven cuts included; cost-cutting language with no cuts
  reported is not job cuts. A data breach is Digital Transformation -1, and Governance when the
  board's oversight is the subject. An activist or ownership-concentrating stake, or a board
  fight, is Governance. A sponsorship, a brand-hosted event (a yearly one too) or a celebrity
  piece that only mentions a program is not Social; a quantified donation to a third-party
  charity is, even at a brand event. A single passing sentence carries no category, except a
  reported workforce reduction. A template stock page with an appended news summary is
  `mention_only`. Allbirds' AI pivot is another entity unless the sale of the shoe business is
  part of the article's subject (#234's line), and a name that is another company's product
  line (the Can-Am Spyder) is `other_entity`. Each is placed where it
  overrides the earlier rule it would otherwise lose to (D040 point 1).
- **Cases.** `prompts/labeling/eval_cases/owner_rulings_192.json`: one case per source row, with
  the owner's ruling as the expected outcome (`ruling_1` to `ruling_9` strata; ruling 9 is gray),
  following #234's re-rulings: ruling 7 has 16 pivot rows and 10 sale rows. `fbefe459` in
  `product_and_stability.json` joins `ruling_1` with its Social -1 sentiment.
  `tests/test_owner_rulings_prompt.py::TestCaseFile::test_every_case_is_an_owner_ruling_on_the_same_side`
  checks every case against `HUMAN_RULINGS`.
- **Harness** (`scripts/compare_prompts.py`, `src/evaluation/`). `--case-file` may be repeated:
  an article in two files must have equal expectations, or one file none, and an id twice in one
  file is refused. A case may rule sentiments (`expected.sentiments`), reported as matched,
  mismatched or not assessed. The accuracy section, now titled "Sportswear-verdict accuracy",
  lists each miss's strata and counts by stratum. A case whose replies all failed is unanswered,
  not matched. An "Owner rulings (D040)" section scores each `ruling_1` to `ruling_8` case on its
  verdict, ruled categories and ruled sentiments, per ruling, and gives D040's falsifier verdict
  against the baseline's rate for v1.13.0 against v1.12.0 (other pairs: not applicable). Before
  any call the script reads the commit, whether tracked files differ from it, and each case file's
  sha256, and records them; a paid run from a tree with tracked changes is refused. A case file
  that cannot be read or is not valid JSON, or a case that fails one of `parse_case_file`'s checks
  (a missing `article_id`, `expected.brand` or `expected.is_sportswear_brand`, an id twice in one
  file, an unknown category, a sentiment that is not -1, 0 or 1 or is for a category the case does
  not rule, a non-numeric `repeats`), now exits 2 instead of raising; a file of the wrong shape
  still raises.
- **D040** fixes the promotion bar before the run, with a falsifier: if v1.12.0 already meets
  85% of the scored ruling cases, promotion is reconsidered.

### 2026-10-30: The owner's rulings are made consistent with each other (#234)

**Two sets of owner rulings contradicted each other, found by code review of #230's PR #233.** A
contrastive eval scores a candidate prompt against these rulings, so a contradiction is a
predictable miss, and a classifier trained on the labels learns noise. The owner's decisions:
- **`fbefe459`** (Puma Q2 earnings call) is `labeled`, Puma Social −1 only, for its
  workforce-reduction program (500 + 900 positions), as `a70e6272`'s Nike layoffs are. It was an
  unjudged skip ("No ESG content found"), owner-ruled `financial` on 2026-10-22. A human brand label (`labeled_by = 'human'`,
  `human_reviewed = true`) quotes the passage, matched to its chunk.
- **Allbirds:** an article whose subject includes the sale of the shoe business, or the brand under
  American Exchange, is sportswear with no ESG category (`skipped`), even if it also reports the AI pivot; a passing mention of the
  sale stays `false_positive`. All 30 Allbirds rows in #192's review record were re-read; 6 move
  from `false_positive` to `skipped` (`666c3315`, `26b954bc`, `2bfbbec7`, `8f5ec01f`, `d2873bbb`,
  `6a0cbd28`). The 4 already `skipped` stay. The per-row record is on #234.

`HUMAN_RULINGS` matches (110 rulings: 43 `false_positive`, 49 `skipped`, 18 `labeled`).
`fbefe459`'s eval case moves from the `financial` stratum to `partial_categories` and expects
`categories: ["social"]`. `tests/test_compare_prompts.py` pins the cases that rule categories, and
checks every case against the owner's ruling on the same article: a brand expected sportswear rules
out a `false_positive` ruling, and expected categories need a `labeled` one.

**A hand move can carry a human marker.** `scripts/fix_label.py update` keeps the stored reason by
default, as before, so a hand move stays detectable by the reason it left behind. `--manual` stores
the status's human marker instead: `FP_REASON_MANUAL` for `false_positive`, the new
`MANUAL_SKIP_REASON` ("Manually ruled: sportswear, no ESG category") for `skipped`, and no reason
for `labeled`, whose marker is its human-reviewed brand label. `derive_label_source` reads
`MANUAL_SKIP_REASON` as `human`, so a ruled skip stays human without `HUMAN_RULINGS`, and
`backfill_relabel.py --report` counts it as human. A free-text reason is not offered: one in the
pipeline's form would make a hand move read as an LLM decision. `--clear-reason` empties the reason.
Leaving `skipped` clears `skipped_at`, and `show` prints the reason. The six moved rows carry
`MANUAL_SKIP_REASON`; `fbefe459`'s "No ESG content found" (an unjudged skip's reason) and its
`skipped_at` are cleared. Applied in the database 2026-10-30, after a backup.

Not changed: 3 of the 6 Allbirds rows still have LLM brand labels from before, which no reader of
`labeled` rows sees. Cases ruled `true` on 2026-10-22 but stored `false_positive`, and `19832789`'s
Nike layoffs, are a follow-up.
#230 (PR #233) resumes on top of this.

### 2026-10-28: The owner's rulings from #192's backfill review are recorded as human (#192)

**`HUMAN_RULINGS` (`src/data_collection/provenance.py`) adds 86 rulings from the owner's review of
#192's backfill, for 110 in all (49 `false_positive`, 44 `skipped`, 17 `labeled`).** The record is
#192's comment of 2026-10-28. It lists all 89 rulings; the 3 `unlabelable` rulings (#227's case)
are left out of the code list, since no export reads that status.
- **Already applied in the database.** Status changes used `fix_label.py`. Negatives went through
  `cleanup_false_positives.py --mark-false-positive`. The five label changes were written with
  `human_reviewed = true`, with quoted evidence.
- **Effect.** The FP export reads these rows as `human` while each keeps its ruled status, and
  the backfill leaves them out (`human`: 93 on a dry run). `compare_prompts.py --human-rulings`
  now evaluates 110 articles instead of 24.
- **Policy rulings** from the same review are #230, for the next prompt version.

### 2026-10-27: The backfill relabels `failed` rows (#86)

**`scripts/backfill_relabel.py` takes a fourth arm, `failed`: rows whose labeling call failed, so
the LLM never judged them.** This is #86's one-off backfill (option 3), run under the production
prompt before the promotional API credits expire on 2026-11-02. On 2026-10-27 the arm selects 119
rows. 117 failed with no reply: a credit balance too low or a usage limit (98, 2025-12 to
2026-04) and an invalid key (19, 2026-04-16 to 17). The other 2 failed to parse.
- **Cohort.** `fp_export_query(also_failed=True)` adds `failed` rows for the backfill only; the FP
  export's rows are unchanged. A `failed` row has no label source. It is left out when it is human,
  has a human-reviewed label, has no brands, has too little content, or has a judgment.
- **One pass.** A failed write records no timestamp, so the bound cannot end arm X's pass.
  `tried_reasons` reads the reason each article had before the first tagged run that relabeled it.
  A `failed` row whose reason differs from that one was failed by the backfill itself (an unusable
  reply), so it is left out (`failed_in_backfill`). A row whose status a run kept still has its
  recorded reason, so it is retried. The same rule makes an arm U, F or J row that the backfill
  wrote `failed` leave the cohort.
- **Report.** `failed` rows whose status a run kept are listed as retried, apart from the `failed`
  outcomes by arm.
- **Not changed.** The cron still selects only `pending`, and a new failure is still terminal. The
  retry policy (#86 options 1 and 2) is still open.

### 2026-10-25: Backfill tooling for #192's relabel (#192 PR3, D039)

**`scripts/backfill_relabel.py` relabels, under the production prompt, the rows whose status the
LLM decided, or could decide, with no stored judgment per brand.** It is #192's last criterion
("re-run through the normal pipeline ... No status is set directly"), widened by the owner to the
LLM-decided negatives. The run itself follows this change, owner-gated (dry run, a first slice,
the rest, the report).
- **Cohort** (`select_backfill_cohort`, `src/data_collection/provenance.py`), derived on each
  invocation from the FP export's rows and `label_source`: unjudged skips at a reason a reply
  writes, `false_positive` rows sourced `llm` or `pre_classifier`, and judged skips since the
  production version's first run; each needs no `brand_judgments` row, a brand, and content the
  pipeline would send. Left out and reported: `HUMAN_RULINGS` ids whatever their status, other
  `human` rows, human-reviewed labels, pre-LLM skips, and possible hand moves (fail-closed: a
  negative whose reason is not a reply's `"<brand>: <reason>"` for a brand the article mentions),
  until #143's audit log. Each batch is decided again just before it is labeled, so a row moved by
  hand during the run is dropped.
- **Pipeline.** `label_articles` takes `prefilter`, `dedupe_titles`, `run_tag`, `run_config` and
  `keep_status_without_reply`; the defaults leave every caller as it was. The backfill bypasses
  novelty, the FP pre-filter and title dedup, so `dispose_reply` decides the status of every reply
  (a reply the labeler could not use is `failed`) and no `classifier_predictions` row is written.
  With `keep_status_without_reply`, a call that fails with no reply (a revoked key, credit used
  up) keeps the article's status instead of writing `failed`. The tag is `config["run_tag"]`, and
  the caller's data is under `config["run_config"]`. A call whose article then raises is counted in
  the run's tokens. A reply whose parse raised is `failed` with its tokens and stop reason, for
  every caller of `label_article`: daily runs record its cost, and the contrastive eval counts it
  as a parse failure and in its spend.
- **One pass.** Every outcome but a transient failure, a call that failed with no reply, or a
  raised exception leaves the cohort; a skip still unjudged is dated past the bound (recorded by
  the first tagged run) and not retried. An error that is not transient stops the invocation after
  its batch. The report lists every row still unjudged, split by whether the next invocation
  retries it.
- **Records and refusals.** Each run records its articles' status, reason and arm from before the
  relabel. Before any call the script refuses a labeler it cannot build, a prompt fallback, a
  non-production version, a production entry with no `model_recommendations` model or
  `max_tokens`, or a model, effort or `max_tokens` unlike them, an unfinished tagged run with no
  recorded worst case or a first one with no bound, an observed cost per call above the worst
  case, `--batch-size` or `--limit` below 1, and spend past
  `--max-cost` (finished tagged runs at their recorded cost, unfinished ones at their batch's
  worst case, read before every batch). Exit codes: 0 done, 2 refused, 3 at the cap, 4 stopped
  after an error that is not transient.
- **Daily metrics.** `daily_labeling`'s run outcomes leave tagged runs out, finished or not. Its
  LLM analysis samples by `labeled_at`/`skipped_at`, so it samples relabeled articles while the
  backfill runs (`AGENT_LLM_ANALYSIS=false` avoids that).
- **Shared helpers.** `fp_export_query` moved to `provenance.py` (the export's output is
  unchanged); `check_labeler` and `prompt_input_chars` are in `src/labeling/labeler.py`, and
  `worst_case_call_cost_usd` beside `llm_cost_usd`, used by the contrastive eval too.
- Apply `migrations/009_brand_judgments.sql` before the run.

### 2026-10-24: Each brand's content type is stored (#192, D038)

**A new `brand_judgments` table records what the latest LLM reply judged each sent brand to be.**
v1.12.0 gives every brand a `content_type` (D037), but only sportswear brands with an ESG category
reached `brand_labels`, so a `product`, `financial` or non-sportswear brand's type was lost. Stored
now, before #192 PR3's backfill relabels a few thousand articles, for the planned Product and
Finance views.
- One row per sent brand with a content type: `reasoning`, `confidence`, `gated_categories` (the
  ESG categories the type dropped), `prompt_version`, `model`, `labeling_run_id`. `brand` is the
  sent spelling. Migration `009_brand_judgments.sql`; the pipeline's `init_db()` also creates the
  table, so a run before the SQL is applied does not fail.
- Written on every outcome the LLM decides, in the session of the status write; replaced when the
  article is labeled again. Pre-LLM paths, failed calls and dry runs write nothing (a dry run logs
  the types). `ReplyDisposition.judged` picks each brand's analysis by `dispose_reply`'s own rules.
- Replies under prompts before v1.12.0 state no type and write no rows. Articles labeled before
  this have none (#224).
- No reader of `brand_labels` changes: the scorecard, feed and exports are unaffected.
- `_process_article` takes the run's id (`labeling_run_id`) and refuses to save an LLM outcome
  without one.

### 2026-10-24: A labeling failure after chunking no longer strands the article (#222)

**The pipeline writes no status between saving an article's chunks and deciding its outcome.** It
used to set `embedded` (or `chunked`) before the LLM call. A transient labeling error, or an
exception after that point, wrote nothing further, so the article stayed at a status nothing
selects (labeling reads `pending` only): it left daily labeling and the FP export, while the log
said "keeping as pending for retry". The write also cleared `labeling_error`, so re-running a
`skipped` article (`--article-id`, and #192 PR3's backfill) erased the stored reason that
`label_source` is derived from.
- After a failure the article keeps the status it had: `pending` stays `pending`, and a re-run skip
  keeps its reason and `skipped_at`. The log line says "keeping its status for retry".
- `chunked` and `embedded` stay valid statuses for `fix_label.py`, described as legacy. No article
  held either on 2026-10-24, so nothing needed repair.
- Found in #192 PR3's design review; it blocks that backfill, where transient errors are likely.

### 2026-10-23: Prompt v1.12.0 is production, on Claude Haiku 5.5 (#219, #192)

**The registry's `production` moves from v1.10.0 to v1.12.0, and `LABELING_MODEL` defaults to
`claude-haiku-5-5`.** v1.12.0 passed its contrastive eval against v1.10.0 on Haiku 5.5 at effort
medium (run 6, report `v1.10.0_vs_v1.12.0_haiku-5-5_2026-10-23_run6`; hashes `6ab0c3af777b` /
`f9e786d07439`, schema `96064689a1f3`), which is the call it is promoted with.
- Run the labeler with `LABELING_MODEL=claude-haiku-5-5` and `LABELING_EFFORT=medium`. An
  environment that still sets the Haiku 4.5 model would run v1.12.0 on a model it was not evaluated
  on; set the environment before this merges (v1.10.0 on Haiku 5.5 was itself evaluated, #212's run
  M, so that order is safe).
- `registry.json`: v1.12.0's status is `production`; v1.10.0 and v1.11.0 are `superseded`.
- Case file: cfe9e317 (the adidas x Sole Play collab) moves from `product_true` to a new
  `category_gray` stratum. Its verdict stays `true` and scored; Social for adidas's Business Track
  program, which run 6 kept, is borderline (one interview answer from the founder it supports), so
  its categories are read rather than checked.
- Next: #192 PR3's one-time backfill relabels stored articles under v1.12.0.

### 2026-10-22: Candidate prompt v1.12.0 states a per-brand content type under a reply schema (#219, D037)

**Prompt v1.12.0 is registered as a candidate; production is unchanged (v1.10.0) until its
contrastive eval against v1.10.0 on Haiku 5.5.** v1.11.0 failed two evals because the verdict was
written before the reasoning and read as brand identity (#215); prompt text alone did not move it.
- Reply contract: each brand analysis writes `reasoning`, then a `content_type` (`other_entity`,
  `mention_only`, `retail_only`, `product`, `financial`, `business`), constrained by
  `prompts/labeling/v1.12.0/reply_schema.json` through structured outputs. The reply no longer
  states `is_sportswear_brand` or `not_sportswear_reason`.
- Derivation: `BrandAnalysis` sets `is_sportswear_brand` from `CONTENT_TYPE_RULES`
  (`src/labeling/models.py`), derives `not_sportswear_reason` as `"<content_type>: <reasoning>"`, and
  drops the categories of every type but `business`, recording them in `gated_categories`.
  `dispose_reply` counts a content type as a verdict. Replies under earlier versions parse as before.
- `financial` (#114): stock, earnings or analyst coverage with human-written analysis is sportswear
  with no ESG categories; template financial content is `mention_only`.
- Sentiment (#117): measures the brand's conduct, not the article's stance, in both directions; bare
  "Criticism" is replaced by "credible criticism of conduct that fell short".
- Labeler: a version whose `config.json` names `reply_schema_file` is called with
  `output_config.format` (in `extra_body`, beside `effort`); versions without one are called exactly
  as evaluated. `PromptVersion` carries the schema and its hash.
- Harness: the report prints the schema hash with the prompt hashes (D036 §3 amended), the content
  types stated, the categories kept on Product and financial cases, every category the gate dropped,
  and the score an always-`true` answer would get on the Product cases. The worst-case cost counts
  the schema as input.
- Case file: 22 cases added, owner-ruled 2026-10-22. They are #118's corrections (#118's Mammut review was already a case), plus the five financial articles #215's run 2 gave Governance or Social. Under the new strata, `financial` (12) and `no_category` (3) should get no ESG category; `financial_gray` is scored on the verdict and its categories read by hand. A case can rule its brand's categories (`expected.categories`), which the report checks per reply under "Expected categories"; `partial_categories` (the UGG case, Social) does.
- Evaluation (P1, v1.10.0 vs v1.12.0 on Haiku 5.5, six runs on 2026-10-22 and 2026-10-23, reports
  `v1.10.0_vs_v1.12.0_haiku-5-5_*`): the system prompt was revised in place between runs (D036 §3; no
  `labeling_runs` or `brand_labels` row recorded v1.12.0, checked 2026-10-22). The revisions:
  - a one- or two-line mention in a market wrap, a place in a list of companies an event affects,
    the goods or store in an incident the brand is not a party to, and automated valuation templates
    are `mention_only`;
  - an owned brand that is not tracked (UGG, Teva, Jordan Brand) is judged as its owner;
  - an ESG event the article reports makes the type `business` however much of the article is
    product, campaign or financial content, unless it is only recounted as history or background;
  - a routine hire's pay package, and a governance topic named only in passing, are not Governance;
  - one sentence on how a product is built and what that does makes it `product`.
  Run 5 added that a party to the story is never `mention_only`; it moved template stock articles
  and one-line mentions out of `mention_only`, and run 6 reverted it. Run 6 (the promoted text):
  0 parse failures, refusals or truncated replies, 100% compliance, 40 of 42 scored cases (an
  always-`true` answer scores 30), the ruled categories matched, 10 of 11 stable.
- Case file rulings after P1: e434b12d (tariff refunds, Nike in a list of beneficiaries) re-ruled
  `false`; 23c30b60 (Nike's CFO hire) `true` with no category; cdb26552 (UGG) rules Social in
  `expected.categories`. The report's "Expected categories" section checks a case's ruled categories
  on every reply, since a type that keeps no category drops a ruled label without the gate seeing it.
- Pinned in `tests/test_content_type.py`: the v1.12.0 hashes (`6ab0c3af777b` / `f9e786d07439`, schema
  `96064689a1f3`), the schema's enum against `ContentType`, and the request each model gets.

### 2026-10-22: Candidate prompt v1.11.0 revised, failed its second eval, not to be promoted

**v1.11.0 failed its first eval (#215) and its text was revised in place (D036 §3: no
`labeling_runs` or `brand_labels` row recorded v1.11.0, checked 2026-10-22).** The revised text
(hashes `e3a32befdb40` / `0ede675fa4b0`) failed its second eval the same day (report
`v1.10.0_vs_v1.11.0_2026-10-22`): 7 of 22 Product cases wrong, all of them expected `false` and
judged `true`, and 1 parse failure. v1.11.0 stays frozen as the evaluated record and is not to be
promoted; v1.12.0 supersedes it. Production is unchanged (v1.10.0).
- Product-article rule: a sale listing that also describes the product (what it is made of, how it
  is built, how it performs, or how buyers say it holds up) is `is_sportswear_brand: true`, whatever
  the sale framing; a line of specs (capacity, sizes, a feature list) is a retail detail. The general
  `true` definition still says "what it is made of or does", which a line of specs also meets; that
  tension is left for v1.12.0. The articles behind the two sale-listing `false` examples both describe
  the product: the Brooks Adrenaline GTS 24 example moved to the `true` side, the Skechers slippers example was
  dropped, and an invented name-price-blurb listing is the `false` example. `docs/LABELING.md`
  states the same rule.
- Categories: Important Guidelines item 7 and a user-prompt reminder say that judging every brand is
  not a reason to find a category for it (no Digital Transformation for marketing, app features or
  facilities, no Environmental for a product's materials). The eval found new labels whose reasoning
  said the category did not apply.
- Case file (`prompts/labeling/eval_cases/product_and_stability.json`): the owner ruled four expected
  verdicts `true` (Skechers slippers on sale, Converse hearts at DSW, and the Skechers and Brooks
  example sources), the check #213 left owed. Six cases are added, ruled by the owner: five `false`
  (Puma, The North Face and adidas sale listings, a Nike deals post with a one-line blurb, a Nike
  backpack deal with a line of specs) and one `true` (a new Nike trainer described in a price post),
  so the scored `false` side has 8 cases (run 1 scored 5; 3 remained after the owner's flips).
- The v1.11.0 hash pins in `tests/test_labeling_prompts.py` and the doc-rule hash are updated.

### 2026-10-21: The labeler and the contrastive harness support Claude Haiku 5.5

**Haiku 5.5 can be evaluated against Haiku 4.5 without changing production (#212).** The default
`LABELING_MODEL` stays Haiku 4.5 until the owner accepts the eval report.
- `LABELING_MODELS` in `src/labeling/config.py` holds each labeling model's prices and request
  surface (Haiku 4.5, Haiku 5.5, Sonnet 4.6); `llm_cost_usd` takes the model, and the labeler's
  stats, the run record, the CLI's cost lines and the eval price through it. A labeler for a model with no entry is refused before any
  call. Haiku 5.5's second rate card (prompts over 100K tokens) is not modeled; a labeling prompt is
  far below it.
- `ArticleLabeler` reads reply text by block type (a reply can start with a `thinking` block), sends
  `temperature` only to a model that takes it, sends `output_config.effort` (`LABELING_EFFORT`,
  default `medium`; through `extra_body`, since the pinned SDK has no named argument) only to a
  model that takes it, defaults `max_tokens` to the model's (8000 for Haiku 5.5, since thinking
  counts toward it), records `stop_reason`, and records a refusal as a failure with error type
  `refusal` and a reply that stopped at `max_tokens` without parsing as `max_tokens`.
- `scripts/compare_prompts.py` takes `--baseline-model` / `--candidate-model` and
  `--effort` / `--baseline-effort` / `--candidate-effort`, and `--candidate` defaults to the
  baseline's version. A side is a prompt version and a call (model and effort); the setup guard
  refuses sides that are equal or that differ in both, a model with no spec, an unknown effort,
  and a labeler running another model or effort. Truncation is counted from `stop_reason`,
  refusals apart from parse failures, and each side's cost at its own model's rates. Models are
  compared by table key, so an alias and its dated snapshot are one model, not a model contrast.
  The noise floor counts articles stored under the baseline's prompt and model (matched by table
  key), and the report says when it is empty. D036 is amended: no refusals, or each one read and explained.
- Refusals and unparsed `max_tokens` stops are stored as `failed` with fixed prefixes
  (`FAILED_REFUSAL_PREFIX`, `FAILED_MAX_TOKENS_PREFIX` in `src/data_collection/models.py`) and are
  not retried. A reply that parsed despite stopping at `max_tokens` is kept with a warning.
- `complete_labeling_run` requires `model`, the pipeline passes its labeler's, and the run's config
  JSON records `model` and `effort`. The CLI prices its cost lines at the labeler's model, and the
  FP-savings estimate uses the run's mean tokens per answered call (thinking included; a call that
  failed with no usage is left out) instead of a fixed 1500 / 500. On Haiku 4.5, with no change in
  behavior, the daily `Est. LLM cost saved` figure steps up about 2.7x at merge: measured calls
  average about 8,500 input and 460 output tokens, so a skipped article is worth about $0.011, not
  the old $0.004. Model ids match a table key exactly or with a `-YYYYMMDD` date, so an unlisted variant
  is refused rather than priced at its family's rates.

### 2026-10-20: Contrastive evaluation of labeling prompt versions

**A labeling prompt is promoted only after a contrastive evaluation judged against criteria fixed
beforehand (#192 PR2a, D036).** No change to the prompt production uses (still v1.10.0).
- `scripts/compare_prompts.py` + `src/evaluation/` (`comparator.py`, no DB or API call of its own; `diff_report.py`): labels
  the same articles fresh under a baseline and a candidate prompt version, with the same model, and
  writes JSON and markdown reports to `data/evaluation/comparisons/` (gitignored). Nothing is written
  to the database. Outcomes come from `dispose_reply` in four classes (labeled, judged skip, unjudged
  skip, false_positive) plus `failed`; the per-brand category and sentiment comparison reuses
  `src/migration_eval/compare.py`. The report covers transitions, the newly-labeled rate by baseline
  class, sportswear flips, compliance, duplicates, output tokens (truncation at `max_tokens`),
  stability across repeats, Product-article accuracy, a noise floor and cost.
- Guards before any call: equal versions, a version that does not load, a labeler that fell back to
  the hardcoded prompt, a case expecting a brand its article does not list, and a worst-case cost over
  `--max-cost` are refused. `--dry-run` selects and prints a worst-case cost; during a run, a pair of
  calls that could take spend past `--max-cost` is not started.
- `prompts/labeling/eval_cases/product_and_stability.json`: #182's seven stability articles (3
  repeats), Product-article cases on both sides and in the gray zone, and the sources of quoted
  prompt examples, which the report keeps out of accuracy.
- `src/labeling/article_input.py`: the content rule (`full_content` or description, at least 100
  characters) shared by the pipeline and the comparison. `llm_cost_usd` in `src/labeling/config.py`
  prices tokens from the existing rate table (labeler stats, run record, comparison).
- `labeling_runs.incomplete_replies` (migration 008, nullable, NULL on earlier runs): the counter
  the run summary prints, now stored on both run-completion paths.
- Prompt v1.11.0 (candidate) edited in place under D036 §3's precondition, checked 2026-10-20: two shopping examples say "discounted"
  instead of "on sale", which the Product-article rule uses for a release. Its hashes are pinned in
  `tests/test_labeling_prompts.py`, with docs/LABELING.md's rule section.
- Follow-up: a guard that the ORM models match the migrations, for every table, is #214.

**Migration:** `psql $DATABASE_URL -f migrations/008_labeling_run_incomplete_replies.sql` before
running this code: `LabelingRun` maps the new column.

### 2026-10-20: The FP skip threshold derives from the served model by default

**The labeling pipeline skips an article below the threshold the FP API served with its prediction,
and `FP_SKIP_LLM_THRESHOLD` becomes an optional override (#141 PR2, D035 §4).**
- `src/labeling/config.py`: `fp_skip_llm_threshold` is `None` when `FP_SKIP_LLM_THRESHOLD` is unset or
  blank; a non-number fails when the settings load, as before. `check_fp_skip_threshold` refuses a
  set value outside 0 to 1 (nan and inf included). `FP_FAILED_BATCH_THRESHOLD` (0.5) is what every
  article of a batch that raises records when no override is set.
- `src/labeling/pipeline.py`: `LabelingPipeline` runs `check_fp_skip_threshold` when it is built,
  not at import, so an out-of-range value stops labeling and not every process that imports
  `src.labeling` (the agent does, through `exit_codes`). Each article is judged against the override
  if one is set, else against its prediction's served `threshold`; `threshold_used` and the skip
  reason record the value applied. A set override is logged beside the served threshold once per
  batch the FP API answers, and a batch that returns more than one served threshold logs a warning.
- Unchanged: a batch that raises after the API answered (a failed save, say) still records every
  article as `failed`, with the override or 0.5, although a served threshold existed.
- Where the environment sets `FP_SKIP_LLM_THRESHOLD`, behavior is unchanged until it is removed.
- `.env.example`, `CLAUDE.md`, `docs/DATABASE.md` and `docs/DEPLOYMENT.md` describe the override as
  optional; `docs/MLOPS.md` says a pointer move does not move it, so re-check it after promoting
  (D035 §6).
- Tests: `TestSkipThresholdSource` and `TestSkipThresholdSetting` in `tests/test_fp_prefilter.py`.
- `.claude/specs/decisions.md`: an amendment appended to D035 records where the override is checked
  and two gaps left open, with their follow-ups (#208, #209); #210 and #211 are filed from the same
  review.

### 2026-10-19: The registry entry binds the served FP threshold

**The build guard and pointer moves refuse a config whose `threshold` differs from the one the
version's registry entry records, and every registry write takes the entry's threshold from the
config it stamps (#141 PR1, D035).**
- `src/deployment/versioning.py`: `check_registered_bytes` also refuses unless the config's
  `threshold` is a finite number (not a bool) and equals the entry's exactly. A missing or
  non-numeric threshold on either side is refused by name. The build guard and
  `registry.check_pointer_move` both run it.
- `models/registry.json`: FP `v2.4.0`'s entry threshold is reconciled from `0.4911` (the config's
  value rounded to 4 places) to the config's `0.4911488614341085`, a one-off hand edit recorded in
  D035 §3 and in the entry's `notes`. No container is rebuilt.
- `src/deployment/registry.py`: `write_version` reads the threshold from the config it stamps,
  refuses a config without a numeric one before anything is written, and records it at full
  precision, replacing any value the caller passed. `register_model.py` (`--update-registry`, before
  MLflow), `promote_model.py` and `retrain.py`'s `promote_version` (before the copy into `models/`)
  refuse such a config before their own side effects, and no longer supply the entry's threshold
  themselves.
- Tests: threshold cases in `tests/test_build_guard.py` (mismatch, exact matching with no tolerance,
  missing or non-numeric values) and `tests/test_model_registry.py` (the move/guard equivalence,
  `write_version`, each writer, with and without `--dry-run`, and `retrain.py`'s `main` reporting a
  refused promotion); the existing committed-tree guard test now covers the committed config's
  threshold without naming a value. Fixtures whose entry and config disagreed on
  the threshold now agree.
- D035 also records the operating-point decision: the LLM-skip threshold will derive from the served
  model's threshold, with `FP_SKIP_LLM_THRESHOLD` as an optional override (#141 PR2). The pipeline is
  unchanged in this PR.

### 2026-10-18: Supported image builds use only the registry pointer's registered bytes

**The Dockerfile's builder stage runs a build guard: no supported build succeeds unless `models/` holds the
registered, stamped bytes of the version the registry pointer names (#172, D034).**
- `src/deployment/versioning.py`: `check_build_artifact` refuses, by name, a classifier whose pointer
  is `null` (before looking at any file), a pointer with no registry entry, an entry with no
  `pipeline_sha256`, a joblib whose sha256 differs from the entry's, and a config not stamped with the
  pointer and that hash. Each refusal after the pointer is read names it and what was found; a
  missing, malformed or unreadable registry, config or joblib is refused naming the file. Run as a script (`python -I
  src/deployment/versioning.py --classifier fp --models-dir models`) it exits 0 to build and 1 to
  refuse, importing only the standard library.
- `check_registered_bytes` is the byte check for a named version, shared by the guard and
  `registry.check_pointer_move`, so a pointer move is allowed exactly when the build guard would
  then pass on those files. `PointerMoveRefused` is unchanged for callers; its messages say "fp v1.1.0 needs …" where
  they said "a move to v1.1.0 needs …".
- `Dockerfile`: the builder copies `models/registry.json` and the classifier's two artifact files
  (absent files match nothing, so a classifier with none still reaches the guard's refusal), runs the
  guard before the dependency detection that may download models, and reads the guarded config for
  detection. The runtime stage copies the two files the guard checked from the builder;
  `registry.json` is not in the runtime image. `--build-arg SKIP_MODEL_GUARD=true` (exactly) skips the
  guard for a local smoke test of a candidate, under another image name and port, never through
  compose; such an image reports the version its config is stamped with only when the stamp's hash
  matches the packaged joblib (as a registered version's files are), and `unversioned` otherwise.
- `.github/workflows/deploy.yml`: the "Verify model file exists" steps are deleted; each image build
  runs the guard. EP's deploy job now fails at the guard's refusal.
- `tests/test_committed_model_registry.py`: the stamp check calls the guard on the committed tree,
  and a new test checks that the guard refuses EP. The served FP probabilities are keyed by version,
  and the test fails by name when the pointer's version has none recorded. `tests/test_build_guard.py`
  (new) tests the guard, its CLI, and the Dockerfile wiring.
- `docs/DEPLOYMENT.md` gains "The registry pointer decides what is built": the checks, each refusal
  and how to reconcile it, the bypass, and how to record served probabilities in a promotion PR.
  `docs/MLOPS.md`'s divergence table takes the split owners: the guard rows are done here, the patch
  skips, `model_training` values and the no-production rule are #191's, the dispatch row is #190's,
  and binding committed state is rejected (D034).
- **Not changed.** No container was rebuilt. The guard does not check git state, the code the pickle
  imports, or the config's `threshold` (#141).

### 2026-10-18: Registry version names are immutable, and each new entry records its bytes' hash

**Every registry writer refuses an existing version name, numbers new versions from the highest
registered version, and records `pipeline_sha256` in the entry (#189, D033).**
- `src/deployment/registry.py` (new): `write_version` is the one function that writes a registry
  entry. It refuses a name already registered, or one that is not canonical `vMAJOR.MINOR.PATCH`
  (no leading zeros, MAJOR at least 1), hashes the joblib once, saves the entry with
  `pipeline_sha256`, then stamps the config with the same hash.
  `next_version` numbers from the highest registered version. `check_pointer_move` and `move_pointer`
  move `production` alone.
- `scripts/register_model.py`, `scripts/promote_model.py`, `scripts/retrain.py`: refuse an existing
  name before any side effect (before files are copied into `models/`, before training, and with
  `--update-registry` before MLflow registration), with a message naming the next free version.
  `promote_model.py`'s `Overwrite? [y/N]` prompt is gone; a refusal exits 1. `register_model.py`'s
  "Use --update-registry to overwrite" message now says the registry is not written and names the
  next free version.
  `retrain.py` no longer numbers from the pointer, so its default next version is no longer the
  registered `v2.5.0`.
- `promote_model.py --version <vX.Y.Z> --pointer-only` moves the pointer to an existing version
  without rewriting its entry. It refuses an unknown version, an entry with no recorded hash, a
  `models/` joblib with another hash, and a config stamp that does not name that version and hash.
- `stamp_artifact_version` takes the hash instead of the pipeline path.
- `models/registry.json`: `fp.versions["v2.4.0"]` gains `pipeline_sha256` by hand, the same hash as
  the config stamp, the committed joblib, the joblib at `aa1e589` and the served container (#176). No
  other entry registered before #189 records a hash, so a pointer move to any of them is refused
  until that version is reconciled.

### 2026-10-16: The labeling prompt judges every brand; a reply that leaves one out is unjudged

**Prompt v1.11.0 asks for every brand's sportswear judgment, and the pipeline no longer stores a
partial non-sportswear reply as a false positive (#192 PR1, D032).**
- `prompts/labeling/v1.11.0/`: asks for every brand sent in `brand_analyses` exactly once, with
  `is_sportswear_brand` set and, when no ESG category applies, empty `categories`, and for the brand
  name exactly as written. The instruction to omit a brand with no ESG content (present since v1.0.0;
  v1.8.0's CRITICAL wording) and "(or omit the brand)" are removed. The product/shopping guidance is
  one Product-article rule, judged per brand: `true` if the article describes or evaluates the
  brand's product or reports its release, `false` if it gives the brand only retail details. The
  Mizuno, ANTA, Vans and Decathlon notes say only which company is the brand. Registered as a
  `candidate`; production stays v1.10.0 until #192 PR2's contrastive eval.
- `src/labeling/disposition.py`: `dispose_reply` decides an article's status from the brands sent
  and the reply, under every prompt version. A reply that is all non-sportswear and leaves out a
  sent brand is `skipped` / "Some brands not judged; the rest not sportswear" (new, unjudged in the
  FP export) instead of `false_positive`. Brand names match ignoring case and surrounding space
  (`normalize_brand`, also used by `LabelingResponse.get_analysis_for_brand`). An analysis that sets
  no `is_sportswear_brand` and has no applicable category counts as left out.
- The unreachable "No sportswear brand ESG content" branch is gone from `pipeline.py`; the constant
  stays in `UNJUDGED_SKIP_REASONS` so the reason can never count as a judged positive (D030).
- A labeled article's brand count (`labeling_runs.brands_labeled`, "Brand labels created") counts
  the labels saved, not every sportswear brand in the reply; `save_brand_labels` no longer warns on
  a sportswear brand with empty categories.
- The run summary prints `Incomplete replies`: replies that left out at least one brand sent, an
  empty reply included. It is not stored.
- `scripts/fix_label.py statuses` and the review-labels skill no longer describe every `skipped`
  row as a genuine brand article.
- `docs/LABELING.md` states the Product-article rule and the reply-disposition table.

### 2026-10-16: EP usage instructions say EP is on hold

**Instructions that still described EP as deployed or deployable now say it is on hold (#185, after
#180).**
- `README.md`: the architecture diagram's EP node is marked on hold with no edges (FP-passing
  articles go to chunking, and Cloud Run serves FP only); the Phase 5 checklist and the Classifier
  Deployment section say FP is deployed and EP is not; a note under the Article Classification
  Pipeline diagram says it shows the target design (redraw deferred).
- `.github/DEPLOYMENT_SETUP.md` and `docs/ML_ZOOMCAMP_GUIDE.md`: the `ep` and `all` dispatch options
  run the EP job, which fails at its model-file check; `fp` is the option to pick.
- `scripts/deploy_cloudrun.sh` (header and usage text) and `Dockerfile`: images are built from the
  working tree, so an EP build fails from a clean checkout, and builds an EP model that is not
  registered if the ep3 notebook has written EP artifacts to `models/`. `docs/MLOPS.md` says the same.
- `scripts/predict.py`, `scripts/train.py`, `prompts/workflow_learning/project_context.md` and
  `docs/DEPLOYMENT.md`: EP examples carry the on-hold note; the `predict.py` uvicorn and `train.py`
  verbose examples use FP.
- The ep3 notebook's Next Steps cell: steps 1 and 2 need only the notebook's local artifacts; steps 3
  (deploy) and 4 (`retrain.py`, #186, #191) are marked not available while EP is on hold.
- No behavior change. `deploy.yml`'s EP job, the compose `ep` profile and `deploy_cloudrun.sh`'s
  commands are unchanged.

### 2026-10-15: The FP training export records label provenance and excludes classifier-only labels

**The FP classifier no longer trains, or is evaluated, on labels nobody but itself decided (#154 PR1, D030).**
- **Provenance.** Every `fp` record carries `label_source`, derived at export time from the article's
  status, its stored reason, its latest FP prediction and the human rulings
  (`src/data_collection/provenance.py`); nothing is stored. Vocabulary and defaults:
  `docs/LABELING.md`, FP label provenance.
- **Exclusions, on by default.** Classifier-only negatives (`false_positive` whose latest FP
  prediction is `skipped_llm` and whose stored reason is still that skip's reason), unjudged skips
  ("No ESG content found", "Insufficient content", "No brands mentioned", "No sportswear brand ESG
  content"), and `cleanup_false_positives.py`'s keyword-sweep negatives. Each has an `--include-*`
  flag. The fp notebooks and `train.py` read `data/fp_training_data.jsonl` by default and
  `retrain.py` reads whatever `--data` names, so the exclusion reaches training and evaluation only
  when they read this export's output (`-o data/fp_training_data.jsonl`, or the `model_training`
  workflow's copy to that path); the runbooks in `docs/DEPLOYMENT.md` and `docs/WORKFLOW_LEARNING.md`
  now export with `-o`.
- **Row order.** The fp export's rows are ordered by article id (previously positives, then negatives,
  each unordered), so the same data gives the same `random_state` splits.
- **Baseline.** The registry's recorded production F2 was measured before the exclusion; #154 PR2's
  retrain compares like-for-like, and #191 owns the general baseline rule. The daily retrain
  runbook in `docs/DEPLOYMENT.md` no longer gives a `retrain.py` promotion command for FP:
  `retrain.py` exits before training (#186), and FP is not promoted through it until #172 (D028).
- **Human rulings.** #182's corrections and confirmations are a code list (`HUMAN_RULINGS`), honored
  only while an article keeps the ruled status, until #143's audit log replaces it. D-9.3's
  `review_session_sample` carve-back moved to #146, whose table does not exist yet.
- **Owner-attested tier.** `--attested-before` keeps classifier-only negatives skipped before a date,
  without making them `human`. No default date.
- **Report.** The export prints the excluded cohorts (classifier-only negatives by the month of the
  FP skip) and both classes by `label_source`. The closing `Exported N records` line stays last,
  because the `model_training` workflow reads the count from it.
- **Constants.** Skip-reason, FP action and cleanup-script reason strings are named constants in
  `src/data_collection/models.py`; `pipeline.py` and `cleanup_false_positives.py` use them. The
  stored text is unchanged.
- An FP `action_taken` the constants do not name fails the export.

### 2026-10-09: Puma label audit for the FP training set

**A read-only triage notebook, and label corrections ruled by the human (#182).**
`notebooks/fp_label_audit_puma.ipynb` writes nothing to the database: it reads the database and calls
the served FP API, whose scoring appends to the API's own prediction log inside its container.
- **What it does.** It lists Puma-brand training rows whose label may be wrong in either direction:
  the served model disagrees, a positive carries another meaning of the name, or a negative carries
  brand vocabulary. Negatives that are `false_positive` by the labeling policy (template stock
  articles, `docs/LABELING.md`; another meaning of the name) are set aside in a separate table.
  Provenance follows #154's design. AC3's wildlife check is reported by provenance, with the served
  model's scores as secondary evidence.
- **Corrections.** Applied outside git and recorded on #182: template stock and other-entity rows
  moved from `skipped` to `false_positive` with `scripts/fix_label.py`, and two FP-classifier skips
  of substantive Puma news relabeled through the pipeline with the FP pre-filter off. One of the two
  came back through the unjudged "No ESG content found" path, so it remains an unjudged positive
  until #192's backfill.
- **Root cause found.** A "no ESG" reply (an empty `brand_analyses`) never judges whether the brand
  is the sportswear company, but the FP export counts it as a positive. #154 PR1 (open) is to exclude
  such rows from the export, and #192 (open) to change the prompt so every brand is judged. #182's
  AC2 moved to #187, and AC4/AC5 to #154 PR2's definition of done.

### 2026-10-01: The EP registry pointer is retired while EP is on hold

**Retire, do not register (#180, D029).** v1.0.0's registered bytes are not recoverable (#175), and
the committed EP artifact was an unpromoted SVM judged unfit for production.
- **Registry.** `ep.production` is `null`. The v1.0.0 record and its metrics are unchanged, as the
  reference for a retrained EP.
- **Artifacts.** The nine `models/ep_*` files from `2a14794` are deleted; recover them with
  `git checkout 2a14794 -- <path>`. `deploy.yml`'s `deploy-ep` job now fails at its model-file check,
  and no EP image can be built from the tree.
- **Compose.** `ep-classifier-api` is behind the `ep` profile, so `docker compose up` does not build it.
- **Tests.** `tests/test_committed_model_registry.py` no longer expects EP to fail. It pins the retired
  EP entry and checks that git tracks no `models/ep_*` file.
- **Open.** With no pointer, `retrain.py` treats a new EP model as an improvement and the
  `model_training` workflow treats it as no improvement; neither compares it with v1.0.0. The
  `retrain.py` path is latent while its training step exits early (#186). Proposed to #172 (comment on
  #172; `docs/MLOPS.md`).

### 2026-09-30: The FP registry pointer, committed artifact and the model served to the labeling pipeline agree on v2.4.0

**Reconciliation for #172's build guard (#176, D028).**
- **FP.** `fp.production` moves from v2.5.0 to **v2.4.0**, the bytes the labeling pipeline's local
  `fp-classifier-api` container serves (#175). The joblib from `aa1e589` and its config, stamped `v2.4.0` with the joblib's hash,
  are committed together with `models/registry.json`. The v2.4.0 entry keeps its original
  `created_at`; its notes record the re-stamp. v2.5.0 and v2.6.0 stay registered, not production.
- **Compatibility.** v2.4.0 was pickled before `FPFeatureTransformer` gained `include_negative_context`,
  so under today's code it failed every prediction. `__setstate__` now sets the flag to `True` when a
  pickle lacks it: earlier pickles computed negative context features unconditionally in every method
  that has them.
- **Tests.** `tests/test_fp1_nb_feature_transformer_compat.py` pins the default.
  `tests/test_committed_model_registry.py` checks that the committed config's stamp names the pointer
  and hashes the committed joblib, and that the committed FP artifact reproduces recorded
  probabilities. EP is an expected failure there until #180.
- **EP.** Not reconciled: registry v1.0.0's bytes are not recoverable. #180 decides between registering
  the committed EP bytes and retiring the pointer.
- **Not changed.** No container was rebuilt; that waits for #172. The drift reference needs no
  regeneration.

### 2026-09-29: Which FP and EP models are served, registered and committed

**Investigation for #172 (#175, D027).** No code changed.
- **FP.** The local `fp-classifier-api` container, which the labeling pipeline calls, serves registry
  **v2.4.0's** bytes (evidence on #175). The joblib's sha256 matches the file committed in `aa1e589`.
  The `fp.production` pointer names v2.5.0. The committed `models/fp_classifier_*` is an unpromoted
  candidate (`6246fae`).
- **EP.** Registry v1.0.0's bytes are not in git, the committed EP artifact is a different (SVM) model,
  and nothing serves EP.
- **Docs.** `docs/MLOPS.md` states the invariant (the registry pointer decides what is built and deployed,
  enforced once #172 lands) and lists every divergence point with a proposed fix (or none) and owner
  (an issue, or deferred).
  `CLAUDE.md` now states the FP/EP registry pointer and the served model separately.
- **Records.** The timeline and evidence are in #175's comments. D027 records the architect's ruling on
  splitting #172 into #175, #176, #172 and #177.

### 2026-09-28: Classifier predictions record the loaded model's version

**`model_version` is no longer always `unknown` (#115, D026).** Nothing produced a version: artifact
configs carried none, `get_model_info()` emitted no `version` key, and `ModelInfoResponse` declared
none (its `response_model` would have dropped one anyway). So the pipeline's
`model_info.get("version", "unknown")` could only ever take its default.

- The version describes the artifact the API loaded, not the registry's production pointer (the two
  can differ; see #172). `register_model.py --update-registry`, `retrain.py` promotion and
  `promote_model.py` stamp `version` and `pipeline_sha256` into the artifact's config through
  `src/deployment/versioning.py`, after the registry write; `register_model.py` and `promote_model.py`
  now refuse to write anything when the pipeline file is missing. The API reports the version only
  when the hash is present and matches the loaded joblib, else `unversioned`.
- `/model/info` returns `version` and `artifact_sha256`.
- When no version is known the pipeline records a value naming why: `unversioned`, `unreported` (API
  image predates the field), `unavailable` (model-info fetch or FP batch step failed), or `disabled`.
  `unknown` is no longer written; rows written before this change are not rewritten. When the API
  answered without a usable version the pipeline logs a WARNING for the batch; it does not stop the
  pre-filter.
- From merge, rows from the currently deployed API image record `unreported`. A rebuild from the
  current tree reports `unversioned`: a real version needs a registered artifact whose stamped config
  is in the image's build tree (`deploy.yml` builds from the committed tree).
- The drift-reference regeneration rule (`docs/MLOPS.md`, `CLAUDE.md`) now names the columns the drift
  check reads. `model_version` is not one, so this change needs no regeneration.

### 2026-09-27: The drift workflow no longer recommends retraining or sends a drift alert

**Drift is report-only (#140, L1a of #152).** A `degraded` drift verdict recommended "Consider
retraining affected classifiers" and sent a notification saying "Retrain <C> classifier with recent
data". Drift measures distribution shift, not whether the classifier got worse, so that
recommendation had nothing behind it.

- `evaluate_drift_results` now says the shift is not a retrain signal on its own, that realized
  performance is not yet measured, and to spot-check with `/review-labels`. The drift verdict is
  still `degraded`, and the vocabulary is unchanged.
- `send_drift_alerts` sends nothing for drift, on email or webhook. Every non-dry-run return
  carries `drift_not_alerted` (`[]` when none); `reason: drift_report_only` is set only when drift was
  present and no alert was sent. The check-failure (`unknown`) alert is unchanged.
- `send_drift_notification` is deleted. `scripts/monitor_drift.py` no longer prints "consider
  retraining"; its exit codes and summary are unchanged, and so is `src/mlops/monitoring.py`. Its
  opt-in `--alert` drift webhook (passed by `scripts/cron_monitor.sh` when `ALERT_WEBHOOK_URL` is set)
  is unchanged and out of scope; the workflow runs the script with `alert=False`.
- **No email from the workflow no longer means no drift.** Read `classifiers_with_drift` in the
  archived run. Until
  #144 adds a realized-performance verdict, a real regression is not emailed either.
- Recorded as D025, which supersedes the first sentence of D022 item 6 (coverage fields in the drift
  alert). Coverage still reaches the report, the console and the archive.

### 2026-09-27: An FP skip reason no longer claims high confidence for a near-threshold call

**Skip wording (#116).** Every FP skip was recorded as a "High-confidence false positive", whatever
the prediction's own risk band, so a skip just under the threshold read as safely as one far below it.

- The reason now opens with a phrase fixed per stored band — `Likely false positive (low risk)`,
  `Uncertain skip (medium risk)`, `Below FP threshold (high risk)`, or
  `Below FP threshold (risk band unknown)` — followed by `probability P < threshold T`. The API's band
  string is never copied into the reason.
- The labeling run summary adds `of which not low risk: N` under `Skipped LLM`, and the
  `daily_labeling` workflow carries it into its report and notification as `fp_skipped_not_low`.
- Which articles are skipped is unchanged. Routing or queueing medium-band skips is not taken here
  and is owned by #166 (#142's exploration sample is related but not band-keyed). Existing rows
  keep their wording. `skip_reason` is documented as text, not a filter key (`docs/DATABASE.md`).
  Recorded as D024.

### 2026-09-26: A drift check that could not assess a core column says so

**Offered versus assessed (#105).** The Evidently path read metrics by name, so a column whose
metric came back under a different name was dropped with no record, and the check could report
healthy over a subset of the columns it listed as checked. A core column constant at the same value
in both frames also passed as healthy there, because `ks` returns a finite p-value of 1.0 for it.

- Every column offered to the Evidently report is now either assessed or recorded in
  `columns_skipped` with a reason. New reasons: `no metric returned` (no recognised metric came
  back), `no comparable values` (the core input checks below), and `not in reference` for a
  `brand_*` column the reference lacks, which was previously recorded nowhere on this path.
- Core columns on the Evidently path now go through the same input checks as the legacy path:
  the per-column sample floor after the NaN drop, and the same constant in both frames.
- **Verdict change, both paths:** an offered core column that was not assessed makes the check
  indeterminate (exit 2), not only a check with no core column assessed. A core column absent from
  the reference stays record-only in `columns_missing_from_reference`. A `brand_*` shortfall stays
  record-only; `brand_drift_score` stays `0.0` when no brand column was assessed, alongside
  `brand_assessed_count` of `0`.
- A metric that names no requested column is ignored rather than assessed as a column called
  `"unknown"`. Recorded as D023.

### 2026-09-25: What a drift check assessed reaches the run archive

**Coverage fields (#104).** `DriftReport.details` recorded what a check assessed, but the
machine-readable summary did not carry it. So the workflow context, report, alert and run archive
could not tell a partial assessment from a whole one.

- `src/mlops/monitoring.py` defines `COVERAGE_KEYS` (`columns_assessed`, `columns_skipped`,
  `columns_missing_from_reference`, `metrics_unreadable`) and `OFFERED_KEY` (`columns_checked`).
  Every report `check_drift` returns now carries all five, including the no-reference,
  sample-floor and no-common-columns returns. An empty value means that measurement ran and found
  nothing; `null` means it did not run on that path, or was not recorded.
- Every summary `print_summary_json` prints carries all five. The drift workflow starts each
  classifier's context with them as `null` and copies them in from the summary, so they reach its
  report and run archive. The console summary prints a NOTE when coverage is partial, on any
  verdict, and a `degraded` alert includes the fields that name something not assessed. A field of
  an unexpected type is left out of the NOTE and the alert rather than failing the run.
- The fields are a record, not a verdict input. They are not required in the summary, and
  partial coverage does not change the verdict (#105). Recorded as D022.

### 2026-09-25: A drift reference excludes the default comparison window, and a gated-off EP check notices EP running

**The reference window (#97).** `--create-reference` built a trailing window ending "now", so it
contained the comparison window the next drift check would read. Nothing recorded which window a
reference came from.

- `create_reference_dataset()` builds `[end - days, end)`. By default `end` is the start of the
  default comparison window, `DEFAULT_DRIFT_WINDOW_DAYS` ago (`src/mlops/config.py`). That constant
  is now also the default for every drift window (`monitor_drift.py --days`, `check_drift`,
  `run_drift_analysis`, `run_monitor_drift` and the workflow's `drift_days`). A check run with a
  longer `--days` can still overlap the reference.
- `--exclude-recent-days N` and `--reference-end-date YYYY-MM-DD` move the end, and
  `--create-reference` prints the resolved window. The window is enforced on each row's timestamp
  for both the database and the file-log source, so a row on the boundary belongs to one window
  only.
- The requested window is stored in the parquet as `attrs["reference_window"]`, which is why
  `pandas>=2.1` is now required. `--reference-stats` reports it.
- Every drift report that loaded a reference carries `reference_window`, `reference_observed` and
  `reference_overlaps_current`, in `details` and in the machine-readable summary. The drift
  workflow copies them into its context, so they reach its report and run archive. A reference
  written before this change reports `reference_window: null`. An overlap that could not be
  measured is `null`, never `false`. An overlap is recorded, and it does not change the verdict.

**The EP skip (#96).** With `AGENT_EP_DRIFT_ENABLED=false`, the EP check reported `skipped` whether
or not EP was making predictions, and `skipped` never fails a run. The skip now counts `ep`
predictions in the drift window through `count_predictions()`. That function raises on failure
instead of returning 0, and it runs with a connect and a statement timeout.

- Below `DRIFT_MIN_SAMPLE_SIZE`, the check stays `skipped`, and a nonzero count is named in the
  reason.
- At or above the floor, the check is `unknown`: the run fails, and the error names the count and
  the flag to set.
- If the count could not be taken, the check is `unknown`.

The flag still decides whether the check runs (D008). The default skip reason no longer says no
EP prediction was ever recorded. See D021.

### 2026-09-23: The test suite can no longer write into the real agent run archive

`AgentSettings.history_dir` is the directory `run_audit` reads to decide whether a scheduled job
is still alive. Keeping test runs out of it was left to each agent test module (#124).

**What changed:**

- **`tests/conftest.py` gives every test its own empty agent state dir** (`_isolate_agent_state`,
  autouse), and clears the in-memory state of the `state.state_manager` singleton. It is scoped
  per test rather than per session, so one test's archive cannot make a workflow look alive to
  another test.
- **A `pytest_configure` hook sets `AGENT_STATE_DIR` before `src.agent` is imported**, so the
  import-time `agent_settings` and `state.state_manager` singletons are never built against the
  real `~/.esg-agent`.
- **`tests/test_agent_state_isolation.py` pins both**, using only synthetic workflow names.
- The per-file `history_dir` fixtures are kept. Their docstrings now say which ones are assert
  handles and which are redundant.

D020 in `.claude/specs/decisions.md` records the mechanism and the per-test scope.

### 2026-09-19: A NaN p-value stops counting as evidence of no drift on the Evidently path

`float('nan')` is an instance of `float`, so it passed the Evidently path's unreadable-metric
guard; `nan < threshold` is then `False`, and the column was appended to `columns_assessed` and
counted toward `total_core`/`total_brand`. A column nobody could compute a statistic for was
counted as evidence that it did not drift — the same p=1.0 coercion the comment above that guard
says was removed, arriving by a different route. Evidently 0.7.18 returns `nan` from
`ValueDrift(method="chisquare")` for a column constant at the same value in both frames (#103) —
an input `_categorical_p_value` refuses outright on the legacy path.

**What changed:**

- **A non-finite metric value is skipped, not scored.** `math.isfinite` — not `np.isfinite`, which
  raises on non-numerics and returns `np.bool_` — in its own guard after the readability check, so
  the ordering is structural rather than a positional property of an `or` chain.
- **It is recorded in `details["columns_skipped"]` as `"p-value is not finite"`** — a description
  of what *this* path observed, naming no cause, because a returned scalar cannot tell you which
  cause produced it. **This is not the legacy path's reason for the same input**: that path rejects
  a column constant in both frames at its category check, writing `"one category in both frames"`,
  and reaches its own finite check only for a table it actually ran chi-square on. The two paths
  still do not share a reason vocabulary, and a reader of `columns_skipped` cannot tell which path
  wrote an entry (#136).
- **`details["metrics_unreadable"]` stays narrow** — only values that could not be read — and can
  now be a strict subset of `columns_skipped`. `columns_skipped` is the wider of the two, but not a
  complete inventory: a core column absent from the reference is in
  `columns_missing_from_reference`, and a `brand_*` column absent from the reference is in neither,
  because it never reaches `columns_to_check` (#105).
- **The `total_core == 0` verdict stops naming a cause that did not occur.** Skipping a non-finite
  metric makes that branch reachable on an input where every metric *was* read, so its message is
  now "no core drift metrics were **usable**" rather than "could not be **read**". That string is
  the only report-derived prose that reaches the operator email, the run archive and the CI
  summary — `columns_skipped` reaches none of them until #104 — so the old wording would have
  pointed the reader at a renamed metric when the cause was a constant column.
- **The brand denominator no longer absorbs a skipped column.** `brand_drift_score` was diluted by
  every NaN brand metric, biasing brand drift toward healthy.

**What this does NOT fix, and is not claimed to.** The two drift paths still disagree on the input
that motivates this change. `probability` and `novelty_score` are configured for `ks`, and KS
returns a **finite 1.0** for a column constant in both frames — so the Evidently path still assesses
it, `total_core` is still non-zero, and the verdict is still healthy where `_legacy_drift_check`
calls the same frames indeterminate. Catching that means inspecting the input frames rather than the
returned scalar, which is the "assessed set ≠ offered set ⇒ no verdict" cross-check reserved for
**#105**. Also filed there: `total_brand` can now reach 0 with brand columns offered by a second and
far likelier route than the pre-existing unreadable-metric one, making `brand_drift_score` a
fabricated 0.0.

**This supersedes the closing note of the 2026-09-18 entry below**, which said an unreadable metric
was the only skip reason that can occur on the Evidently path. There are two now, and neither
record is a complete inventory of what went unassessed.

This fix moves no live number today: on the live 7-day window as of 2026-09-19 all 18 offered
columns are still assessed and `columns_skipped` is empty. Verified by running both code arms
against the live database seconds apart — the reports are identical but for their timestamps. That
is a property of the current window against the current reference, not of either alone, and one
quiet week would change it.

### 2026-09-18: The legacy drift path assesses every signal group, and an unmeasured column stops reading as health

`_legacy_drift_check` compared `probability` and `prediction` and nothing else, while
`columns_missing_from_reference` stayed empty because `novelty_score` and the `brand_*` columns
*are* in the reference — they were simply never looked at. A total distributional shift in
`novelty_score` reported as healthy.

**What changed:**

- **All four signal groups are assessed on that path.** `novelty_score` joins the core score by KS
  statistic; `brand_*` columns are assessed per column by chi-square and enter as their own
  component, OR'd into the verdict.
- **Core stays an effect size and brand does not redefine it.** The reported `drift_score` is
  `max(core, brand)` — which is what stops brand-only drift alerting as "score 0.0 exceeds 0.15" —
  so the number can be either quantity, and `details["drift_score_source"]` records which.
  **Adding a term to a max can only raise it, so scores from before this change are not
  level-comparable with scores after it.**
- **No column that could not be measured is counted as evidence of no drift.** All three core
  columns go through one guard; a `brand_*` column the reference cannot answer for, or that the
  chi-square declines to test, is recorded in `details["columns_skipped"]` with its own reason
  rather than scored. `details["columns_assessed"]` records what did produce a reading.
- **Chi-square counts are aligned by label.** A bool-versus-int mismatch indexed positionally, and
  since `value_counts()` sorts by count descending it read the most-frequent category rather than
  the one asked for — returning "no drift" on a total flip.
- **A minimum sample size, with two scopes** (`#94`, `DRIFT_MIN_SAMPLE_SIZE`, default 30). A whole
  frame below the floor — reference and current window checked independently — makes the verdict
  `indeterminate` rather than healthy. A single column below it, counted after its NaN are
  dropped, is skipped and recorded, and the check still returns a verdict.
- **A rare brand column is not filtered out for being rare.** `brand_li-ning` (3 positives in the
  shipped 934-row reference) returns p=1.0 against a quiet week and looks like dead weight in the
  denominator, but it is power-*asymmetric* rather than powerless: three positives in a 73-row
  window take it to p=0.0011. A minimum-expected-cell floor would discard that detection along
  with the dead reading, so none is applied.

Both paths now report `columns_assessed` and `columns_skipped`; neither reaches the machine-readable
summary yet (#104). The two fields are not like-for-like across the paths — on the Evidently path
the only skip reason that can occur is an unreadable metric, and a `brand_*` column absent from the
reference is still dropped there silently. Which of the two paths produced a verdict is still
unrecorded (#136).

### 2026-09-16: A workflow that runs and fails every time is escalated

#73 fails a run with a failed step, #74 fails a run with an unresolved check, and #76 detects a
job that has stopped running. None of them watched a job that keeps running and keeps failing:
every run is correctly archived as failed, and nothing reads archives, so it hides behind a
green light just the same. `run_succeeded()` shipped with #76 and had no production caller;
this is its first.

**What changed:**

- **`archive.consecutive_failures()`** — the peer of `latest_run_per_workflow`: the same
  group-by-workflow reduction over `iter_runs`, reducing to the length of the trailing
  not-succeeded run. Count only; the threshold, the alert and the once-only bookkeeping are
  policy and live in `run_audit`. An unreadable archive raises rather than returning an empty
  result, because "no consecutive failures anywhere" is the silent all-clear this epic is about.
- **Two steps in `run_audit`**, mirroring its existing check/alert split:
  `check_failure_streaks` computes and `send_failure_escalations` alerts under
  `skip_on_dry_run`. Liveness asks whether a job ran; the streak asks whether it kept
  succeeding.
- **"Exactly once" is a carried-forward high-water mark** in the auditor's own archived
  context — reuse of a write that already happens, not a new store. The half that is easy to
  miss: a pass that *suppresses* must carry the mark forward, or the ledger forgets and the
  third pass re-alerts. That defect is invisible to a two-pass test, so the regression test
  spans three.
- **Every exit carries the ledger**, including the `StepFailure`, whose `context` replaces the
  result rather than merging with one. Without that, one transient bad pass re-armed every
  streak in the system.
- **Delivery gates the mark.** Every notifier swallows its exception and returns `False`, so a
  dead host or a rejected key is silent; the mark is left unadvanced and the next pass retries.
  A console-only result — the no-channel-configured default — advances it instead, since
  re-escalating to a console nobody reads on every pass forever is a busy-loop, not a signal.
- **The report tells the truth on both of its surfaces.** A live workflow failing every run
  left `generate_audit_report` rendering "No action needed" *and* archiving
  `all_checked_healthy: true` — this epic's defect committed by the report. Both now carry the
  streak result. A workflow that is stalled *and* failing is paged once, by the stall alert.
- **`AGENT_CONSECUTIVE_FAILURE_THRESHOLD`** (default 2) is parsed at the point of use, so a bad
  value fails the one step that reads it. Validating it in `AgentSettings.__post_init__` raised
  from module scope and stopped every agent workflow — including the auditor meant to notice —
  over a knob one step reads.

Design gates: **D014**, corrected in four places by **D015** after code review.

### 2026-09-14: The run archive is read — a workflow that stops running is now detected

`StateManager._archive_workflow` has always written each terminal run's full state to
`~/.esg-agent/history/`. Nothing read it back. Two failure modes were sitting in data that
was already on disk: a run archived as `completed` while its own record carried a failure
signal, and — the one with no detector anywhere in the system — a workflow that stopped
producing runs at all. #73, #74 and #75 all read a run that *happened*; a job that never
runs writes nothing for them to read, so its silence is indistinguishable from success.

**What changed:**

- **`src/agent/archive.py`** — a reader over the archive, writing nothing and holding no
  state. `iter_runs()` yields runs oldest-first (ordering is contract: #75 needs a
  time-ordered per-workflow sequence), tolerating a malformed record rather than letting one
  bad file blind it, and raising rather than returning empty when the directory itself
  cannot be read. `run_succeeded()` is the shared classifier #75 is to be built on.
- **Extraction is separated from policy.** `failure_signals()` returns *kinded* evidence and
  is deliberately broad, because the one-shot sweep that consumes it is read by a human.
  `run_succeeded()` is a narrow policy over the disqualifying kinds, because #75's automatic
  alerting is to be built on it: it must not read ordinary non-failure context — `alerts_sent: false`,
  `alerts_skipped: true`, `reason: nothing_to_report` — as failure, and it keys on the
  current contract (a failed run, a failed step, a step error, an unresolved verdict) rather
  than on the pre-#73/#74 `<name>_success: false` form, which belongs to archaeology.
- **`src/agent/workflows/run_audit.py`** — the scheduled liveness check, installed by
  `./scripts/setup_cron.sh install-agent`. It reuses #74's `HealthVerdict` rather than
  inventing a third spelling of "could not tell". It runs several times a day, not once:
  the auditor can only report a stall at the moments cron runs it, so its own period is part
  of the detection bound, which is `interval + audit_grace_hours + audit period`. Grace is
  sized for start-time jitter; the audit period is the other half, and both have to be set
  together to get a given latency.
- **A future-dated archive no longer silences a workflow permanently.** A newest run dated
  ahead of now — a clock that moved, a record that did not come from a run — gives a
  negative age, which passes every freshness comparison there is. Left alone, that workflow
  could never be reported stale again: this epic's own failure mode inside the detector
  written for it. It gets its own branch and reports `degraded`, because clamping the age to
  zero would produce the same silence.
- **The auditor refuses a cadence config it cannot audit honestly.** A config where no
  workflow has an expected interval, or where a workflow is both audited and skipped, fails
  the run and alerts instead of archiving `completed` having established nothing.
- **A stalled workflow is `degraded`, not `unknown`** (D012). Mapping it to `unknown` would
  trip `fail_on_unresolved_verdicts` and fail the auditor's own run at the moment it
  *succeeded* at detecting a dead job — making a correct detection indistinguishable from
  the auditor malfunctioning, and leaving a failed status where an alert naming the workflow
  should be. `unknown` is reserved for the case where the archive cannot be read at all.
- **`scripts/audit_archive.py`** — the one-shot retroactive sweep for runs that reported
  success over an embedded failure. Deliberately a script with no schedule: its value is a
  single pass over existing history, and once failures propagate correctly at the source a
  recurring version would mostly re-report the same records. **It lists instances and never
  a rate** — a proportion would need a corpus, and the directory is not one; a list has no
  denominator, and a spurious line is one a reader can dismiss. `--kind` takes only the
  listed signal kinds, so a typo cannot filter everything out and then report a clean
  archive.
- **Two guards turn silent drift into a red check.** Round-trip tests build real
  `WorkflowState` objects, serialize them through `to_dict`, and assert the reader's
  classification — covering `context` as well as `status`, `steps` and `error`, since
  `context` is where #73's and #74's signals live — so a field renamed in `state.py` cannot
  quietly degrade the reader to "sees no signal". And a test asserts every workflow
  `setup_cron.sh` schedules is either in the cadence config or in an explicit skip set, so a
  newly scheduled job cannot end up with no detector.

**Known limits, filed rather than claimed closed:** test-harness archive isolation (#124), and
`history_dir` creating the directory on read, which makes a deleted archive read as an empty
one — it alerts either way, but names the wrong cause (#125).

**What it does not cover, because "liveness check" invites the wrong assumption.** The
auditor is itself a cron job on the same host as the workflows it audits. It detects one
workflow stopping while its siblings keep running — the case it exists for — but during a
total host or cron outage it is down too, and reports the gap on recovery rather than at the
time. A process cannot observe its own absence; closing that gap needs an off-host
dead-man's-switch, which is out of scope. For the same reason the auditor is in its own skip
set. The limitation is stated in the module docstring rather than engineered around.

### 2026-09-11: `backup_db.sh` reports "could not check Docker" distinctly from "container is not running"

`check_container()` ran `docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"`
and printed *"Container '…' is not running"* plus `docker compose up -d postgres` for four
different states: the daemon down, the caller outside the `docker` group, `docker` absent
from `PATH`, and the container genuinely stopped. The remediation is correct only in the
last. Docker's error text still reached the terminal on stderr, but unlabelled and not
attributable to this check — capturing it is what the pipeline prevented. D006 recorded
this construct as "stated, not fixed here" and deferred it to #93.

**What changed:**

- **The pipeline is gone**, replaced by a captured query
  (`listing=$(docker ps --format '{{.Names}}' 2>&1) || status=$?`). That is what allows the
  failing command's own output to be shown under a label, and it removes two further
  hazards in the same construct: `grep` read the container name as a *regex*, so
  `esg.news_db` matched `esgxnews_db`; and under `pipefail` a `grep -q` that matched early
  could `SIGPIPE` `docker ps` and invert the verdict — a hazard #89 introduced here, which
  D006 measured as real but unreachable at this scale.
- **An exit-code contract**, in the script header and in
  [docs/DATABASE.md](DATABASE.md#exit-codes): `2` = a needed query failed, so the state was
  never established (`unknown`); `3` = Docker answered and the container is absent
  (`degraded`). `1` stays generic — naming it for a specific cause would make "backup file
  not found" and "unknown command" report that cause.
- **No guess at the cause on the `2` path.** The script shows the failing command's output
  and offers no remediation, because `docker` exits `1` for both a stopped daemon and a
  permissions problem. An earlier draft of PR #92 printed "Is the Docker daemon running?"
  for every non-zero status, reproducing the misattribution one level down.
- **The `3` path shows the running-container listing** and hedges its hint, because "not in
  the running list" is also what a misconfigured `CONTAINER_NAME` or a different compose
  prefix looks like.
- **Whole-line matching is `[[ ]]` with the name quoted**, which matches it literally.
  Unquoted, a `CONTAINER_NAME` of `*` would glob and match any listing. `grep -qxF` was
  rejected because `-F` reads a newline in the *pattern* as alternative patterns; the
  chosen form is narrower there rather than immune.
- **`status` reports partial results instead of aborting, and covers both of its Docker
  calls.** The second was the quieter defect: `local db_size=$(docker exec … | tr -d ' ')`
  returned `local`'s status rather than the pipeline's and `2>/dev/null` discarded psql's
  reason, so a container that was up while Postgres refused connections printed an empty
  size **and exited 0**. `status` now keeps the on-disk facts, says the size could not be
  determined, and exits the specific code. The size is validated by *shape* rather than
  non-emptiness, because folding stderr into the capture can otherwise weld a warning onto
  the number and render it as a fact.
- **The failure branches now have tests.** Before this the branch had none, so the one
  verdict the script got right was the one nothing checked.

### 2026-09-09: The health verdict becomes a shared contract with a first-class escalation path

#71 introduced `HealthVerdict` (`healthy | degraded | unknown | skipped`) and wired it into
`drift_monitoring`. It was shared in name only: `src/agent/health.py` had exactly two importers —
the drift workflow and its test — and the step that turns an unresolved verdict into a failed run
was hand-rolled inside that workflow, which said so in its own docstring ("This is a bridge. Once
#74 gives verdicts a first-class escalation path in the base runner, it should be deleted"). Each
of the four remaining adopters (#77, #78, #79, and the shell-side #93) would otherwise have written
its own third state.

**What changed:**

- **`health.py` gains the subject-agnostic operations** — `verdict_of` (absent/`None`/unrecognised
  coerce to `unknown`), `summarize` (aggregate), `unresolved` (the gate's predicate). The
  signal→verdict *mapping* stays per-workflow: drift keeps `_VERDICT_BY_EXIT_CODE`, because a
  labeling or export check has nothing to do with drift's exit codes. D008 phrased this boundary as
  "enum only"; D010 revises the phrasing and keeps the invariant it was protecting.
- **`fail_on_unresolved_verdicts()` in `workflows/base.py`** builds the terminal gate any workflow
  can register. It returns `StepFailure` rather than raising, making it the first production adopter
  of #73's contract: the same FAILED outcome through the same `_finalize()`, plus the payload on
  `StepState.result` that #75/#76 will read, minus a traceback that describes nothing.
- **`drift_monitoring`'s bridge is retired** onto it. The step's registered **name** is unchanged,
  and the failure wording is preserved verbatim, so nothing an archive reader might match on moves.
- **`summarize` is non-vacuous by construction.** `all_checked_healthy` is "at least one check ran
  and every check that ran passed", never `all(...)` over the non-skipped checks — `True` for an
  empty sequence, which would report a run that checked nothing as healthy. That invariant already
  shipped inside drift; putting it in the shared helper is what stops the next adopter writing the
  vacuous form. #95 stays open for the run-level half.
- **`HealthSummary` is a `TypedDict`, not a dataclass**, and everything the gate writes to the
  context is a primitive. The state file is written with `yaml.dump` and read with
  `yaml.safe_load`, so a richer object serializes cleanly and then fails to load on the *next* run,
  landing in `StateManager._load`'s catch-all `except Exception` — which resets every workflow's
  state. The test for this exercises a real `StateManager` save→load round trip, because that is
  the path production actually takes; asserting on `yaml.safe_dump` instead would test a function
  the agent never calls. (An earlier draft justified it by claiming `safe_dump` would have *passed*
  on the object that breaks — measured, it raises `RepresenterError` on a dataclass, a `NamedTuple`
  and an enum member, so it would have caught them.)
- **The aggregate helpers normalize their input rather than comparing it by identity.** Verdicts
  are stored as `.value` strings, so the natural call — read them out of a context and aggregate —
  handed `summarize()` strings, which matched no `is` branch: every subject counted as *checked*,
  and a run whose only other check was skipped reported healthy. One shared `as_verdict()` now
  holds the coerce-unrecognised-to-`unknown` rule and `verdict_of`, `summarize` and `unresolved` all
  route through it, so an unrecognised spelling — including a future one from a non-Python
  consumer — fails safe instead of reading as a passing check.
- **The gate's payload is a `TypedDict`** (`UnresolvedVerdictReport`), for the same reason
  `HealthSummary` is one. Its shape had been described in prose, and the prose had drifted. Both
  paths return the whole shape, so the archive carries the same keys whether a run passed or failed.
- **Subjects are validated as `str` at construction; reason values are coerced at read time.** The
  asymmetry is deliberate — a subject comes from the workflow author and a wrong one is worth
  refusing outright, while a reason is whatever was in the context at runtime.

- **The contract is documented as a contract** — `docs/AGENT.md` gains a Health Verdict Contract
  section beside the Step Failure Contract, listing the four canonical *string* values so a
  non-Python consumer (#93) binds to the same spellings, and `health.py` finally appears in the
  module tree.

**Also fixed:** an archived run written before the vocabulary existed had no test proving it still
loads. It does, and it does not acquire a healthy reading it never earned — the free-text
"all classifiers healthy" in an old archive still resolves to `unknown`.

**Why `health.py` stays an import leaf:** `workflows/__init__` eagerly imports every workflow
module **and `drift_monitoring` already imports `health`**, so had the gate lived in `health.py`
(importing `workflows.base`), `import src.agent.health` would fail **today** — the existing adopter
alone closes the loop, with no second one required. A test pins the direction by parsing `health.py`
for any import out of the `agent` package, which catches a lazy in-function import too.

See [D010](../.claude/specs/decisions.md) for the full decision record.

### 2026-09-08: A step that reports its own failure now marks the workflow FAILED

`Workflow._execute_step()` marked a step FAILED only when its handler *raised*. A handler that
caught its own error and returned a dict was recorded COMPLETED, so `run()`'s "all steps completed"
test passed and the run archived `status: completed, error: null`.

The run archive under `~/.esg-agent/history/` holds runs of exactly that shape: archived
`status: completed` with `error: null`, carrying a `*_success: false` context key, and **no step
recorded FAILED** — which is the mechanism itself. They are concentrated in `drift_monitoring`,
whose instance `2f30ab2` (#71, the commit before this one) has already closed; the remainder are in
`daily_labeling` and `website_export`, the latter predating that workflow's own terminal raise.

**No counts are quoted here deliberately.** The archive is not a stable corpus to measure against:
the test suite writes into the same directory, under production workflow names as well as synthetic
ones, so any figure is stale on the next test run and is inflated by artifacts that look like
scheduled runs. Earlier drafts of this entry quoted such figures and were wrong three times. The
case for fixing this in the base runner does not rest on a rate in any event — it is forward-looking:
five stories are about to bind to this contract, and the alternative is a fourth hand-rolled
terminal raise.

**What changed:**

- **`StepFailure(error, context)`** — a handler can now signal failure through its return value.
  The base runner marks the step FAILED and the run FAILED. Raising still works unchanged.
- A returned failure **does not halt** the loop, matching what a failure dict does today. That is
  what an aggregate-then-notify terminal step depends on; downstream steps guard on context flags.
- **One `_finalize()`** turns step outcomes into a workflow verdict, called from `run()`,
  `resume()` and both `except` branches. `resume()` previously had no **non-exception** failure
  branch: it completed the run when every step had completed and did nothing otherwise, so a
  resumed run carrying a failed step stayed RUNNING and was never archived (the archive is written
  only by `complete_workflow`/`fail_workflow`). A resumed step that *raised* was always caught and
  failed by its `except`, so that gap was **latent, not live** — nothing on `main` could produce a
  FAILED step without an exception escaping to that handler. `StepFailure` is what would have made
  it reachable.
- **A FAILED step beats a pause.** `_finalize` fails and archives even when the workflow is PAUSED,
  if any step failed. Without this, a `StepFailure` followed by any pausing step reported `paused`
  with a null error, wrote no archive, and exited 0 — the same defect class this change removes,
  reachable as soon as a workflow with an approval step adopts the contract.
- **`WorkflowState.error` echoes the real step errors** instead of the bare "Not all steps
  completed", truncated per step in the summary; the full text stays in `step.error`. A run where
  one step returns a failure and a later one raises now reports both.
- **A step name missing from persisted state no longer kills the finalizer.** `resume()` loads
  state written by an earlier process, so a step added since that run started has no record;
  indexing it raised `KeyError` from inside `_finalize` — including from the `except` handler that
  calls it — which would have left the run RUNNING and unarchived.

**Not changed:** no member was added to `WorkflowStatus` — `unknown`/`check_failed` is a health
verdict, not a lifecycle state (#74). The hand-rolled terminal-raise workarounds are **not**
migrated here; tests demonstrate the shapes re-expressed via `StepFailure`, and the migration
belongs to #74/#77/#78.

**There are three such workarounds, not two:** `website_export.send_error_notification`,
`daily_labeling.send_notification`, and `drift_monitoring.fail_on_unknown_verdict` — the last added
by #71 in `2f30ab2`, the commit immediately before this one. Only `model_training` has none. (This
entry and D009 first said `drift_monitoring` had none, a sentence inherited from #73's body, which
was written before #71 landed and was not re-checked against the tree.)

Worth recording, because it changes what one of those workarounds is worth:
`daily_labeling.send_notification` raises only when *every* notification channel fails. It says
nothing about whether labeling worked — so a failed labeling run whose report was delivered archives
as `completed`. It is not a guard for this defect class, though #73's issue body treats it as one.

Decision record: `.claude/specs/decisions.md` D009. Issue #73.

### 2026-09-07: A failed drift check no longer reports "all classifiers healthy"

FP drift monitoring failed on 223 of 232 scheduled runs since 2026-01-17, and on 219 of those the
workflow simultaneously logged `No action needed - all classifiers healthy` and exited 0. (The
issue's 221/230/217 were measured on 2026-09-05; these are the same logs re-counted on
2026-09-07.)

It produced a real verdict at least once -- **2026-01-19**, drift score 0.1315 -- so
"never produced a valid result" was wrong; #71's own title says "worked once". A second run,
2026-01-23, completed without a failure line but recorded `fp_drift_score: 0.0`, which is exactly
the value both fabricating paths emit; the script's stdout was never archived, so **whether it
measured anything cannot be determined** and it is not counted as a verdict here. Of the nine runs
with no failure line, the other seven are June 2026 `uv` DNS failures that never reached Python
(the #51 class), which fail loudly and are not this defect.

**Why a failure looked like health.** Four defects compounded, each of which turned a missing
signal into a benign one:

- `data/reference/fp_reference.parquet` was written 2026-01-17, before `novelty_score` existed.
  `_evidently_drift_check` guarded the novelty *stats* block on `current_data` alone and then read
  `reference_data["novelty_score"]`, raising `KeyError: 'novelty_score'`. This can only have been
  the cause from **2026-01-25**, when `novelty_score` was added to `classifier_predictions`
  (commit `4c17395`). It cannot explain the six earlier failures: three of those logged other
  causes (`Evidently not installed`, a missing `uv`) and the remaining three (01-21, 01-22, 01-24)
  logged an empty message, so **their cause is not recoverable from the logs** -- that being
  defect 2 below. **Three** stats reads had that asymmetric shape,
  not one; `novelty_score` is simply the one that fired, because a reference sharing only
  `brand_*` columns would have died on `reference_prob_mean` first.
- The script printed `Error running drift analysis: {e}` to **stdout** and returned 1, while the
  workflow logged the command's **stderr** -- producing 220 log lines reading
  `drift check failed: ` with nothing after the colon, out of 224. The 4 non-empty ones name
  causes that never reached the analysis (`Evidently not installed`, a missing `uv`).
- Exit 1 meant *both* "drift detected" and "the analysis raised", and `ScriptResult.success` is
  `exit_code == 0`, so the workflow could not tell them apart and fell back to scraping the
  human-readable report. `evaluate_drift_results` then read
  `context.get("fp_drift_detected", False)` and the report step read
  `context.get("fp_healthy", not context.get("fp_drift_detected", False))` -- with both keys
  absent, `not False` is **True**.
- The EP check ran against a classifier with **zero predictions, ever**. Two empty frames compared
  to each other returned `drift_detected=False` and passed vacuously.

**The rule the fix is built on:** a missing value never resolves to healthy. Concretely:

- `DriftReport` gains a typed `indeterminate` field, set wherever nothing was measured -- on
  **both** the Evidently and the legacy paths, the latter being the one taken by default
  (`EVIDENTLY_ENABLED` defaults to false, and Evidently's absence silently falls back to it). A
  verdict that was never produced is now distinguishable from one that was produced and was
  clean.
- A three-value exit-code contract (`src/mlops/exit_codes.py`): `0` no drift, `1` drift detected,
  `2` indeterminate. Drift detected is non-retryable -- it is a result, and before this it was
  retried with exponential backoff before being reported.
- Errors go to stderr with a traceback; the workflow logs the **tail** of that stream, since a
  traceback's diagnosis is at its end (the lesson of #81, same runner).
- `HealthVerdict` (`healthy | degraded | unknown | skipped`) in `src/agent/health.py`. It is
  deliberately **not** a `WorkflowStatus` member: a health verdict is not a lifecycle state, and
  archives carrying `status: unknown` would need migrating.
- The workflow derives its verdict from the exit code, not from scraping stdout; `_parse_drift_output`
  is deleted. A run whose exit code claims a verdict but whose summary is missing or inconsistent
  is treated as `unknown` -- a health claim with no evidence behind it is not a health claim.
- EP is skipped explicitly behind `AGENT_EP_DRIFT_ENABLED` (default off) with a stated reason.
  A config gate rather than a row count: EP-on-hold is a governance decision and zero predictions
  is only its symptom.
- A terminal `fail_on_unknown_verdict` step marks the workflow FAILED when any verdict is not
  explicitly healthy/degraded/skipped -- including absent. It runs *last* so the summary is printed
  and the alert sent first. It is a bridge, to be removed once #74 gives verdicts a first-class
  escalation path (D008).
- The FP reference is regenerated over 90 days (934 rows, complete `novelty_score`, plus the brand
  columns the old file lacked).

Also: a column present in the current data but missing from the reference is now logged as *not
assessed* and recorded in the report details, so fixing the crash does not leave a partial
comparison silently reported as a whole one.

Four further instances of the same class were found by review *inside this fix* and closed here:

- **A missing reference dataset used to answer itself.** `check_drift` split the current window in
  half on `FileNotFoundError` and compared the halves -- which agree by construction, so it always
  read as "no drift", with nothing recording that there was no baseline. Now indeterminate;
  `--create-reference` is the way to establish a baseline. This is **latent**, not live: it needs a
  classifier that has predictions and lacks a reference, and today `fp` is the only one with
  predictions and its reference is tracked. It goes live when EP resumes.
- **`drift_score` did not match the detection that reported it.** `drift_detected` reads core drift
  *or* brand drift, but the report carried the core score alone, so brand-only drift alerted with
  "score 0.0 exceeds 0.15". Now `max(core, brand)`, with both kept in the details.
- **An unreadable Evidently metric counted as "no drift".** Coercing a missing value to `p=1.0`
  made it both non-drifting and a contributor to the metric count, so the "nothing was readable"
  guard could not fire. Now skipped and recorded.
- **The CI summary printed "✅ Healthy" for an unreadable report.** Every `jq` returns an empty
  string on a truncated or malformed file, which matched no branch and fell through to the healthy
  default. Reproduced before fixing. Also, `|| echo DRIFT_DETECTED=true` reported exit 2
  ("could not assess") as drift; replaced with a `case` on the real exit code.

And `alerts_sent` now means *delivered*: both notification helpers return one bool per channel, and
every channel could fail while the step still recorded success.

Follow-ups filed rather than folded in: #94 (minimum sample size), #95 (vacuously-healthy when
every check is skipped), #96 (a forgotten EP flag leaves EP dark), #97 (the reference window
overlaps the window it is compared against), #99 (an unguarded `--output` write turns a disk error
into "drift detected"), #100 (`_to_builtin` type gaps), #101 (nothing consumes the new
`CHECK_INDETERMINATE` CI output).

### 2026-09-06: A failed pg_dump no longer records a good backup

`scripts/backup_db.sh` ran `pg_dump | gzip > "$PATH"` under `set -e` with no `pipefail`. A
pipeline reports its *last* command's status, so a `pg_dump` that died mid-stream was masked by
`gzip` exiting 0: a truncated archive was written, "Backup created successfully" was printed,
rotation ran, and `list`/`status` reported the partial file as the latest good backup. The same
shape on the restore path printed "Restore completed successfully!" over partially-loaded data.

**The second half, which `pipefail` alone does not fix.** The `if [ $? -eq 0 ]` handlers were
unreachable -- by two different routes, and only one of them is a `set -e` abort. When `pg_dump`
died the pipeline reported `gzip`'s 0, so `$?` was read, was 0, and the *success* branch ran; when
`gzip` itself failed the pipeline was non-zero and `set -e` aborted before `$?` could be read. The
first is the case this fix is about. Either way the `else` -- including the `rm -f "$DAILY_PATH"`
cleanup -- was dead code, so adding `pipefail` on its own would only make the failure louder while
leaving the truncated file on disk. Each of the three pipelines is now the `if` **condition**,
which is exempt from `set -e`, so the cleanup branch actually runs.

Also: the pre-restore safety copy aborts the restore and removes its partial file rather than
proceeding; the `ls *.sql.gz | awk` listing is guarded with `|| true`, the only *top-level*
pipeline `pipefail` would newly abort; and `BACKUP_SIZE=$(du -h ... | cut -f1)` is guarded with
`|| BACKUP_SIZE="unknown"`. That last one is the subtle site: it is the only plain (non-`local`)
assignment whose *right-hand side is a pipeline* -- other plain assignments exist, but `pipefail`
has nothing to reach in them -- so under `pipefail` a `du` failure would abort inside the success
branch and invert the invariant this change exists to establish: a good archive on disk, a non-zero
exit, no rotation, and the cleanup unreachable in the `else`. The `local var=$(cmd | cmd)` sites in `rotate` and
`status` are unaffected: `local` returns its own exit status, so the pipeline's never reaches
`set -e`.

`check_container`'s `docker ps | grep -q` also changes behaviour under `pipefail` -- it is a change
of *value* rather than an abort, since there the pipeline's status is the branch condition. It is
checked, measured and filed as #93 rather than fixed here. The inversion is a *race*, not a size
threshold: it fires whenever `docker ps` is still writing when `grep -q` matches and stops reading.
Exceeding the ~64 KiB pipe buffer is merely the reliable way to force it. What makes it unreachable
here is that real `docker ps` emits its whole list -- 30 bytes, two running containers -- in one
buffered write and exits before `grep` can close the pipe. Note this is a hazard the change
*introduces*: on `main` that pipeline runs under plain `set -e`, where its status cannot flip the
branch. It is deferred rather than pre-existing, and rewriting it is a behaviour change none of
this issue's acceptance criteria ask for.

Instance 7 of the `silent-success` class (#72), and the only one whose outcome is data loss rather
than a missed alert. Regression tests in `tests/test_backup_db_script.py` stub `docker` and `du` on
`PATH` to force a mid-pipeline failure, asserting both non-zero exit **and** no leftover archive -- a test
asserting only the exit code passes against a fix that leaves the partial file. (#89)

### 2026-09-05: Stop the labeling retry from erasing a run's results

The `daily_labeling` report for 2026-09-05 read `0 processed / 0 labeled / 0 failed`
for a run that had labeled 5 articles, skipped 6, deduplicated 1 and failed 1.

**Mechanism.** One article (`e6ae677f`) failed with `Failed to parse LLM response`.
`label_articles.py` returned `0 if not stats.errors else 1`, so a single bad article
failed the whole script. The agent runner read exit 1 as a total failure and retried
the identical command — but labeling consumes the rows it selects, so the retry found
nothing pending, exited 0 in 2.25s, and its empty stdout replaced the real numbers.
`check_labeling_quality` then derived `error_rate` from those zeros, which made
`high_error_rate` unreachable on exactly the runs that had failures. The `labeling_runs`
row held `status='partial'`, `articles_processed=12` the whole time; nothing read it.

Present in **13 of the last 230 daily runs (~6%)**: 20260118, 20260123, 20260210,
20260211, 20260212, 20260225, 20260307, 20260417, 20260419, 20260420, 20260423,
20260617, 20260905.

**Changes (issue #81):**
- `scripts/label_articles.py` returns a distinct exit code (`2`) when the batch is
  spent — some articles reached a terminal status and none are left pending, so a
  retry can only erase the result. `src/labeling/exit_codes.py` holds the contract;
  the runner accepts code 2 as final via `non_retryable_exit_codes`. Exit `1` still
  means "a retry still has articles to work through" and keeps its retries (#51).
  The decision reads `articles_processed` (terminal, spent) against
  `articles_left_pending` (raised before any status update, still retryable) — the
  two are tracked separately because they have different bases.
- `labeling_runs` gained `articles_labeled`, `articles_skipped`,
  `articles_false_positive`, `articles_failed`, `articles_deduplicated` and
  `articles_left_pending` (migration `007_labeling_run_outcomes.sql`), so a run row
  describes itself. `check_labeling_quality`, `generate_report` and the LLM analysis
  read those columns instead of scraping stdout, and report which source they used.
  A dry run writes no run row, so stdout remains the fallback.
- Only rows with `completed_at` set are summed. A row still `running` was written by
  a process killed mid-flight (the 1800s subprocess timeout), and its zeros are the
  absence of a result rather than a result. The window is bounded at both ends so a
  concurrently started labeling run is not attributed to the workflow.
- Quality metrics carry `partial_failure`, which fires on a run that did work *and*
  errored even when the error rate is under the 10% threshold (1/12 was), and
  `metrics_degraded`, which fires when a non-dry run produced no usable run row.
  Both now reach the emailed notification, not just the console summary.
- The runner logs the **tail** of stderr on failure, not the first 500 characters.
  Tracebacks are at the end; the head captured only the startup banner, so the
  original diagnosis had to be reproduced by hand.
- LLM pricing moved to one table in `src/labeling/config.py`. Spend came from the
  database ($1/$5 per MTok) while the FP savings estimate came from stdout ($3/$15),
  so a report could claim it saved more than it spent. Model-aware pricing is #54.

The parse failure that triggered this is #82; replacing prose-JSON parsing with
structured output is #83. Historical `labeling_runs` rows keep `0` in the new
columns — the breakdown was never persisted and cannot be reconstructed.

**Migration:** `psql $DATABASE_URL -f migrations/007_labeling_run_outcomes.sql`

### 2026-09-05: Recover LLM responses that quote the article verbatim

Article `e6ae677f` failed labeling with `Failed to parse LLM response`. The model had
copied a quoted passage straight out of the article into an evidence excerpt:

```
"I think the store expansion will slow down," Morningstar analyst David Swartz said, ...
```

The article's opening quote mark merged with the JSON string opener, leaving a bare
`"` after `slow down,`. JSON ends the string there and chokes on ` Morningstar`.
`_fix_json` only repaired trailing commas and unquoted keys, so the whole response
was discarded. Evidence excerpts are verbatim article text, which makes this the
malformation most likely to recur.

**Changes (issue #82):**
- `_escape_interior_quotes` walks the document tracking string state. A quote not
  followed (past whitespace) by `,` `}` `]` `:` or `"` is interior text and gets
  escaped; otherwise it closes the string.
- `_recover_json` tries that repair alone before the full `_fix_json`. The regex
  passes are not string-aware — the unquoted-key pattern rewrites `, revenue:` inside
  a string value — so they are a fallback, which recovers documents the combined pass
  destroyed.
- Parse failures log the text around the error position. The first failure is logged
  against the model's original output, since repairs shift every offset after the
  edit and a window from repaired text can point at parser-introduced damage.

**Why `"` is a terminator.** Valid JSON never places two strings side by side, so
including it costs nothing on well-formed input. Excluding it made `["a" "b"]` — a
dropped comma — escape both inner quotes, merge the two excerpts into one corrupted
string, and *validate*, sending a garbled excerpt to the published feed. Failing to
parse is recoverable; silently rewriting an excerpt is not.

A quote that is both interior and followed by one of those characters (`"He said
"yes", loudly."`) still defeats the heuristic. It stays unparseable rather than
parsing wrongly. Structured output, which removes the class, is tracked in #83.

### 2026-07-01: Migrate labeling model to Claude Haiku 4.5 (cost downgrade)

Migrated the labeling model from Claude Sonnet 4.6 (`claude-sonnet-4-6`) to Claude
Haiku 4.5, pinned to the dated snapshot `claude-haiku-4-5-20251001` for
reproducibility (labels persist `model_version`). Motivation: cost — Haiku 4.5 is
~67% cheaper ($1/$5 vs $3/$15 per MTok), shares the Sonnet 4.6 tokenizer family
(no token-inflation penalty), and still supports `temperature=0` (the determinism
lever the scorecard relies on).

**Why not Sonnet 5:** its ~30% tokenizer inflation erased the introductory
discount (net *more* expensive than 4.6 after the intro window ends 2026-08-31)
and it rejects non-default `temperature` with a 400 — removing determinism.
Evaluated and rejected in favor of the Haiku cost-downgrade.

**Validation (issue #53):** a retrospective contrastive eval
(`scripts/eval_model_migration.py`) re-labeled 162 articles against the Sonnet 4.6
/ v1.9.0 baseline. Results: **0.0% newly-labeled rate** (no scorecard-inflation
risk — critical, since the FP/EP pre-filters are disabled so the labeler is the
only junk gate), **0 parse/truncation failures**, **93.9% exact sentiment
agreement** (≥ 4.6's 92.4%), and outcome disagreements dominated by Haiku
*correctly* rejecting brand-collision / financial / marketing false positives that
4.6 mislabeled. Statistical power on positives is low (30 labeled, 1 human
anchor), compensated by a **post-flip drift-monitoring window**.

**Changes:** new prompt version **v1.10.0** (byte-identical text to v1.9.0, model
only), promoted to production; all five Sonnet 4.6 call sites swapped to Haiku
(labeling — eval-gated; agent analysis, workflow-learning, experiment reflection —
ungated, low-stakes). Reusable model-migration skill tracked in #54; Allbirds
corporate-pivot labeling decision-boundary deferred to #55.

### 2026-06-01: Fix Jekyll build failure from mojibake control characters in feed

The website's GitHub Pages "Deploy site" build began failing with
`_data/esg_news.json: control characters are not allowed at line 1 column 1
(Psych::SyntaxError)`. Jekyll parses `_data/*.json` with its YAML parser (Ruby
Psych), which rejects C1 control characters (U+0080–U+009F).

**Root cause:** Scraped article text contained Windows-1252 smart punctuation
(’ “ ” —) stored as raw C1 control bytes — *mojibake* introduced when
`newspaper` misdetected a page's charset. This pre-existing data problem was
*unmasked* by the same-day prettier-JSON change (below): the old `json.dump`
default escaped non-ASCII as `\uXXXX` (harmless to YAML), whereas
`dumps_prettier` emits raw UTF-8, so the C1 bytes reached the committed file.

**Fix (defense-in-depth):**
- New shared `src/data_collection/text_normalize.py` (`normalize_text`,
  `repair_mojibake`, `find_illegal_chars`) repairs mojibake via `ftfy` and
  strips YAML-illegal control characters. Idempotent; used at every layer.
- **Ingest:** the scraper and `Database.upsert_article` normalize content,
  title, and description before storage.
- **One-time repair:** `scripts/repair_text_encoding.py` (`--dry-run`) repairs
  existing rows in `articles`, `article_chunks`, `brand_labels`, and
  `label_evidence`.
- **Export guard:** `export_website_feed.guard_feed_data` repairs any residual
  control characters in the assembled feed (and Atom fields) just before
  serialization, logging a non-blocking warning (with article id + field path)
  whenever it has to — a signal that ingest-time normalization missed a case.
- **Validator:** `website_export.validate_export` now counts articles correctly
  for the dict-shaped feed (previously always reported 0) and YAML-parses the
  feed (PyYAML mirrors Jekyll's Psych) so a build-breaking feed fails validation
  and blocks the push instead of shipping silently.

### 2026-06-01: Prettier-compatible JSON feed export

The website feed JSON is now emitted in Prettier's formatting directly by the
generator, fixing a `prettier --check` CI failure on the GitHub Pages repo that
began 2026-05-28.

**Root cause:** `export_website_feed.write_json` always used
`json.dump(indent=2)`, which expands every array (including single-item arrays)
onto multiple lines. Previously the `website_export` cron masked this by running
`npx prettier --write` before committing. The 2026-05-27 worktree hardening
(commit `b14994f`) moved the cron into a dedicated `-feed` git worktree that
lacks `node_modules`, so Prettier could no longer resolve the
`@shopify/prettier-plugin-liquid` plugin declared in `.prettierrc` and silently
failed (warning-only), committing the raw multi-line JSON.

**Fix:** `write_json` now serializes via `dumps_prettier`, a small encoder that
reproduces Prettier's JSON output (printWidth 150, flat containers when they
fit / break otherwise, `{ }` brace spacing, raw UTF-8, exponent normalization).
Validated byte-for-byte against Prettier 3.1.1 and 3.8.3 over the full
production feed. The now-redundant `npx prettier --write` step was removed from
the `website_export` workflow.

### 2026-02-11: Scorecard History Storage

Added database storage for daily scorecard snapshots, enabling historical trend analysis and brand performance tracking over time.

**New tables:**
- `scorecard_snapshots` - Daily snapshot metadata (period, article counts, dedup settings)
- `scorecard_brand_scores` - Per-brand scores with category breakdown, rank, and medals

**New module:** `src/scorecard/`
- `ScorecardDatabase` class with methods for saving and querying scorecard history
- Query methods: `get_brand_score_history()`, `get_medal_history()`, `get_deduplication_stats()`

**Integration:**
- `website_export` workflow now saves scorecard to database after each export
- Step is skipped in dry-run mode
- Uses upsert semantics (safe to re-run on same day)

**Key design decisions:**
- Only brands with labeled articles during the period are stored (not all 50 tracked brands)
- Full brand coverage analysis can be achieved by joining with `brand_labels` table
- All category scores stored (E, S, G, D) plus total, rank, and medal status

**Migration:** `psql $DATABASE_URL -f migrations/006_scorecard_history.sql`

**Query examples:** See `queries/scorecard_queries.sql` for trend analysis, medal history, etc.

### 2026-01-27: Domain Blacklist for Data Collection

Added ability to block low-quality news sources from data collection.

**New features:**
- `BLOCKED_DOMAINS` list in `src/data_collection/config.py`
- `is_blocked_domain()` helper function in `collector.py`
- Articles from blocked domains filtered during API collection
- `articles_blocked_domain` stat tracked in `CollectionStats`

**Initial blocklist:** `openpr.com` (AI-generated market reports with no real journalism)

**To add a blocked domain:** Edit `BLOCKED_DOMAINS` in `src/data_collection/config.py`

### 2026-01-26: Sustainability Scorecard for Website

Added a "Sportswear Sustainability Scorecard" to the ESG news website, ranking brands based on recent news sentiment.

**New features:**
- Scorecard calculation in `scripts/export_website_feed.py`
- Article deduplication using sentence embeddings (all-MiniLM-L6-v2)
- Top 3 performers (positive scores only) with medal badges
- Back 3 performers (negative scores only)
- Category breakdown per brand (E, S, G, D)
- Date range filter on website (7/14/30 days, All, custom)

**Scoring:** Positive=+2 pts, Neutral=+1 pt, Negative=-1 pt

**CLI options:**
- `--no-scorecard` - Skip scorecard generation
- `--scorecard-period-days N` - Custom period (default: 14)
- `--no-dedupe` - Disable article deduplication
- `--similarity-threshold N` - Custom similarity threshold (default: 0.75)

### 2026-01-20: Cross-Encoder Reranking for Evidence Quality

Integrated cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to improve evidence matching quality. The reranker jointly encodes (excerpt, chunk) pairs for more accurate relevance scoring than bi-encoder embeddings.

**New features:**
- `src/labeling/reranker.py` - CrossEncoderReranker class with lazy model loading
- `rerank_score` and `match_method` columns in `label_evidence` table
- Website export sorts evidence by `rerank_score` (falling back to `relevance_score`)
- Configurable top-N evidence per category in export (`--top-n-evidence`)
- Backfill script for existing articles: `scripts/backfill_rerank_scores.py`

**Configuration:**
- `RERANK_ENABLED=true` (default) - Enable/disable reranking
- `RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2` - Model to use
- `RERANK_TOP_K=10` - Candidates to rerank per excerpt
- `RERANK_WEIGHT=0.6` - Weight for combined score: `(1-w)*initial + w*rerank`

**Migration:** `psql $DATABASE_URL -f migrations/004_rerank_scores.sql`

### 2026-01-16: Expanded Stock Article Classification Guidelines

Clarified criteria for distinguishing between `false_positive` (pure metrics) and `skipped` (substantive content) for stock/finance articles. See [LABELING.md](./LABELING.md#stock-article-classification) for detailed guidelines.

### 2026-01-14: Clarified is_sportswear_brand Policy for Stock Articles

`is_sportswear_brand` is about **substantive content**, not just identity:
- `true` → Article has substantive content (products, business news, strategy, analyst commentary with reasoning)
- `false` → Brand refers to something else OR pure stock metrics only (no substantive content)

---

## 2025

### 2025-12-29: MLOps Improvements

Added `src/mlops/` module: MLflow tracking, Evidently drift detection, webhook alerts, daily monitoring cron job.

### 2025-12-29: FP Classifier Batch API

Optimized to batch API calls (N articles → 1 call). Fixed Docker deployment issues.

### 2025-12-28: FP Classifier Pre-filter Integration

FP classifier as optional pre-filter: articles with probability < threshold marked `false_positive`, skip LLM.
- `FP_CLASSIFIER_ENABLED=true`, `FP_SKIP_LLM_THRESHOLD=0.5`
- Migration: `psql $DATABASE_URL -f migrations/002_classifier_predictions.sql`

### 2025-12-26: Added skipped_at Timestamp & Tangential Brand Mention Guidance

Added `skipped_at` column for tracking. Updated prompts to identify false positives for tangential brand mentions (biographical, stock-only, incidental references).

Migration: `ALTER TABLE articles ADD COLUMN skipped_at TIMESTAMP WITH TIME ZONE;`
