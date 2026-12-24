# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Interaction Preferences

- Explain trade-offs between alternative approaches before committing to one
- Push back if the proposed approach seems suboptimal — suggest a better path
- Flag assumptions being made, especially about intent, scope, or constraints

## Development Workflow

This project uses a branch-based workflow. Do NOT commit directly to main.

1. Work should reference a GitHub issue. Create one if none exists: `gh issue create`
2. Create a feature branch: `git checkout -b <type>/<issue-number>-<description> main`
3. Branch prefixes: `feature/`, `fix/`, `docs/`, `refactor/`
4. Make commits on the branch (imperative mood: "Add...", "Fix...", "Update...")
5. Push and create a PR: `git push -u origin <branch>` then `gh pr create`
6. CI must pass before merging (runs full test suite)
7. Squash merge: `gh pr merge --squash --delete-branch`

See [CONTRIBUTING.md](CONTRIBUTING.md) for full details.

## Failure Postmortems

Incidents are logged to `social/postmortems/` (gitignored via the existing `social/*` rule).
The ledger feeds blog posts and interview prep, so entries are written to be candid — that is
why they stay out of the public repo.

**Trigger — the only rule that keeps this cheap:** write an entry when the fix required
**changing your mind about the cause**. Not every bug. A fix that went the way you expected
teaches nothing; that is a `docs/CHANGELOG.md` entry, not a postmortem.

**Write it the same day**, from the issue and PR text, which already contain most of it. The one
field that cannot be reconstructed later is *what I believed that was wrong* — memory discards it
first, and it is the point of the exercise.

**A candidate is not a post; a claim is.** One incident is a bug report. Entries bind
`instance-of:` to a claim in `social/postmortems/claims.md`, and a claim becomes write-ready at
`MIN_INSTANCES` = 2. A claim with one instance is recorded and waits.

Three independent axes, do not collapse them: `subsystem:` is where it broke
(`ingestion · labeling · classifiers · mlops · agent · publication · database · ci · tooling`),
`instance-of:` is what it proves, `signal:` is why it is interesting.

`status:` is the human's field. Nothing else edits it.

Full conventions, field vocabulary, the two-voice split, and the data-provider guardrail:
[social/postmortems/README.md](social/postmortems/README.md).

**Build no machinery for this.** Markdown files in a folder. `src/experiment_log/` is 19 Pydantic
models with a store, tracker, LLM reflection module and CLI, and `data/experiments/` has never
held a single entry — that is the precedent to avoid repeating.

## Project Overview

ESG News Classifier for sportswear brands - a multi-label text classification system that categorizes news articles into ESG (Environmental, Social, Governance) categories for 50 sportswear/outdoor brands (see `src/data_collection/config.py` for full list).

## Commands

```bash
# Setup
uv sync                                    # Install dependencies
uv sync --extra dev                        # Install dev dependencies (testing)
cp .env.example .env                       # Create environment file (add API keys)
docker compose up -d                       # Start PostgreSQL + pgvector

# Data Collection (use uv run to execute in venv)
uv run python scripts/collect_news.py                            # NewsData.io collection (requires API key)
uv run python scripts/collect_news.py --source gdelt_gkg          # GDELT bulk GKG files (free, no key needed): each file once, oldest first, every missing file in the live window (#392, D076; apply migrations/011 first); one live run at a time; exit 2 on a failed/refused file, unreadable file list, stale feed, catch-up skip, held live lock or zero-match day
uv run python scripts/collect_news.py --source gdelt_gkg --dry-run --max-files 4  # Files it would read and articles it would save; writes no rows (apply 011 first, #408)
uv run python scripts/collect_news.py --source gdelt_gkg --backfill --start 2026-09-28 --dry-run  # #394, D079: files below the live window to read, a measured sample, candidate estimate (likely high) and slow-case scrape time; writes no rows
uv run python scripts/collect_news.py --source gdelt_gkg --backfill --start 2026-09-28 [--end YYYY-MM-DD] [--max-files N]  # Read them (ends at the oldest live file); own lock, never the live one; no scrape; re-invoke to resume; wrap in timeout; owner's sequence in docs/COLLECTION.md#backfill-394-d079
uv run python scripts/collect_news.py --dry-run --max-calls 5    # Test without saving
uv run python scripts/collect_news.py --scrape-only              # Only scrape pending articles

# Article Labeling (requires ANTHROPIC_API_KEY and OPENAI_API_KEY)
uv run python scripts/label_articles.py --stats                  # View labeling statistics
uv run python scripts/label_articles.py --dry-run --batch-size 5 # Test without saving
uv run python scripts/label_articles.py --batch-size 10          # Label batch of articles
uv run python scripts/label_articles.py --article-id UUID        # Label specific article

# Label Corrections (after /review-labels)
uv run python scripts/fix_label.py show <article-id>              # View article details + content
uv run python scripts/fix_label.py update <id> --status skipped   # Correct labeling status
uv run python scripts/fix_label.py update <id1> <id2> --status skipped  # Batch update
uv run python scripts/fix_label.py update <id> --status skipped --manual  # A human ruling: store the status's human marker as the reason (--clear-reason empties it, #234)
uv run python scripts/fix_label.py statuses                       # List valid statuses
uv run python scripts/triage_no_brand_content.py --dry-run        # #227, D044, D047: stored rows whose scraped text names none of their brands outside a cookie notice, by status; exclusions counted by reason, possible hand moves and eval-case articles listed by id
uv run python scripts/triage_no_brand_content.py                  # Move them to unlabelable (back up first: the manifest data/no_brand_triage_<UTC>.jsonl, written before committing, holds prior statuses and reasons and label counts, not the labels)

# Contrastive Prompt Evaluation (before promoting a labeling prompt, D036)
uv run python scripts/compare_prompts.py --baseline v1.14.0 --candidate <next> --case-file prompts/labeling/eval_cases/product_and_stability.json --case-file prompts/labeling/eval_cases/owner_rulings_192.json --case-file prompts/labeling/eval_cases/owner_rulings_232.json --case-file prompts/labeling/eval_cases/owner_rulings_289.json --sample-size 100 --most-brands 10 --human-rulings --dry-run  # Selection + worst-case cost, no API call; --case-file repeats (#230); drop --dry-run (and set --max-cost) to run

# Backfill Relabel (#192, D039; apply migrations/009 first)
uv run python scripts/backfill_relabel.py --dry-run               # Cohort by arm, exclusions, cost bounds; no API call, no write
uv run python scripts/backfill_relabel.py --limit 50 --max-cost 5 # Relabel through the pipeline (pre-filter, novelty, dedup bypassed); --max-cost caps spend over every tagged run
uv run python scripts/backfill_relabel.py --report                # Prior -> current status by arm, content types, failed, still unjudged (skipped again vs retried)
uv run python scripts/backfill_relabel.py --mode 245-relabel --dry-run  # #245, D041: rows stored under an earlier prompt than production (labeled first); same flags, its own tag and spend
uv run python scripts/backfill_relabel.py --mode 248-relabel --dry-run  # #248, D046 §5: of those, negatives typed retail_only/mention_only, then skips with a financial judgment and no business/product one; not yet judged under production; its own tag, spend and report (prior content types, every row now labeled)
uv run python scripts/backfill_relabel.py --mode 293-relabel --dry-run  # #293: old-era skips (before 2026-02-01) with no reason or the 2026-01-11 batch reclassification's; free-text corrections left out as possible hand moves; its own tag, spend and report
uv run python scripts/backfill_relabel.py --mode 300-relabel --dry-run  # #300: the early free-text skip corrections 293-relabel leaves out (before 2026-03-01); the owner reviews the disagreements

# Digest Data Pack (Sportswear Sustainability Review, #311, D052)
uv run python scripts/build_digest_pack.py --dry-run              # 14 days ending yesterday (UTC): funnel, thin categories, story groups to check, below-min-n brands; writes nothing
uv run python scripts/build_digest_pack.py                        # Write data/digest_packs/drafts/<end>.json (gitignored); --start/--end, --trend-days (default 91, each at least the window), --min-n (default 5), --force
# A pack is published only when the post PR commits it as data/digest_packs/<end>.json on main; the next issue compares against that file

# Digest Draft (prompt prompts/digest/, #312, D053; needs ANTHROPIC_API_KEY)
uv run python scripts/draft_digest.py --pack <pack> --trend-days 91 --dry-run   # Request summary, worst-case cost and any refusal a real run would make; no call, no write; --trend-days only when the pack holds several tables
uv run python scripts/draft_digest.py --pack <pack> --previous-pack <prev> --trend-days 91 --max-cost 0.5  # Write social/drafts/<end>-sustainability-review.raw.md (gitignored); the version pins model/max_tokens/effort and its view (D054)
uv run python scripts/draft_digest.py --from-draft social/drafts/<draft>.raw.md --max-cost 0.5  # Regenerate: same request from the frontmatter, refused on any hash mismatch

# One issue end to end: the /sustainability-review skill (#313, D056), which runs these
uv run python scripts/digest_issue.py predecessor --end YYYY-MM-DD   # Previous issue's pack from origin/main's tree -> data/digest_packs/drafts/main-<its end>.json, with its --min-n/--trend-days; refused on a failed fetch or an overlapping window; 'none' for the first issue
uv run python scripts/digest_issue.py check --draft <draft-or-post> [--pack <pack>] [--write-input <file>] [--context]  # Links and quotes against the pack: a quote must be verbatim (whole words, in order) in a linked article's excerpt stored under a brand that both the excerpt and the paragraph name; quote marks, URLs, link syntax, raw HTML or entities it cannot account for, inside quotes and link text too, are reported as unparsed (fails closed); Liquid tags, kramdown attribute lists, extensions and `$$` math anywhere after the frontmatter (except inside a chart block) are reported by file line (#337); chart blocks must equal what the pack generates (CHART, #359); on a view-4 file the brand sections are read from one reader, refs.sections (SECTION, #361: structure, tag lines, text after a paragraph's last citation, citations of articles not labeled for the section's brand, a quote's excerpt not stored under the section's brand naming it, indented code lines, and in the body above `## Sources` inline links, fake citations, backticks and three tildes in a row (code fences)) and each brand chart must sit in its section (CHART); from `## Sources` to the end a view-4 file must be exactly what render writes, the methods footer byte for byte with nothing after it (LAYOUT, #335, D068; block contents are REFS and CHART's); a quote holding a quotation of its own, or dropping quotation marks its excerpt holds, is a finding in every view; an unquoted run of 8 or more words that a window article's title, description, lede or excerpt, or a positive item's title, holds verbatim is reported per sentence with its citation key, field and URL (COPY, #370, D070); the order is src/digest/postcheck.py's check_text, which tests/test_posts_frontmatter.py also runs on committed digest posts; --context (reads the DB) shows each flagged excerpt's article passage and nearest brand mention; a post must record the pack's digest_pack_sha256; exit 0/1 findings/2 refused
uv run python scripts/digest_issue.py card --pack <pack> --trend-days <digest_trend_days> --out posts/images/<slug>/og-card.toml [--force]  # The issue's OG-card brief from its pack (#343, #365, D069): the funnel chart's counts and the count after near-duplicate removal, then each window brand with its ESG items in this issue, each a figure the post states; render with tooling/render-og-card.py
uv run python scripts/digest_issue.py render --draft <raw.md> --out <working copy>  # A view-4 raw draft (v0.3.0 onward, the reply JSON) to its working copy (#360, D065): headline and owner-note comments, chart pairs, brand row, brand sections with tags and numbered citations, Sources, footer; refuses an existing --out
uv run python scripts/digest_issue.py refs --pack <pack> --post <post or working copy> [--write]  # Number citation tokens by first citation and write the Sources list and brand row (#360, D065); check reports REFS for what it would change
uv run python scripts/digest_issue.py charts --pack <pack> --post posts/<post>.md [--write] [--preview <file.html>]  # The issue's charts (#359, D064): inline SVG from the pack between <!-- digest-chart: <id> --> markers (funnel, weekly, brand:<Brand>); trend table and pack hash from the post's frontmatter; --preview shows them on the site's light and dark backgrounds and at a phone's width; check reports CHART for a missing or differing chart

# Export Training Data
uv run python scripts/export_training_data.py --dataset fp -o data/fp_training_data.jsonl  # False positive classifier data, to the file the fp notebooks and train.py read by default; retrain.py reads its --data (excludes classifier-only negatives, unjudged skips, keyword-sweep negatives and #289's FM relabel stratum by default, which shifts the class balance: read the printed by-source breakdown; every record carries label_source, see docs/LABELING.md#fp-label-provenance)
uv run python scripts/export_training_data.py --dataset fp --include-classifier-labels  # Also --include-unjudged-skips, --include-rule-labels, --include-spot-check-strata (#289's FM stratum, EXCLUDED_STRATA): put one excluded cohort back
uv run python scripts/export_training_data.py --dataset fp --attested-before YYYY-MM-DD  # Owner-attested tier: keep classifier-only negatives skipped before the date; weaker than per-article review, label_source stays fp_classifier
uv run python scripts/export_training_data.py --dataset esg-prefilter  # ESG pre-filter data
uv run python scripts/export_training_data.py --dataset esg-labels     # Multi-label ESG data

# FP Census (#155 PR1): second opinion on the classifier-only FP negatives; reads the DB, writes nothing to it; writes data/fp_census_<model>.jsonl, and with --queue its _queue.jsonl and _queue_design.json
uv run python scripts/fp_census.py --dry-run                  # Cohort by band and month + worst-case cost; no API call
uv run python scripts/fp_census.py --max-cost 60              # Sonnet 5.5, effort medium by default; the cap counts every record in the file; a re-run calls again only articles whose last call got no reply
uv run python scripts/fp_census.py --queue                    # Checks records against the live cohort (--partial), disagreement rates, review queue + design file (--force to replace); no API call

# ML Classifier Training & API
uv run python scripts/train.py --classifier fp                 # Train FP classifier
uv run python scripts/train.py --classifier ep                 # Train EP classifier (EP is on hold, with no production version and no committed artifact, #180; needs models/ep_training_config.json from the ep2 notebook, and none is committed)
CLASSIFIER_TYPE=fp uv run python scripts/predict.py            # Start FP API (port 8000)
CLASSIFIER_TYPE=ep uv run python scripts/predict.py            # Start EP API (port 8000; needs an EP artifact in models/; EP is on hold, with no production version and no committed artifact, #180)

# Testing
uv run pytest                              # Run all tests
uv run pytest -v                           # Run with verbose output
uv run pytest --cov=src                    # Run with coverage report
RUN_DB_TESTS=1 uv run pytest tests/test_database.py  # Run database tests (requires PostgreSQL; CI runs every RUN_DB_TESTS test against a pgvector service, #258)
RUN_MODEL_TESTS=1 uv run pytest tests/test_deduplication.py  # Run opt-in tests that download the real sentence-transformer model (network)

# Scheduled Collection (cron)
./scripts/setup_cron.sh install            # Set up both cron jobs (NewsData 4x daily; GDELT bulk path hourly at :35 under a 50-minute wall clock, scripts/cron_scrape.sh, #393, D077)
./scripts/setup_cron.sh status             # Check cron status
./scripts/setup_cron.sh remove             # Remove both cron jobs

# Cross-Encoder Reranking Backfill
uv run python scripts/backfill_rerank_scores.py --dry-run    # Preview backfill
uv run python scripts/backfill_rerank_scores.py              # Run backfill
uv run python scripts/backfill_rerank_scores.py --batch-size 100  # Custom batch size

# Database Backup
./scripts/backup_db.sh backup              # Create a new backup
./scripts/backup_db.sh list                # List available backups
./scripts/backup_db.sh status              # Show backup status and disk usage

# MLOps - Drift Monitoring
uv run python scripts/monitor_drift.py --classifier fp --from-db              # Production drift check (7 days)
uv run python scripts/monitor_drift.py --classifier fp --from-db --html-report  # Generate Evidently HTML report
uv run python scripts/monitor_drift.py --classifier fp --from-db --create-reference --days 90  # Regenerate reference (do this after any change to a column the drift check reads: CORE_DRIFT_COLUMNS from classifier_predictions, and brand_* derived from articles.brands_mentioned via TRACKED_BRANDS); ends where the comparison window starts

# MLOps - MLflow (when MLFLOW_ENABLED=true)
uv run mlflow ui --backend-store-uri sqlite:///mlruns.db  # Start MLflow UI (http://localhost:5000)

# Model Registration
uv run python scripts/register_model.py --classifier fp --version v2.7.0  # Register in MLflow
uv run python scripts/register_model.py --classifier fp --bump minor --update-registry  # Auto-version (from the highest registered version; an existing name is refused, D033)
uv run python scripts/promote_model.py --classifier fp --version v2.4.0 --pointer-only  # Move the production pointer to an existing version whose bytes are in models/ (refused for a version with no recorded pipeline_sha256)

# Website Feed Export
uv run python scripts/export_website_feed.py --format both \
  --json-output /home/fdpearce/Documents/Projects/git/github_pages/frederick-douglas-pearce.github.io/_data/esg_news.json \
  --atom-output /home/fdpearce/Documents/Projects/git/github_pages/frederick-douglas-pearce.github.io/assets/feeds/esg_news.atom

# Blog posts: Sportswear Sustainability Review (posts/, #310; spec and owner setup: posts/README.md)
npm ci && npm run format:check                                  # Prettier gate on posts/, pinned to the Pages site's versions
python3 tooling/check-og-cards.py                               # Every dated post's OG card resolves (og-card-guard.yml)
python3 tooling/check-humanizer-pass.py                         # Every dated post records humanizer_pass (humanizer-guard.yml)
python3 tooling/check-site-build.py posts/<post>.md --site <pages>/_site --log <build log> --config <pages>/_config.yml  # Each post in a built copy of the Pages site (site-build-check.yml, #342): page at its permalink, title, og:image, digest markup
uv run tooling/render-og-card.py posts/images/<slug>/og-card.toml  # Render a card from its brief (Inkscape on PATH)
python3 tooling/publish-to-pages.py posts/<post>.md --posts-dir <pages>/_posts --assets-dir <pages>/assets/img --source-repo sportswear-esg-news-classifier --dry-run  # What pages-sync would write

# Agent Orchestrator
uv run python -m src.agent list                    # List available workflows
uv run python -m src.agent run daily_labeling      # Run daily labeling workflow
uv run python -m src.agent run drift_monitoring    # Run drift monitoring workflow
uv run python -m src.agent run website_export      # Run website export workflow
uv run python -m src.agent run run_audit           # Audit the run archive for stalled workflows
uv run python scripts/audit_archive.py             # One-shot sweep: runs that reported success over a failure
uv run python -m src.agent run model_training      # Run model training workflow (pauses for notebooks)
uv run python -m src.agent run daily_labeling --dry-run  # Dry run (no side effects)
uv run python -m src.agent continue model_training # Resume paused workflow after notebooks
uv run python -m src.agent status                  # Show workflow status
uv run python -m src.agent history                 # Show workflow history
./scripts/setup_cron.sh install-agent              # Install all agent cron jobs
./scripts/setup_cron.sh status                     # Check cron status

# Workflow Learning (record workflows to generate Agent Skills)
uv run python -m src.workflow_learning start "workflow-name"        # Start recording session
uv run python -m src.workflow_learning start "workflow-name" -d "description"
uv run python -m src.workflow_learning stop                         # Stop recording session
uv run python -m src.workflow_learning list                         # List all sessions
uv run python -m src.workflow_learning show <session-id>            # Show session details
uv run python -m src.workflow_learning analyze <session-id>         # Analyze and generate skill
uv run python -m src.workflow_learning analyze <session-id> --skill-name "custom-name"
uv run python -m src.workflow_learning analyze <session-id> --refine "skill-name"  # Refine existing skill with new recording
uv run python -m src.workflow_learning delete <session-id>          # Delete a session

# Experiment Log CLI (knowledge base queries + decision recording)
uv run python -m src.experiment_log heuristics --classifier fp                     # Look up learned heuristics
uv run python -m src.experiment_log record-decision --classifier fp \
  --experiment-id EXP_ID --phase feature_engineering \
  --trigger "NER features not contributing" --chosen "remove_ner" \
  --reasoning "F2 unchanged with NER"                                              # Record a decision
uv run python -m src.experiment_log update-heuristic --classifier fp \
  --trigger "NER features not contributing" --success true                          # Update heuristic outcome
```

## Status Reporting & SQL Queries

For collection/labeling status reporting, see [docs/COLLECTION.md](docs/COLLECTION.md#status-reporting).

SQL query examples in `queries/` folder: `collection_queries.sql`, `labeling_queries.sql`, `article_queries.sql`, `evidence_queries.sql`, `scorecard_queries.sql`

## Architecture

### Data Collection Pipeline (`src/data_collection/`)
- `config.py` - Settings, brands list, keywords, blocked domains, and API configuration
- `api_client.py` - NewsData.io client (httpx, one retry on transport or 5xx) with OR-grouped query generation
- `scraper.py` - Full article text extraction with language detection; skips a scrape whose text names none of the article's brands outside a cookie notice (#227, #273)
- `brand_match.py` - Brand patterns (`brands_in_text`; `collection_brands_in_text` over the stricter `COLLECTION_PATTERNS` for the bulk GDELT path, #390) and the brand test `brands_in_article_text`, which leaves out a cookie notice (#273, D047), shared by the scraper and `scripts/triage_no_brand_content.py`; a lowercase "on running"/"on cloud" and "lining" are not brand mentions (#397, D073)
- `database.py` - PostgreSQL operations with SQLAlchemy; `newest_published_first`, the order of both pending queues (scrape and labeling, #394, D079)
- `models.py` - SQLAlchemy models (Article, CollectionRun, GkgFile, ArticleChunk, BrandLabel, BrandJudgment, LabelEvidence, LabelingRun)
- `collector.py` - `NewsCollector` orchestrates NewsData collection + scraping with in-memory deduplication and domain filtering; counts failed calls by class and fails a run whose every call failed (#387); the module-level `filter_articles`, `save_articles` (a savepoint per article; a unique violation counts as a duplicate), `scrape_pending` (each article's update committed on its own, #393, D077) and `run_lifecycle` are shared with the bulk path (#392)
- `fetch_failures.py` - `FetchFailure` (`rate_limited`, `http_error`, `transport`, `parse`, `checksum`) and `FetchResult`, what one client fetch or GKG file returned (#387, D072; `checksum` and `dropped`, #390, D074); `SOURCE_UNITS` (the run-source vocabulary: `newsdata`, `gdelt_gkg`, and `gdelt` for rows from the DOC API deleted in #393, and each one's fetch unit), `RUN_MODES`, `GKG_SOURCE` (re-exported by `gkg_parser`) and `SourceRunMetrics`, one run's fetch counts as `collection_runs` stores them (#391, D075)
- `gkg_parser.py` - `parse_gkg_file`: one GDELT GKG 2.1 zip from memory to `ArticleData` records, brands matched in the title and the extracted-names lists with `brand_match.COLLECTION_PATTERNS`, provenance and the matchers that matched in `raw_response`; pure (#390, D074)
- `gkg_feed.py` - `GkgFeed`: GDELT's GKG file list (`lastupdate.txt`, the tail of `masterfilelist.txt` by Range requests, `since(max_bytes=, start_bytes=)` for a backfill's longer reach; a malformed GKG line refused) over HTTPS with the host pinned and TLS verified, and one file's download into memory, uncompressed, capped at its listed size, within a deadline, retried once on transport or 5xx, never `parse` (#392, D076)
- `gkg_collector.py` - `GkgCollector.collect`: one live bulk GDELT run (`--source gdelt_gkg`) under the live advisory lock: plan the files (`plan_run`: listed files with no `gkg_files` row in the live window, plus `failed` live rows capped at a quarter of the run), claim, download, parse, filter and save each in one transaction with its `gkg_files` row, judge completed UTC days (`days_to_judge`), scrape; run errors exit 2 (#392, D076 and its amendment); `GkgCollector.backfill`: the files below the live window through the same per-file path, `run_mode='backfill'`, its own lock, `plan_backfill`, `backfill_days_to_judge`, no scrape (#394, D079)

**Domain Blacklist:** Low-quality or AI-generated content sources are blocked via `BLOCKED_DOMAINS` in `config.py`. Articles from blocked domains are filtered during collection and tracked in `CollectionStats.articles_blocked_domain`.

### Labeling Pipeline (`src/labeling/`)
- `config.py` - Labeling settings, Claude prompts, ESG category definitions
- `models.py` - Pydantic models for LLM response parsing
- `chunker.py` - Paragraph-based article chunking with tiktoken token counting
- `embedder.py` - OpenAI embedding wrapper with batch processing
- `labeler.py` - Claude wrapper for ESG classification
- `messages.py` - `messages_request` and `reply_from_response`: the one Messages API request builder for every caller of a `LABELING_MODELS` model (labeler, daily analysis, digest draft; #312)
- `classifier_client.py` - HTTP client for FP/EP classifier APIs
- `evidence_matcher.py` - Links evidence excerpts to chunks via similarity matching
- `reranker.py` - Cross-encoder reranking for improved evidence quality
- `pipeline.py` - Orchestrates FP pre-filter → chunking → embedding → labeling → reranking

### Prompt Versioning (`prompts/labeling/`)

```
prompts/labeling/
├── registry.json          # Version registry with metadata
├── v1.0.0/ through v1.15.0/
    ├── config.json, system_prompt.txt, user_prompt.txt (v1.12.0 onward also reply_schema.json, D037)
```

**To update prompts:** Create new version directory → Update files → Add the version to registry.json → Run `scripts/compare_prompts.py` and judge the report against D036 → Promote it by setting registry.json's `production` (the runtime prompt; `LABELING_PROMPT_VERSION` overrides it). Production is v1.14.0 (v1.13.0, itself v1.12.0's per-brand content type under a reply schema, D037, with the owner's rulings from #192's review, #230, D040, plus the owner's rulings from #232's spot-check and a tightened `financial`, #248, D046), evaluated against v1.13.0 on `claude-haiku-5-5` at effort medium; v1.13.0 and v1.12.0 are superseded; v1.11.0 failed its eval (#215) and was never promoted; v1.15.0 (#290, D049) states #289's rulings and #282's whole-article sale-listing criterion and failed its eval against v1.14.0, so it stays an unpromoted candidate kept as the record

### Scripts (`scripts/`)
- `collect_news.py` - CLI for NewsData.io/GDELT data collection
- `label_articles.py` - CLI for LLM-based article labeling
- `export_training_data.py` - Export labeled data for ML training (JSONL format)
- `build_digest_pack.py` - The digest data pack: one deterministic JSON per Sportswear Sustainability Review issue (#311, D052; `src/digest/pack.py`)
- `digest_issue.py` - The `sustainability-review` skill's helpers: `predecessor` (the previous pack from `origin/main`) and `check` (links and quotes against the pack, `src/digest/claims.py`) (#313, D056); `card` (the issue's OG-card brief from its pack, `src/digest/card.py`, #343, D060); `charts` (the issue's charts written into the post from its pack, `src/digest/charts.py`, #359, D064)
- `triage_no_brand_content.py` - Move stored rows whose scraped text names none of their brands outside a cookie notice to `unlabelable` (#227, D044, #273, D047)
- `fp_census.py` - Second-opinion census of the classifier-only FP negatives and their review queue (#155 PR1; `src/evaluation/fp_census.py`)
- `backfill_relabel.py` - Relabel #192's backfill cohort, and `failed` rows (#86), through the pipeline under the production prompt (D039); `--mode 245-relabel` relabels rows stored under an earlier prompt (#245, D041); `--mode 293-relabel` the old-era unattributed skips (#293); `--mode 300-relabel` the early free-text corrections (#300)
- `train.py` - Unified training script for FP/EP classifiers (with MLflow integration)
- `predict.py` - Unified FastAPI service for all classifiers
- `retrain.py` - Retrain models with version management
- `register_model.py` - Register models in MLflow without retraining
- `monitor_drift.py` - Monitor prediction drift with Evidently AI
- `export_website_feed.py` - Export labeled articles as JSON/Atom feeds

### MLOps Module (`src/mlops/`)
- `config.py` - MLOps settings from environment variables
- `tracking.py` - MLflow experiment tracking wrapper
- `monitoring.py` - Evidently-based drift detection
- `reference_data.py` - Reference dataset management
- `alerts.py` - Webhook notifications for Slack/Discord

### Agent Orchestrator (`src/agent/`)
- `config.py` - Agent settings (state dir, email, retries, LLM, run-audit cadence, failure-streak threshold)
- `archive.py` - Reader over the run archive; `run_succeeded()` is the shared run classifier
- `state.py` - YAML-based state management with checkpointing
- `runner.py` - Script execution wrapper with retry logic
- `notifications.py` - Unified notifications (Resend email + webhooks)
- `llm.py` - Claude integration for labeling analysis
- `workflows/` - Workflow definitions:
  - `base.py` - Workflow base class and registry
  - `daily_labeling.py` - Collection check → labeling → quality metrics → reports
  - `drift_monitoring.py` - FP/EP classifier drift detection (report-only; alerts only when a check produces no verdict)
  - `website_export.py` - JSON/Atom feed generation + scorecard history storage
  - `run_audit.py` - Liveness (a workflow that stopped running) and failure streaks (one that runs and fails every time)
  - `model_training.py` - Data export → quality check → pause → comparison → promotion → deploy → experiment finalization
- `__main__.py` - CLI entry point (run, continue, status, list, history)

### Digest Data Pack (`src/digest/`)
- `refs.py` - A view-4 post's numbered references (#360, D065): `citation_keys` (the one key map: `a<n>` window articles, `p<n>` fallback positive items), the `<sup class="digest-ref">` token, generated brand headings, the Sources list and brand row between `<!-- digest-refs -->` / `<!-- digest-nav -->` markers (`fill`, `verify`, `excise`), and the render step's placeholders; `sections`/`section_at`, the one reader of the brand sections between `## What the news said` and `## Sources`, split only at generated brand headings, with structure findings (#361, D067); stdlib only
- `render.py` - A view-4 raw draft (the reply JSON) to its working copy: checks the reply against the pack, writes the post body around it (#360, D065)
- `postcheck.py` - `check_text`, one digest file's mechanical check without I/O, in the order `digest_issue.py check` runs it (charts, citations, the code-written tail from `## Sources` (`layout`, #335, D068), claims with the brand sections `refs.sections` reads and the tag lines `render.tags` writes, placeholders); `tests/test_posts_frontmatter.py` runs it on committed digest posts (#361, D067)
- `changes.py` - Pack checks (`schema_version`, `content_sha256`), `prompt_view` (what the prompt reads) and `trend_changes` between the previous and current pack, computed in code (view 1, #312, D053); `prompt_view_v2` and `trend_levels`, the trend window's gated levels (view 2, D054); `prompt_view_v3`, view 2 with each excerpt marked by whether it names its brand and no pre-dedup sentiment split (view 3, D057); `prompt_view_v4`, the window's articles by citation key with description, lede and excerpts marked per brand, and the window brands with their story groups, no pipeline count (view 4, schema 1.2, D065)
- `claims.py` - The digest's link and quote check against its pack: every quote verbatim (whole words, in order) in a linked article's excerpt stored under a brand that both the excerpt and the paragraph name, and anything quote- or link-like it cannot account for reported as unparsed (#313, D056); Liquid and kramdown syntax reported by file line (#337, D058); on a view-4 file (caller-injected `tag_lines` and `refs.sections`' sections) the brand-section rules, and in every view a quote holding a quotation of its own (#361, D067); article text copied without quotation marks (`COPY`) and a quote dropping its excerpt's quotation marks (#370, D070)
- `charts.py` - The digest issue's charts as inline SVG from its pack (#359, D064): the window's funnel, the trend window's weekly totals (judged, the ESG part in color, window weeks outlined (dashed)) and each window brand's items as marks by category and sentiment, told by shape as well as hue (negative filled square, neutral hollow square, positive circle, mixed half-filled outlined square, named in the legend and caption only on a chart that draws one, #367; window items ringed); a 360-unit canvas shown at most 432px wide so text reads at phone width; `currentColor` for text and outlines so the site's theme toggle reaches them, fixed fills clearing 3:1 on both backgrounds; each figcaption states every number (no `<desc>`); blocks between `<!-- digest-chart: <id> -->` markers, filled (`fill`), checked byte for byte (`verify`, `check_charts`: by `schema_version`, a post on a 1.1 pack holds exactly the expected charts, a draft has its non-empty blocks verified and an empty pair's id checked) and blanked for the claim check (`excise`)
- `card.py` - The digest issue's OG-card brief from its pack, filling `tooling/og-card.digest.toml` (#343, D060; redesigned #365, D069): left, the funnel chart's three labels and counts (`charts.FUNNEL_LABELS`, `charts.funnel_values`) and `dedup.after` as the view-4 methods footer states it; right, each window brand in the post's order with its ESG items in this issue (`charts.brand_window_items`, the count its brand chart caption states), more than six listed as the five with the most and a count; depends on `charts.py`, never the reverse
- `draft.py` - The digest draft's request from a pinned prompt version, its sha256, the raw draft's frontmatter, regeneration checks and the code-written methods footer (#312, D053); `scripts/draft_digest.py` makes the call
- `pack.py` - `load_pack_inputs` (query layer, plain records) and `build_pack` (pure): window, funnel (skips split by `derive_label_source`), deduplicated labeled articles with excerpts, distinct (article, brand, category) tallies with #201's duplicate label rows collapsed and reported, ESG share over judged articles only, trend tables (91 days by default, D063; a pack can hold several) keyed by brand then category with scorecard rank movement, positive items, provenance with the prompt-version flag; schema 1.1 (#358, D063): `story_groups` (the window's articles on one story, similarity 0.70, no label guard), and per trend table `brand_items` (each window brand's deduplicated items, the window's marked) and `weekly` (collected, judged, ESG per week ending Sunday, after near-duplicate removal, nested); every article embedded once per build; `render_pack` writes canonical bytes and `content_sha256` (D052)

### Scorecard History (`src/scorecard/`)
- `dedup.py` - The scorecard's article deduplication (`deduplicate_articles`, `get_article_labels`), shared by the feed export and the digest pack (#311)
- `database.py` - ScorecardDatabase class for save/query operations
- Stores daily scorecard snapshots with brand scores for trend analysis
- Integrated into `website_export` workflow (saves after each export)

### Experiment Log (`src/experiment_log/`)

YAML-based experiment tracking for ML agent learning, following an RL-parallel structure (state → action → observation → reward → reflection).

- `models.py` - 19 Pydantic models (ExperimentEntry, Decision, KnowledgeBase, etc.)
- `store.py` - YAML-based ExperimentStore with CRUD, index, knowledge base management
- `tracker.py` - ExperimentTracker: lifecycle orchestration (create → observe → reward → reflect → complete)
- `reflection.py` - ExperimentReflector: LLM-based reflection on completed experiments via Claude API
- `cli.py` - CLI utilities for replay-time knowledge base queries and decision recording
- `__main__.py` - CLI entry point (`uv run python -m src.experiment_log <command>`)

**CLI commands:** `heuristics` (look up learned heuristics), `record-decision` (save a decision during replay), `update-heuristic` (update outcome counters and confidence).

**Integration with model training workflow:** The `model_training` workflow automatically creates experiment entries at `check_data_quality`, records observations at `compare_models`, and finalizes with reward + optional LLM reflection + heuristic counter updates in the `finalize_experiments` step. All tracking is wrapped in try/except so failures never block the training workflow. Experiment IDs persist in workflow context across pause/resume.

**Data directory:** `data/experiments/{classifier}/exp_*.yaml` with `data/experiments/index.yaml` for quick lookup.

### Workflow Learning (`src/workflow_learning/`)

Records user workflows via Screenpipe and generates replayable Agent Skills using Claude analysis.

- `config.py` - Settings (Screenpipe URL, output directories, analysis model)
- `models.py` - Pydantic models (RecordingSession, ScreenContent, AudioTranscript, WorkflowStep, ExtractedDecision)
- `screenpipe_client.py` - Screenpipe REST API wrapper for screen OCR and audio transcription
- `session_manager.py` - YAML-based session state persistence
- `analyzer.py` - Claude integration for extracting workflow steps and decisions from recordings
- `skill_generator.py` - Generates SKILL.md files with KB lookup directives at checkpoint steps
- `experiment_bridge.py` - Bridges extracted decisions to experiment log (Decision entries + Pattern/Heuristic seeds)
- `__main__.py` - CLI entry point (start, stop, list, show, analyze, delete)

**Prerequisites:** Screenpipe must be running (`screenpipe` command) to record screen content and audio.

**Usage Flow:**
1. Start Screenpipe: `screenpipe`
2. Start recording: `uv run python -m src.workflow_learning start "model-training"`
3. Demonstrate workflow while narrating what you're doing
4. Stop recording: `uv run python -m src.workflow_learning stop`
5. Analyze and generate skill: `uv run python -m src.workflow_learning analyze <session-id>`
6. Review generated skill: `.claude/skills/learned/<workflow-name>/SKILL.md`
7. (Optional) Refine with additional recording: record another session, then `analyze <new-id> --refine "skill-name"`

**Skill Refinement:** Multiple recording sessions can contribute to a single skill. Use `--refine` to merge a new recording into an existing skill — the analyzer preserves existing steps while adding detail or new steps from the new recording. This supports notebook-heavy workflows where a first session captures the overall flow and subsequent sessions add detail about specific cells, metrics, and decision points.

**Notebook-Aware Skills:** When recordings involve Jupyter notebooks, the analyzer generates steps with `tool_type: "jupyter"` that reference `mcp__ide__executeCode` for cell execution, plus checkpoint steps with `success_criteria` and `on_failure` guidance for metric verification.

**Decision Extraction & Knowledge Bridge:** The analyzer extracts structured decisions from narration (e.g., "NER features aren't helping, removing them") as `ExtractedDecision` objects. At analyze time, the `experiment_bridge` module saves these as `Decision` entries in the experiment log and seeds `Pattern`/`Heuristic` entries in the knowledge base. Generated SKILL.md files include KB lookup directives (`uv run python -m src.experiment_log heuristics --classifier {classifier}`) at checkpoint steps so the agent can consult past decisions during future replays.

**Output Directories:**
- Session state: `data/workflow_recordings/sessions/`
- Generated skills: `.claude/skills/learned/`

**Limitations (MVP):**
- Running analyze with same skill name overwrites previous skill
- Refinement requires an existing skill file at `.claude/skills/learned/<name>/SKILL.md`

### ML Classifier Notebooks (`notebooks/`)

**False Positive Classifier (3 notebooks):** fp1_EDA_FE.ipynb → fp2_model_selection_tuning.ipynb → fp3_model_evaluation_deployment.ipynb
- **Registry pointer (`fp.production`), committed artifact and the model served to the labeling pipeline: v2.4.0** (#176). Random Forest with TF-IDF + LSA + NER + proximity + brand features, before v2.5.0 removed the negative_context features (Test F2: 0.986, Recall: 98.8%). The local `fp-classifier-api` container is what the labeling pipeline calls. v2.4.0's pickle needs the `include_negative_context` compatibility default in `FPFeatureTransformer.__setstate__` (D028). v2.5.0 and v2.6.0 stay registered, not production; Cloud Run's last revision is inferred to hold v2.5.0's bytes (#175)

**ESG Pre-filter Classifier (3 notebooks):** ep1_EDA_FE.ipynb → ep2_model_selection_tuning.ipynb → ep3_model_evaluation_deployment.ipynb
- **Registry pointer (`ep.production`): none** (#180, D029). The v1.0.0 record (Logistic Regression with TF-IDF + LSA features, Test F2: 0.931, Recall: 100%) stays in `models/registry.json` as the reference for a retrained EP; its bytes are not in git (#175). On hold, insufficient data for significant improvement
- **Served and committed:** nothing; no EP container or Cloud Run service exists, and no `models/ep_*` file is committed (the unpromoted SVM from `2a14794` was deleted in #180). `ep-classifier-api` is behind the compose `ep` profile; EP is on hold, with no production version and no committed artifact (#180)

**Notebook Standards:** All imports in Setup section, grouped: stdlib → third-party → project modules

### Notebook Utilities
- `src/fp1_nb/` - EDA & feature engineering: data_utils, eda_utils, preprocessing, feature_transformer, ner_analysis, modeling
- `src/fp2_nb/` - Model selection: overfitting_analysis
- `src/fp3_nb/` - Deployment: threshold_optimization, deployment
- `src/ep1_nb/`, `src/ep2_nb/`, `src/ep3_nb/` - Same structure for EP classifier

### Test Suite (`tests/`)
Core tests: test_api_client, test_gkg_parser, test_gkg_feed, test_gkg_collector, test_cron_wrappers, test_scraper, test_collector, test_database, test_chunker, test_labeler, test_embedder, test_evidence_matcher, test_labeling_pipeline, test_deployment, test_explainability, test_mlops_*, test_retrain, test_agent_*, test_scorecard_database, test_experiment_log/*, test_workflow_learning/*, test_integration

### Database Schema
- **articles**: Article metadata + scraped content + labeling_status
- **collection_runs**: Collection run statistics; per run, its source, `run_mode` (`live`/`backfill`) and fetch metrics (attempted, succeeded, failures by class, retried/recovered, articles returned/unparseable/dropped) from migration 010 (#391, D075)
- **gkg_files**: One row per GDELT GKG file the bulk path resolved (`processed`, `refused`, `failed`), committed with the file's articles (migration 011, #392, D076)
- **article_chunks**: Chunked text with embeddings (pgvector)
- **brand_labels**: Per-brand ESG labels with sentiment
- **brand_judgments**: Per-brand content type from the latest LLM reply, on every LLM-decided outcome (v1.12.0+, D038)
- **label_evidence**: Supporting excerpts linked to chunks (rerank_score, match_method)
- **labeling_runs**: Labeling batch tracking (per-outcome counts; `incomplete_replies` from migration 008)
- **classifier_predictions**: ML classifier predictions audit trail
- **scorecard_snapshots**: Daily scorecard metadata (period, article counts, dedup settings)
- **scorecard_brand_scores**: Per-brand scores per snapshot (category scores, rank, medals)

### Environment Variables
```
# Data Collection
NEWSDATA_API_KEY, DATABASE_URL, MAX_API_CALLS_PER_DAY=200, SCRAPE_DELAY_SECONDS=2
GDELT_WALL_CLOCK_SECONDS=3000  # read by cron_scrape.sh from its own environment, not from the project's dotenv file: its own crontab line above the job line, never a prefix on the job line (install-scrape replaces that); the bulk cron run's wall clock (#393, D077)
GKG_MAX_UNCOMPRESSED_BYTES=67108864  # largest unzipped GKG file the bulk parser reads (#390)
GKG_MAX_FILES_PER_RUN=48, GKG_STALE_AFTER_MINUTES=90, GKG_CATCHUP_MAX_DAYS=3  # bulk GDELT run bound (retries at most a quarter, at least one), stale-feed limit, live window in days, 1 to 30 (#392, D076; to be measured in operation, #410)

# Labeling
ANTHROPIC_API_KEY, OPENAI_API_KEY, LABELING_MODEL=claude-haiku-5-5  # production prompt v1.14.0 was evaluated on Haiku 5.5 at effort medium (#248)
LABELING_EFFORT=medium  # output_config.effort, sent only to a model that takes it (Haiku 5.5, #212)
EMBEDDING_MODEL=text-embedding-3-small, LABELING_BATCH_SIZE=10

# FP Classifier Pre-filter
FP_CLASSIFIER_ENABLED=false, FP_CLASSIFIER_URL=http://localhost:8000
FP_SKIP_LLM_THRESHOLD=  # Optional override; unset skips below the served model's threshold (D035)
FP_CLASSIFIER_TIMEOUT=30.0

# Cross-Encoder Reranking (evidence quality improvement)
RERANK_ENABLED=true, RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
RERANK_TOP_K=10, RERANK_WEIGHT=0.6

# MLOps
MLFLOW_ENABLED=false, MLFLOW_TRACKING_URI=sqlite:///mlruns.db
EVIDENTLY_ENABLED=false, DRIFT_THRESHOLD=0.1, DRIFT_MIN_SAMPLE_SIZE=30
REFERENCE_DATA_DIR=data/reference, REFERENCE_WINDOW_DAYS=30
ALERT_WEBHOOK_URL, ALERT_ON_DRIFT=true
AGENT_EP_DRIFT_ENABLED=false  # EP is on hold; see docs/AGENT.md for what the gated check reports

# Agent Orchestrator
AGENT_EMAIL_ENABLED=false, AGENT_EMAIL_RECIPIENT=, AGENT_EMAIL_SENDER=
RESEND_API_KEY=  # Recommended for email (resend.com, 3000/month free)
AGENT_LLM_ANALYSIS=true  # Enable Claude analysis of labeling results
AGENT_LLM_ERROR_THRESHOLD=0.0  # 0.0 = always run, >0 = only if error_rate exceeds
AGENT_LLM_MODEL=claude-haiku-5-5  # Model for the daily LLM analysis only (needs a LABELING_MODELS spec, #252)
AGENT_CONSECUTIVE_FAILURE_THRESHOLD=2  # Escalate after N consecutive failed runs; N<1 fails the check

# Workflow Learning
SCREENPIPE_API_URL=http://localhost:3030  # Screenpipe REST API
WORKFLOW_RECORDING_DIR=data/workflow_recordings  # Session storage
WORKFLOW_SKILLS_DIR=.claude/skills/learned  # Generated skills output
WORKFLOW_ANALYSIS_MODEL=claude-haiku-4-5-20251001  # Model for analysis
```

## ESG Category Structure

- **Environmental**: carbon_emissions, waste_management, sustainable_materials
- **Social**: worker_rights, diversity_inclusion, community_engagement
- **Governance**: ethical_sourcing, transparency, board_structure
- **Digital Transformation**: technology innovation, digital initiatives

Sentiment values: +1 (positive), 0 (neutral), -1 (negative)

## ML Classifier Opportunities

1. **False Positive Classifier** ✅ - Filter non-sportswear brand matches (registry pointer, committed, and served to the labeling pipeline: v2.4.0, Test F2: 0.986; Cloud Run inferred v2.5.0, see #175/#176)
2. **ESG Pre-filter Classifier** ✅ - Identify ESG content before Claude (no registry pointer since #180; v1.0.0 record Test F2: 0.931; not served) — on hold
3. **ESG Multi-label Classifier** - Planned

## Project Phases

1. **Data Collection** ✅ - NewsData.io/GDELT, scraping, PostgreSQL+pgvector
2. **LLM-Based Labeling** ✅ - Claude classification, evidence extraction, embeddings
3. **Model Development** (Current) - FP classifier ✅, EP classifier ✅, ESG multi-label planned
4. **Deployment & MLOps** ✅ - FastAPI, Docker, Cloud Run, drift monitoring

## Deployment

### Docker
```bash
docker build --build-arg CLASSIFIER_TYPE=fp -t fp-classifier-api .
docker run -p 8000:8000 -e CLASSIFIER_TYPE=fp fp-classifier-api
# Or: docker compose up fp-classifier-api   (ep-classifier-api is behind `--profile ep`; EP is on hold, with no production version and no committed artifact, #180)
```

### API Endpoints
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/model/info` | GET | Model metadata |
| `/predict` | POST | Classify single article |
| `/predict/batch` | POST | Classify multiple articles |

### CI/CD
GitHub Actions → Google Cloud Run. Secrets: `GCP_PROJECT_ID`, `GCP_SA_KEY`, `GCP_REGION`

## Blog Publishing (`posts/`, `tooling/`)

The Sportswear Sustainability Review (epic #309) ships posts to the Pages site by merge, with machinery ported from `claude-code-loop` (#310, D050). `posts/README.md` is the spec: frontmatter contract, OG cards at `posts/images/<slug>/og-card.png`, attestations (`humanizer_pass`, `claims_verified`) and the owner setup.
- `tooling/publish-to-pages.py` - Frontmatter transform, OG-card copy, and the shared-namespace guard (refuses to overwrite a target another publisher's sync wrote); stdlib-only
- `.github/workflows/pages-sync.yml` - Publishes from `main` on a push touching `posts/**` or a manual dispatch (a `dry_run` dispatch previews only); refuses a real publish from any other ref, and any publishing run behind a later commit on `main` that changes `posts/` or `tooling/publish-to-pages.py` (#320, D078: the guard fetches `main` itself into `refs/pages-sync/main`, since checkout resets `origin/main` to the run's sha) (`tests/test_pages_sync_guard.py`). Needs the `pages-sync` environment (restricted to `main`) with `PAGES_SYNC_TOKEN`
- PR guards: `og-card-guard.yml`, `humanizer-guard.yml`, `prettier.yml` (path-filtered guards are not required checks; the frontmatter contract runs in `ci.yml`'s `test`)
- `.github/workflows/site-build-check.yml` - Builds the Pages site with the posts in it and checks each post in the built output (`tooling/check-site-build.py`, #342, D071); runs on post PRs (path-filtered) and as `pages-sync`'s `build-check` job, which `sync` needs. No environment, no secrets, no `token:` input on the Pages checkout (the job's read-only `GITHUB_TOKEN`), no job-level `if:`, no `continue-on-error` (`tests/test_site_build_workflow.py`); runs the Pages repo's Gemfile and plugins, threat statement in D071
- The sync commit subject `chore(sync): publish posts from <repo>@<sha>` and author `pages-sync[bot]` are a cross-repo API read by the siblings' guards; the feed export's `Update ESG news feed - <date>` commits are not sync commits
- Licenses: root `LICENSE` (MIT, excluding `posts/`), `LICENSE-prose.md` (CC BY 4.0 for `posts/`); third-party article text and excerpts are licensed by neither. `AI-DISCLOSURE.md` states how the repo and its posts are produced

## Website Feed Export

JSON/Atom feeds for Jekyll/al-folio site. Website repo: `/home/fdpearce/Documents/Projects/git/github_pages/frederick-douglas-pearce.github.io`

### Worktree Setup (one-time)

The `website_export` cron workflow must run in a dedicated git worktree pinned to `main`, separate from any interactive checkout. This isolates unattended pushes from in-progress feature-branch work.

```bash
cd /home/fdpearce/Documents/Projects/git/github_pages/frederick-douglas-pearce.github.io
git worktree add ../frederick-douglas-pearce.github.io-feed main
# Then point AGENT_WEBSITE_REPO_PATH at the new worktree path:
# AGENT_WEBSITE_REPO_PATH=/home/fdpearce/Documents/Projects/git/github_pages/frederick-douglas-pearce.github.io-feed
```

The workflow's first step (`prepare_worktree`) asserts the worktree is on `main` and fast-forward-pulls BEFORE `export_feeds` writes any files (so the FF pull never has to contend with uncommitted feed changes). `commit_and_push` then runs a defense-in-depth branch check, scopes its status check to the two feed paths, and pushes with an explicit `origin HEAD:main` refspec. Any failure causes `send_error_notification` to dispatch an alert and raise, so the workflow ends in `WorkflowStatus.FAILED` rather than masquerading as a clean run. Set `AGENT_WEBSITE_EXPECTED_BRANCH` if your publishing branch is not `main`.

### Export Commands
```bash
# Full export with scorecard (default)
uv run python scripts/export_website_feed.py --format both \
  --json-output ~/website/_data/esg_news.json \
  --atom-output ~/website/assets/feeds/esg_news.atom

# Export without scorecard
uv run python scripts/export_website_feed.py --format json --no-scorecard

# Custom scorecard period (default: 14 days)
uv run python scripts/export_website_feed.py --format json --scorecard-period-days 30

# Disable article deduplication for scorecard
uv run python scripts/export_website_feed.py --format json --no-dedupe

# Custom similarity threshold for deduplication (default: 0.56)
uv run python scripts/export_website_feed.py --format json --similarity-threshold 0.70
```

### Sustainability Scorecard

The website displays a "Sportswear Sustainability Scorecard" ranking brands based on ESG news sentiment over a rolling 14-day window.

**Scoring System:**
| Sentiment | Points |
|-----------|--------|
| Positive (+1) | +2 points |
| Neutral (0) | +1 point |
| Negative (-1) | -1 point |

**Key Rules:**
- Each article contributes **one score per brand per category** (Environmental, Social, Governance, Digital)
- Multiple evidence excerpts per category are for documentation only - they don't add extra points
- **Top Performers**: Top 3 brands with positive total scores (with medals: 🥇🥈🥉)
- **Back of the Pack**: Bottom 3 brands with negative total scores
- A brand cannot appear in both lists

**Article Deduplication:**
Similar news stories from different sources are deduplicated before scoring using sentence embeddings (all-MiniLM-L6-v2, 384-dim). Articles with cosine similarity >= 0.56 are considered duplicates; only the first is counted. This threshold was tuned on 200 labeled pairs to achieve ~92% recall with 73% precision.

**Website Features:**
- Date range filter with presets (7, 14, 30 days, All) and custom date inputs
- Filter by brand, category, and sentiment
- Collapsible evidence sections showing supporting excerpts

**Files:**
- `scripts/export_website_feed.py` - Export script with scorecard calculation
- `_pages/esg-news.md` - Jekyll page template
- `assets/js/esg_news_filter.js` - Client-side filtering
- `_sass/_esg_news.scss` - Scorecard and filter styling

## Changelog

For full changelog, see [docs/CHANGELOG.md](docs/CHANGELOG.md).

**Recent changes:**
- **2026-12-23**: A GKG backfill reads below the live window, and both pending queues are taken newest published first (#394, D079). `collect_news.py --source gdelt_gkg --backfill --start <day> [--end <day>] [--max-files N] [--dry-run] [--sample-files N]` reads the listed files from the start day up to the oldest live `gkg_files` row (exclusive) through the live path's claim, read and save, rows and run `run_mode='backfill'`; it retries only backfill `failed` rows, never reads a stamp with a live row, takes `BACKFILL_LOCK_KEY` (never the live lock), stops after 10 failed files in a row, judges only touched days now complete by listed stamps, and does not scrape (its summary prints the exact pending-scrape count with typical and slow-case times); it never judges the day of a mid-day end. Refused before any run (exit 1): no live row and no `--end`, an `--end` after today or after the oldest live row, a start not before the end, over 120 days, a start over 180 days ago, `--scrape-limit`. The dry run writes nothing and reports the plan, a measured sample's read time and a candidate estimate (likely high) with its slow-case scrape time. `database.newest_published_first` (`published_at DESC NULLS LAST, created_at DESC NULLS LAST, id`, no time-zone conversion) orders the scrape and labeling queues, so live rows go first and `daily_labeling` labels the newest first (owner: a stack); title dedup in a labeling batch keeps the earliest published copy. No cost cap in code: the owner's labeling procedure is in `docs/COLLECTION.md` and D079 §10. #394 stays open until the owner's backfill is scraped and labeled
- **2026-12-22**: The digest funnel caption names Digital and does not call the remainder a judgment (#386, D065 amended). `charts.funnel_caption` (the funnel chart's caption and the view-4 methods footer's funnel) says "environmental, social, governance or digital topics" for the third count, which includes Digital-only articles, and adds "The other <n> were not about the brands, could not be read, or repeated another article's headline." (singular at 1, left out at 0). `charts.funnel_values`, read by the funnel chart, the view-4 footer and the OG card, refuses a pack holding a labeling status the sentence does not describe (outside `charts.FUNNEL_STATUSES`, so `pending` and `failed`), a labeled article outside the third count, or counts out of order, so a pack built while window articles are pending or failed is refused until they are labeled or resolved. The short labels keep "ESG" (`FUNNEL_LABELS`, the OG card, the weekly chart); the pack is unchanged; no committed digest post to re-render
- **2026-12-21**: `pages-sync` refuses a publishing run behind a later change to the publisher's inputs (#320, D078). A new `sync` step, after detect and before the PAT preflight, fetches `main` anonymously and blobless into `refs/pages-sync/main` and refuses when `git rev-list <sha>..refs/pages-sync/main -- posts/ tooling/publish-to-pages.py` is non-empty (naming the newest commit and the count), when `git diff-tree` finds those paths differ (a merge resolution), when the sha is not on `main`, or when the fetch fails; dry runs are exempt; after a refusal, dispatch from `main` (no newer run is promised: a tooling-only change triggers none). It does not read `origin/main`: with `fetch-depth: 0`, `actions/checkout` re-fetches `+<sha>:refs/remotes/origin/main` when `main` has moved. The source checkout now takes `fetch-depth: 0` and `filter: blob:none`. Every publishing run is checked, not only re-runs. A re-run of a run created before this change has no guard. #320's second criterion is amended to the publisher's inputs (owner)
- **2026-12-21**: The GDELT cron runs hourly at :35, not :30 (#410, D077 §1 amended). GDELT lists each GKG file before it serves it, so a run at :30 got a 404 on the newest file in 4 of its first 27 runs (exit 2, `partial`; the next run processed each file). Whether a 404 on the newest file should stop being a run error waits for #410's count at :35. **The owner reinstalls the job** (`./scripts/setup_cron.sh install-scrape`)
- **2026-12-19**: The GDELT cron runs the bulk path, and the DOC client is deleted (#393, D077; folds in #403). `scripts/cron_scrape.sh` runs `collect_news.py --source gdelt_gkg --scrape-limit 50` with `--frozen --no-sync` under `timeout --kill-after=60 3000` (SIGTERM at 3000 s, SIGKILL 60 s later; `GDELT_WALL_CLOCK_SECONDS` from the wrapper's own environment, whole seconds or the run is refused; no `--foreground`, so uv and Python are both signaled), and `setup_cron.sh` schedules it hourly at :30 (`install-scrape` replaces the crontab's live lines naming the script unless they are exactly the entry (another schedule, a duplicate, a prefix on the job line); `status` then lists every such line). On a host that stays awake a scheduled run ends before the next starts; a run spanning a suspend, or a manual live run, can outlive it and hold the live lock, and the next scheduled run then exits 2 and still scrapes. A run stopped at the wall clock rolls back the file it was reading with its claim, releases the live lock, and leaves its `collection_runs` row `running` (D075 §4); a `running` row is inferred stopped, and #396 chooses its rule. The log's finish line names exit 124 (wall clock) and 137 (SIGKILL: the backstop or out of memory). `scrape_pending` commits each article's update in its own session (amends D075 §10), and `update_article_content` writes only a row still `pending`, so of two overlapping scrape phases the first committed write wins. Deleted: `gdelt_client.py`, `scripts/gdelt_backfill.py`, `GDELT_TIMESPAN`, `GDELT_MAX_RECORDS`, `--timespan`, `--start-date`, `--end-date`; `--source gdelt` is an argparse error, not an alias. `NewsCollector` is NewsData only (its date and `source` parameters are gone), and `collector.run_mode_for` is deleted, so a NewsData run is always `live` (amends D075 §6); `SOURCE_UNITS` keeps `gdelt` for stored rows. `tests/test_cron_wrappers.py` runs each wrapper from a temporary tree with a stub `uv` (#403) and `setup_cron.sh` with a stub `crontab`. **The owner reinstalls the GDELT job** (`./scripts/setup_cron.sh install-scrape`); until then the old entry runs the bulk path at the old times. The digest methods footer's collection wording is #395's
- **2026-12-18**: The bulk GDELT path reads each GKG file once, in order (#392, D076 and its amendments). `collect_news.py --source gdelt_gkg` reads every listed file with no `gkg_files` row in the live window (`lastupdate.txt` and the tail of `masterfilelist.txt` by Range requests, HTTPS only, host pinned, TLS verified, a malformed GKG line refused), oldest first, plus `failed` retries capped at a quarter of `GKG_MAX_FILES_PER_RUN` (48), then scrapes; `--source gdelt` stays the DOC API until #393. **Apply migration `011_gkg_files.sql` (after 010) before the bulk path runs**: `gkg_files` holds one row per file (`processed`, `refused` not retried, `failed` retried by later live runs within the retry share), committed with the file's articles, so a run killed mid-file reads it again whole. One live run at a time (a PostgreSQL advisory lock; backfill runs do not take it). Downloads stay in memory, uncompressed, capped at the listed size (a file listed over the parser's limit is refused unread), body read within 5 minutes, retried once on transport or 5xx. Each article is saved in its own savepoint and a unique violation counts as a duplicate, on the API path too (#412 fixes the title check behind it). Run errors (exit 2): a held live lock, a failed or refused file, an unreadable file list, a stale feed (90 minutes), a catch-up skip past `GKG_CATCHUP_MAX_DAYS` (3, bounded 1 to 30), a completed UTC day with no brand-matched article. A file run's `api_calls_made` is NULL from creation (amends D075 §5). A failed run's `error_message` is its exception, then its recorded errors (at most five entries), on every collector (amends D075 §4). To be measured in operation: #410; backfill through this path: #394
- **2026-12-17**: Each collection run records its source and its fetches (#391, D075). Migration `010_collection_run_source_metrics.sql` adds to `collection_runs` the run's `source` (`newsdata`, `gdelt` for the DOC API, `gdelt_gkg`; the fetch path, which the caller creating the run passes, and not an article's provenance), `run_mode` (`backfill` for a run given a start date, else `live`; `create_collection_run` requires both, keyword-only), fetches attempted and succeeded, failures by class and dropped items by reason (JSONB), retried fetches and recovered retries (D072 §2), and articles returned and unparseable, all nullable with no default (NULL: not recorded); it also makes `started_at`/`completed_at` time-zone aware, reading stored values as UTC. **Apply 010 before this code reaches the collector** (back up, run the header's checks, `psql -v ON_ERROR_STOP=1 --single-transaction`): the new code fails at its first INSERT on an unmigrated table. `SourceRunMetrics.record` counts each `FetchResult` once and `CollectionStats` reads its call and failure counts from it (`api_calls` is now this run's calls); a fetch that raised is not counted and the run ends `failed`. A run that raises writes the counts it reached; new articles and scrapes count once their session commits; a dry run writes no row. `daily_labeling`'s 24-hour counts are deliberately updated: one row per run, no dry-run rows, and a failed run's committed articles. #392 records its file runs through the same seam; #396 reads live rows per source
- **2026-12-16**: A parser turns one GDELT GKG file into article records (#390, D074, ruling #388's epic-wide questions). `src/data_collection/gkg_parser.py`'s `parse_gkg_file` reads a zip from memory (no network, no database; not yet called, #392 wires it) and returns a `FetchResult`: brands are matched in the title and in each `V1ORGANIZATIONS` / `V2.1ALLNAMES` entry with `brand_match.COLLECTION_PATTERNS` (Columbia Sportswear and Brooks Running by full name only; Altra keeps its bare name, owner), `article_id` is md5(url) as on the DOC path, and `raw_response` records `source: gdelt_gkg` and `matched_by` per matcher for #398 (no migration). An md5 mismatch is the new `checksum` class; an unreadable zip, a member count other than one, an unexpected member name, a member compressed other than stored or deflate, or a declared unzipped size over `GKG_MAX_UNCOMPRESSED_BYTES` is `parse` (the member is read no further than its declared size; a header understating it with a forged CRC reads as a prefix, an accepted residual, D074 §4); malformed rows are counted in `unparseable` and non-web, untitled and brandless rows in the new `FetchResult.dropped`
- **2026-12-16**: Brand patterns no longer match ordinary English (#397, D073). Li-Ning needs a separator (space or hyphen form) or the run-together `LiNing` in that casing, so "lining" no longer matches; On Running's `On` keeps its casing (`On` or `ON`, scoped in each pattern with `(?-i:...)`) while the next word takes any case, so "on cloud", "on running", "on holding" and other casings of "On" no longer match. D044's never-narrower-than-collection invariant exempts On Running with "On" in any casing but "On" or "ON" (`FIRST_WORD_CASED` in `tests/test_brand_match.py`); the extractors are unchanged. Accepted residuals: a sentence-initial, all-caps or title-case phrase ("Doubles Down On Cloud"); the name "Li Ning" still matches; a run-together "Lining" meant as the brand no longer does. D073 directs #390's title matching to take its patterns from `brand_match`; stored rows are the owner's triage; #287 keeps its corpus research
- **2026-12-16**: Collection counts failed calls by class, and a source whose every call failed fails the run (#387, D072). Both clients' `search_news` return a `FetchResult` (`src/data_collection/fetch_failures.py`), its failure one of `rate_limited`, `http_error`, `transport`, `parse`; `CollectionStats` counts them (`fetch_failures`) and unparseable articles. Some calls failing exits 0 with the counts; every call of the source failing records `<source>: all <n> calls failed` in the run's errors, so `collect_news.py` exits 2 and `collection_runs` is `partial`, with the errors in `error_message`. NewsData is called with httpx directly (the `newsdataapi` SDK is removed): one retry on transport or 5xx, none on 429, spaces encoded `%20`; the key stays out of the logs because `collect_news.py` holds httpx's logger at WARNING (header: #402; the key in existing logs: #400). The cron wrappers now log a non-zero exit; `gdelt_backfill.py` exits 2 on batch errors
- **2026-12-13**: A post is built into the Pages site before it publishes (#342, D071). `.github/workflows/site-build-check.yml` copies the dated posts into a checkout of the Pages repo's `main` with the publisher, builds the site with its own recipe plus `--future`, and runs `tooling/check-site-build.py` on the built pages (`jekyll build` exits 0 on a missing layout, unreadable frontmatter or a skipped post): a build-log warning naming the post, the page at its permalink with its title, its `og:image` and image file, and on a `digest` post the chart figures, citation tokens and anchors, brand headings, Sources entries and brand row against the source. It runs on post PRs and as `pages-sync`'s `build-check` job, which `sync` needs, so nothing is pushed unless the site built with the posts (Pages `main` as of `build-check`'s checkout); it holds no write credential to the Pages repo (no environment, no secrets, no `token:` input, `contents: read`), and the code it runs from the Pages repo is covered by D071's threat statement. The frontmatter contract now refuses `"` in `title` and `description` (the site writes them into meta tags unescaped). A failed publish is recovered by a dispatch from `main`, and #320's re-run guard now blocks #314. #359's feed-reader and phone-width checks are manual items in #314's acceptance list (D064, D065 amended). Follow-ups: #380 (cross-series URL collisions), #381 (parsing and tripwire hardening)
- **2026-12-13**: A brand chart names the mixed mark only when it draws one (#367). `charts.brand_context_svg` lists the mixed legend key and the figcaption's "a half-filled square mixed" only when the chart has a `conflicting` item; the negative, neutral and positive keys are unchanged; on a chart with no mixed mark the ring's key moves to the first column of the second legend line; the legend keeps its three-per-line grid and the chart its height; legend labels carry `class="dc-legend-label"`. No digest post is committed, so no committed chart block changes; D064 §4 carries a dated amendment
- **2026-12-12**: The digest check reports article text copied without quotation marks (#370, D070). In every view, `digest_issue.py check` and the committed-post check report `COPY`: a run of 8 or more words of prose (`claims.COPY_MIN_WORDS`, the owner's threshold) that a window article's title, description, lede or excerpt, or a positive item's title, holds verbatim (`claims.copy_sources`), with each source's citation key, field and URL; `check` lists each run under its sentence, the committed-post check each run. An inline link's brackets and target are blanked, so link text joins the words around it; quote spans as `_quotes` returns them, citation tokens and generated headings are cut as boundaries, so no run joins across them; single-quoted text is prose; a view-4 tag line equal to code's, chart blocks, the Sources list, the brand row and the code-written tail are not read. A quote whose matched excerpt passage holds a quotation mark the quote left out (`claims.drops_marks`: `_NESTED`'s marks inside a matched segment, at every placement in the excerpt; text an ellipsis elided is not read) is a `QUOTE` finding unless an excerpt it matched holds the passage without one (the #361 hand-off). `claims.tokens` is now defined through `token_spans` (core spans), so the two checks share one word rule; its output is unchanged. The skill's reader list (c) is retired. The owner rewrites or drops each run (a run from an excerpt may be quoted, and the re-run quote check decides); lowering the threshold, changing `tokens` or adding a source kind re-checks committed posts (#375)
- **2026-12-12**: The digest OG card follows the reader-facing format (#365, D069, revising D060's panels). Left, `This issue`: the funnel chart's three labels and counts and `dedup.after` ("ESG, after removing duplicates"), as the view-4 methods footer states it. Right, `Brands in this issue`: each window brand in the post's order (`refs.alphabetical`) with its ESG items in this issue (one per article and topic), the count its brand chart caption states, read through the same `charts._brand_rows` and `charts._window_count` the caption uses (`charts.brand_window_items`); more than six brands show the five with the most and "and <k> more brands"; none shows "No brand with ESG items"; the panels are padded to equal rows. The card needs a schema 1.1 pack or later (`charts.chart_table`). `card.py` now depends on `charts.py`, never the reverse: the category list and the date and count helpers moved into `charts.py`, chart output unchanged. #349's criteria are revised on the issue (a brief from another pack, not another trend table)
- **2026-12-12**: A view-4 digest file's tail is checked (#335, D068). From the `## Sources` line (`refs.bounds`, the lookup `refs.sections` uses) to the end, `digest_issue.py check` and the committed-post check require exactly what `render` writes (`render.tail_text`: the Sources block, `## The last <n> weeks`, the weekly chart block, `draft.methods_footer` with one newline after it), block interiors left to `REFS` and `CHART`; every differing line is a `LAYOUT` finding (`postcheck.layout`). `check_text` takes the loaded prompt (keyword-only `prompt`) in place of `view4`. On view 4 `check_text` blanks the tail (when `## Sources` is unique) before the claim check, which cuts nothing at a methods footer, so a footer-like block above the tail is reported as unparsed instead of ending what is read; Liquid and kramdown syntax is still looked for in the tail. Views 1-3 unchanged. A later change to the view-4 footer wording, the funnel caption or the tail's headings fails committed view-4 posts; the repair path and the policy for published posts are #375 (non-blocking). The view-4 methods footer now names the FP pre-filter (before a language model reads an article, a machine-learning classifier filters out articles that use a brand's name for something else or mention the brand only in passing; owner, D068 §6). The review-round deferrals from #361 (a lookalike brand heading, one blank-line rule, comment spans across the frontmatter, an indented code block in the owner's note) are #373, which does not block #314
- **2026-12-11**: Digest prompt v0.3.1 is production (#361, D067), promoted by the owner on the brand-section claim check's run over its drafts, which resolved every draft's numbered references; v0.2.3 is superseded. `draft_digest.py` without `--version` now drafts view 4, which needs a pack of schema 1.2 or later; tests on earlier packs name v0.2.3. `draft.build_request` checks a previous pack as the predecessor in every view. D066 §5's known defects stand (#369, #370), and #365, #370, #342 and #335 still block the first view-4 post (#314)
- **2026-12-11**: The digest claim check reads brand sections (#361, D067). On a view-4 file `digest_issue.py check` reads the brand sections from one reader, `refs.sections` (the region between `## What the news said` and `## Sources`, split only at generated brand headings; the claim check and the chart check take its line ranges), and reports (`SECTION`) structure kramdown could read otherwise (an added heading or rule, also in a list item; a comment sharing a line with text anywhere after the frontmatter; a brand heading missing, repeated, out of order or outside the region; missing blank lines around a heading, blank as kramdown reads it), a tag line that differs from the pack's labels, a paragraph with text after its last citation token, a citation of an article not labeled for the section's brand, a quote whose excerpt is not stored under the section's brand naming it, an indented code line, and above the methods footer inline links, fake citations, backticks and three tildes in a row (code fences); a brand chart outside its section is `CHART`; a quote holding a quotation of its own is a finding in every view. Only a paragraph's tail is read for citations (a sentence rule flagged the model's multi-sentence cited segments); the owner's read covers a sentence inserted before a later token. `src/digest/postcheck.py`'s `check_text` is the check's order without I/O, and `tests/test_posts_frontmatter.py` runs it on committed digest posts. Checking the methods footer and the layout after `## Sources` is #335's. The markup renders under the site's kramdown (2.5.2, GFM)
- **2026-12-10**: Digest prompt v0.3.1 is the candidate (#360 PR2, D066); v0.3.0 is superseded, never promoted; production stays v0.2.3 until #361. v0.3.1 changes only v0.3.0's system prompt, against what the paid back-issue and first-issue drafts got wrong (evaluation in `docs/ESG_DIGEST_SERIES.md`, decision 11). The owner stopped rule-text revisions: residual errors are caught by `check`, the 6b reader and the owner and fixed in the post PR; a further version changes the input through the architect gate (#369). `digest_issue.py render` now refuses a segment with a letter or digit and no citation key. A check for passages copied without quotation marks is #370, which blocks #314
- **2026-12-10**: Digest prompt v0.3.0 is a candidate for the reader-facing format (#360, D065); production stays v0.2.3 until #361. Pack schema 1.2 adds each window article's feed `description` and a capped `lede` (views 1-3 drop them). View 4 sends the window's articles by citation key and the window brands, no pipeline count; the reply is structured JSON (`reply_schema.json`), and the raw draft holds it verbatim with no footer. `digest_issue.py render` writes the working copy around it (headline and owner-note comments, chart pairs, brand row, alphabetical brand sections with tags and citation tokens, Sources, footer); `digest_issue.py refs` numbers tokens by first citation and writes the Sources list and brand row (`src/digest/refs.py`, grammar in `posts/README.md`); `check` reports `REFS` on view-4 files and `PLACEHOLDER` on posts, and the claim check counts a token's articles as its paragraph's links. Brand chart captions say "too few to call a trend" below `min_n`; the view-4 footer states the funnel in the funnel caption's words. Paid drafts are #360's second PR; the OG card's redesign is #365
- **2026-12-09**: The digest's charts are inline SVG generated from the pack (#359, D064). `src/digest/charts.py` draws the funnel, the weekly totals and each window brand's context from the pack and the trend table the post's `digest_trend_days` names; `scripts/digest_issue.py charts --write` fills them between `<!-- digest-chart: <id> -->` markers (grammar in `posts/README.md`) and `--preview` shows both themes and a phone column. Sentiment is told by shape as well as hue, and each figcaption states every number. `digest_issue.py check` verifies them first (`CHART`; a post on a 1.1 pack must hold every chart, a draft only its non-empty blocks, an empty pair's id still checked once the draft records `digest_trend_days`) and hands the claim check the text with the blocks blanked, line numbers kept; `claims.py` is unchanged. `tests/test_posts_frontmatter.py` checks committed digest posts' charts against their committed packs. No publisher change. Markers come from the owner until #360; production build and feed reading are #342
- **2026-12-09**: Digest pack schema 1.1 (#358, D063): `story_groups` (the window's deduplicated articles on one story, by similarity alone at 0.70, anchor-based, listed in the build summary for the owner), per trend table `brand_items` (every deduplicated item of each brand in the window, below `min_n` included, the window's marked; the brand context counts the scorecard's unit, not stories) and `weekly` (collected, judged and ESG articles per week ending Sunday after near-duplicate removal, each class deduplicated on its own so ESG <= judged <= collected). Trend window default 91 days; a trend table shorter than the window is refused. One embedding call per build (`embedding_text` in `src/scorecard/dedup.py` is the one text rule) and one labeled dedup, over the longest trend table, that the window and every trend table read their kept sets off. Prompt views 1-3 drop the new sections and `check_pack` reads 1.0 and 1.1; #360's view 4 reads them
- **2026-12-09**: The digest's reader-facing format (#357, D062): news for nontechnical readers, by brand (alphabetical), numbered citations to one source list, a model-proposed headline with no brand, positive items in the owner's note, a funnel chart, per-brand trend context as counts, a weekly chart across brands, pipeline counts in the methods footer; trend window 91 days. Spec only; #358 (pack), #359 (charts), #360 (prompt v0.3.0) and #361 (claim check) implement it, and #314's first digest waits for them
- **2026-12-08**: Digest cadence (#355, D061): a window ends on a Sunday (UTC), and the issue is built and published on the Tuesday after, once Tuesday's 06:30 `daily_labeling` run has labeled Sunday's tail. The `sustainability-review` skill defaults `END` to the most recent Sunday in `issue` mode; `build_digest_pack.py` is unchanged
- **2026-12-05**: The series OG card design (#343, D060). The shared chassis and renderer are unchanged; the two-panel specimen carries the frame. A digest issue's card shows, left, the window's funnel, each row one pack field (`funnel.collected`, `esg_share.judged_articles`, "labeled of judged" as counts, `dedup.after`), and right, the trend window's category brand items that reach `min_n`, from `trend_levels`, the gate the post's trends section uses (blank below it; a line when none reaches it). `scripts/digest_issue.py card` generates the brief from the pack (`src/digest/card.py`, template `tooling/og-card.digest.toml`); `--trend-days` must be the post's `digest_trend_days`. Card figures are claims under `claims_verified`; checking a committed brief against its pack is #349. The launch post's brief is `posts/images/sustainability-review-launch/og-card.toml`; the committed cards are #314's
- **2026-12-05**: Series posts turn MathJax off (#344, D059). `enable_math` joins `_REQUIRED_FIELDS` in `tests/test_posts_frontmatter.py`, and the contract takes exactly one unquoted `enable_math: false` line (a quoted `"false"` is a string to Jekyll, which loads MathJax; other spellings and duplicate lines refused); no opt-in. The field governs the post's own page only, so the contract also refuses any `$` in `title` or `description`, which `/blog/`, the archive pages and related-posts lists show with MathJax on. The Pages site loads MathJax unless a page sets it, and its `$…$` inline math would render the text between two dollar figures. The publisher copies the field; `TestEnableMathReachesTheSite` (`tests/test_publish_dry_run.py`) checks with `--dry-run` that the planned post keeps it. `posts/README.md`'s "Adding a field" now names the publisher test's `published` set
- **2026-12-05**: The digest check reports Liquid and kramdown syntax (#337, D058). `src/digest/claims.py`'s `jekyll_syntax` reports each `{{`, `{%`, `{::`, `{:` and `$$` on any line after the frontmatter, HTML comments and the methods footer included, by file line, as its own finding class (`SYNTAX` in `digest_issue.py check`'s report, exit 1); the frontmatter is not scanned. The frontmatter rule is one helper shared with `strip_frontmatter_and_footer`, which now recognizes an empty block. Detection, not escaping at publish time. MathJax's single-`$` inline math on posts is #344, which blocks #314
- **2026-12-05**: Digest prompt v0.2.3 is production (#331, D057). It reads view 3 (`prompt_view_v3`, `src/digest/changes.py`): view 2 with each excerpt as `{"text", "names_brand"}`, the flag being `claims.names_brand` so it agrees with the quote check by construction, and without the 14-day share's pre-dedup sentiment split. It quotes only excerpts that name their brand, in a paragraph naming that brand, describes the others in its own words keeping their subject, copies link addresses exactly, names the brand in each article's label sentence (not yet in rule 9's fallback template or rule 6's industry rows: v0.2.4, #339, which does not block #314), and fixes v0.2.1's other known gaps (rule 1's exceptions, the brand share's judged-articles gate, a null trend-window share). v0.2.2 was the first view-3 version; its back-issue claim check led to v0.2.3's rules; both re-drafted D054 §6's five back-issue inputs. v0.2.1 and v0.2.2 are superseded. `digest_issue.py check --write-input` now writes the request's system prompt and user message, and the skill's claim-check reader lists brand-credited paraphrases and reused wording of unmarked excerpts for the owner
- **2026-12-05**: The `sustainability-review` skill runs one issue end to end, stopping before the post PR (#313, D056). `.claude/skills/sustainability-review/SKILL.md` holds the procedure: the previous pack from `origin/main` (`scripts/digest_issue.py predecessor`, refused on a failed fetch, a misnamed or symlinked pack, or an overlapping window; copied to `drafts/main-<its end>.json`; its `min_n` and trend lengths are the defaults), one pack build and the owner's go/no-go on it, the draft under the production prompt, a working copy beside the never-edited raw draft, and the claim check: `digest_issue.py check` (`src/digest/claims.py`: links must be pack URLs; a quote must be verbatim in an excerpt of an article its paragraph links, stored under a brand that excerpt and paragraph both name), a fresh read-only reader for every other claim against the request input (`--write-input`), advisory to the owner, and the owner's check of every quoted excerpt, with `check --context` showing each flagged excerpt's passage in the stored article text and the nearest brand mention. A quote failing the check is removed; a paraphrase replaces it only after the owner confirms the company in the source article. The post-PR checklist re-runs `check` on the post after the humanizer commit; CI enforcement is #335, the prompt-side fix is proposed on #331. `src.digest.pack.window_start` is the window arithmetic the pack script and `predecessor` share; `brand_match.brand_span` and `brand_mentions` return what a brand pattern matched
- **2026-12-04**: Digest posts are checked against the committed packs (#329, D055). `_digest_series_problems` in `tests/test_posts_frontmatter.py` verifies each `data/digest_packs/*.json` (not `drafts/`) by recomputing `src.digest.pack.content_hash` (not `check_pack`, so a later schema cannot fail published history), strict `YYYY-MM-DD` window with `start <= end`, filename `<window.end>.json`, a regular file with no duplicate keys or float digits past `FLOAT_DIGITS`; each digest post's `digest_pack_sha256`, and a non-`none` `digest_previous_pack_sha256`, must name a verified pack; ordered by post `date`, the first says `none`, each later one names the previous post's pack, windows advance (gaps allowed), and every committed pack is claimed by exactly one post, so a pack is published only with its post. `check_post` and loading the module stay stdlib (the `src.digest` imports are function-scoped)
- **2026-12-04**: The digest's trend window is 90 days and `min_n` 5, and digest prompt v0.2.1, now production, reports the trend window's current levels, not changes since the previous issue (#312 PR2, D054). Back-issue packs showed consecutive 90-day windows overlap about 85%, so issue-to-issue changes were small: at most 2 items per sentiment bucket, 3 in a row or category total, 1.5 pp in the industry share (evidence in `docs/ESG_DIGEST_SERIES.md`, decisions 4 and 5). A version's `config.json` `"view"` selects what it reads (absent = 1; unknown refused): view 1 is v0.1.0's `trend_changes`; view 2 sends `trend_levels` (`src/digest/changes.py`: (brand, category) and category rows with at least `min_n` deduplicated brand items, the industry ESG share, per-brand shares where labeled articles reach the version's `share_min_labeled` (3), and counts of what each gate left out) and `prompt_view_v2`, which drops the trend table's raw counts and `rank_movement`. Under view 2 the previous pack is checked as the predecessor and only its window reaches the prompt, so `digest_previous_pack_sha256` and #329 are unchanged. `tests/test_digest_views.py` pins each version's request sha256 on fixed packs. Pack defaults `DEFAULT_TREND_DAYS = (90,)`, `DEFAULT_MIN_N = 5` govern new packs only. v0.2.1 is v0.2.0 with citation rules tightened after the back-issue claim check (no counting list entries, Bright spots cited with their source, nothing from outside the input, quotes and qualifiers kept); the owner promoted it after reading its drafts, with v0.2.1's known gaps (rule 7's pre-dedup 14-day sentiment split among them) fixed in v0.2.2, #331, before the first digest; the methods footer also names the trend window's labeling prompt versions
- **2026-12-04**: Digest prompt v0.1.0 and `scripts/draft_digest.py` (#312 PR1, D053). `prompts/digest/` follows `prompts/labeling/`'s layout; v0.1.0 pins `claude-sonnet-5-5`, max_tokens 16000, effort `medium` in its `config.json`, with no override. The prompt reads the pack's `prompt_view` (one trend table, without dedup pairs, duplicate lists or row counts) and the trend changes since the previous issue's pack, computed in `src/digest/changes.py`: n is the per-(brand, category) trend tally, `min_n` the packs' own; rows reaching it on both sides with a changed count are `changed`, rows crossing it are `crossed_min_n`, and `labels_may_differ` is set when the two packs' prompt-version lists differ (a proxy, #328). Packs with another `schema_version`, a body that does not match `content_sha256`, different `min_n` or out-of-order windows are refused. The raw draft goes to gitignored `social/drafts/` with frontmatter recording the version, model, both packs' hashes and the request's sha256; `--from-draft` rebuilds the same request and refuses any mismatch. `--max-cost` (worst case) is required for a paid call and `--dry-run` reports every refusal a real run would make; a truncated, refused or empty reply writes nothing, an API error exits 3, and a failed write prints the paid reply; code appends the methods footer. A `digest` post carries `digest_prompt_version`, `digest_model`, `digest_trend_days`, `digest_pack_sha256` and `digest_previous_pack_sha256` (required on digest posts only, the version registered and the model the one it pins, stripped on publish). The labeler, the daily analysis and the draft now build requests with one function, `src/labeling/messages.py`. Back-issues and the trend window and minimum n are #312's second PR
- **2026-12-03**: The digest data pack (#311, D052). `scripts/build_digest_pack.py` writes one JSON per Sportswear Sustainability Review issue that holds every number the post states, and the same database state, arguments and environment (embedding model and library versions, `DEDUP_*`) give the same bytes and `content_sha256` (no build time in the hashed body; the loader reads one repeatable-read snapshot; `--end` defaults to yesterday UTC and today or later is refused). Categories and sentiments come from the `brand_labels` columns of `labeled` articles only; tallies count distinct (article, brand, category) tuples, so a brand labeled twice (#201) is collapsed and reported, disagreeing sentiments counted `conflicting`. The ESG share's denominator is `labeled`/`skipped` articles with a sportswear `brand_judgments` row (`CONTENT_TYPE_RULES`), its numerator the labeled ones among them, `null` when nothing was judged. `spans_promotion` reads LLM-written labels only. `schema_version` and trend tables keyed by brand then category let the next issue compare against the previous pack, which is published only when the post PR commits it under `data/digest_packs/` (drafts go to the gitignored `drafts/`). The scorecard's dedup moved to `src/scorecard/dedup.py` (re-exported by the feed export) with an injectable embedder
- **2026-12-03**: `pages-sync` hardened before the first post (#318, D051). No checkout in the four ported workflows persists a credential; the Publish step unsets the PAT (no child inherits it; it stays readable from the shell's `/proc/<pid>/environ`, so the boundary against hostile code is reviewed `main` only) and hands it, as a masked header in one command's environment, only to `git push` and the reconcile `git fetch`; the concurrency group separates runs that can publish from dry runs and refused dispatches, so neither can replace a pending publish; checkout/setup-python on the repo's v6, setup-node v7 on Node 22. A re-run of an old failed publish can still republish older content (guard: #320). Tests run the Publish script against a local bare remote with a rejected first push. The workflow now differs from claude-code-loop's; a re-port must keep this
- **2026-12-02**: Publishing machinery for the Sportswear Sustainability Review (#310, D050). Ported from `claude-code-loop` with its logic unchanged: `tooling/` (publisher with the shared-namespace guard, OG-card and humanizer guards, attestation grammar, card renderer), the `pages-sync`, `og-card-guard`, `humanizer-guard` and `prettier` workflows, Prettier pinned to the site's 3.9.10 / plugin-liquid 1.11.4, and pytest-collected tests. The frontmatter contract drops loop's `claude_code_version_verified`, takes category `["sportswear-sustainability-review"]` and one kind tag of `launch` or `digest`. New tests pin that `pages-sync` refuses a non-dry-run run from another ref on both the bash and the Actions side (including that Publish's dry-run exit precedes its commit and push), that nothing after `detect` runs on an empty `posts/`, and that the publisher's `--dry-run` writes nothing on a fixture post. Adds root `LICENSE` (MIT) and `LICENSE-prose.md` (CC BY 4.0 for `posts/`), both excluding third-party article text, `AI-DISCLOSURE.md`, and PyYAML in the `dev` extra. No post ships; `pages-sync` stays inert until a dated post exists. Owner setup in `posts/README.md`; the feed export's missing push retry is #316; workflow hardening before the first post is #318, publisher hardening upstream is claude-code-loop#432
- **2026-11-30**: Candidate prompt v1.15.0 states the owner's #289 rulings and #282's whole-article sale-listing criterion (#290, D049): sale, deal and shopping pieces are judged on the whole article (the one-sentence threshold and the sale-listing genre prior are withdrawn), a released special edition is `product` with a line each, licensed team merch is `retail_only`, a results story with a breakdown and the company's reasons is `financial` while results or guidance on their own are not, and a product named in passing or an event named after its title sponsor (unless the story is about the brand's role in it) is `mention_only`. Cases in `prompts/labeling/eval_cases/owner_rulings_289.json` (five repeats each; D049's corrections and guards in `RULING_FAMILIES`, with a per-case bar of four passing replies that the report computes and gives the falsifier from). It failed its eval (D049 §6, report `v1.14.0_vs_v1.15.0_20261201T030544Z`: 10 of 20 corrections met the per-case bar, v1.14.0 8; one reply cut off at `max_tokens`) and is kept as the evaluated record, not promoted; production stays v1.14.0
- **2026-11-30**: `backfill_relabel.py --mode 300-relabel` relabels the 112 early free-text skip corrections `293-relabel` leaves out (#300): human decisions held to the earliest prompts, relabeled under v1.14.0 for the owner to review the disagreements. One arm, written before 2026-03-01 (`FREE_TEXT_END`) or with no `skipped_at`; a reply-form reason or a judgment is a possible hand move. The two modes split the unattributed skips. #293's run (2026-11-30, $0.90): 62 to `false_positive`, 10 to `labeled`, spot-check sample on #293
- **2026-11-29**: `backfill_relabel.py --mode 293-relabel` relabels the old-era unattributed skips (#293): `skipped` rows stored before 2026-02-01 (`OLD_ERA_END`) with no reason (209) or with the 2026-01-11 batch reclassification's reason (187), none with a judgment. Free-text corrections (112), which may be human rulings, and later no-reason skips are left out as possible hand moves; human rulings are left out. The pass ends when a reply writes a pipeline reason or another status. Its own tag, `--max-cost` spend and `--report`; dry-run worst case $2.62. The owner runs it; a spot-check follows before a retrain reads it
- **2026-11-29**: An FP skip reason's printed `<` is always true (#210). `_fp_skip_reason` prints the probability to 3 decimals unless that rounds it to or past the threshold, then unrounded; a non-finite pair is printed with no comparison. The skip decision is unchanged; rows already written keep their wording
- **2026-11-28**: #154 PR2's retrain is not promoted. The 8 keyword-sweep negatives are owner rulings in `HUMAN_RULINGS`, and `FP_EVAL_HOLDOUTS` (`src/data_collection/provenance.py`) keeps the articles a promotion gate scores out of every FP export (#154's three wildlife-puma articles). The re-export (4,951 records) retrained in fp1–fp3 passes the Puma gate at test precision 0.906 and recall 0.989, no better than v2.4.0, so the pointer and `models/` stay on v2.4.0. Its false positives (finance pieces, incidental brand mentions, sale listings) are a ceiling of the features: about 1 point of precision per doubling of data, and length and brand-mention features do not help; the LLM downstream catches them, so no further work goes into it (#295, D048, `docs/MLOPS.md`)
- **2026-11-26**: #154 PR2's training data. `data/fp_training_data.jsonl` now holds the new export (4,933 records); v2.4.0's training data is kept as `data/fp_training_data_v2_4_0_ref.jsonl` (1,634 records, from `51edccb`; `docs/MLOPS.md`). `model_training`'s export step moves the file its export wrote onto the standard file with `os.replace` (it copied the newest `data/fp_*.jsonl`, which the reference file matches), and returns `StepFailure` when an export fails or writes none, so `notify_and_pause` neither reports data ready nor pauses. Relabeling the old-era unattributed skips: #293
- **2026-11-25**: The FP export leaves out #289's FM stratum (#154 PR2): the unreviewed rows #248's relabel moved `false_positive` → `skipped` (152 on 2026-11-25), listed in `EXCLUDED_STRATA` (`src/data_collection/provenance.py`). Membership is derived: the pass #289 measured (`248-relabel` runs started before 2026-11-23), its recorded prior status, the current status at a judged reply's reason, and judgments from the pass's runs alone, so a later invocation adds no row and a status move, hand move or later relabel takes one out; human rulings are kept; `label_source` is unchanged. `--include-spot-check-strata` keeps them, stamped `spot_check_stratum`
- **2026-11-23**: The owner's spot-check of #248's relabel (#289): 127 rulings (a 100-row sample stratified by arm and moved/kept, plus every unsampled kept-`skipped` row under 1,500 characters) are in `HUMAN_RULINGS`. For #154 PR2: the `false_positive` → `skipped` stratum's 152 unreviewed rows are excluded (4/25 wrong); kept `false_positive`, kept `skipped` and `skipped` → `false_positive` train (short `financial` skips were the error type: 6/16 under 1,000 characters, 0/11 at 1,000–1,500). Policy points for the next prompt: #290
- **2026-11-22**: #248's targeted relabel ran (1,389 rows under v1.14.0, no failures, $3.20): 177 of 999 `false_positive` rows moved to `skipped`, 15 rows moved to `labeled`. The owner ruled 6 of the 15 (record on #248): `2d031846` and `5dff6b2e` `false_positive`, `726d045a`, `0b2efd6c` and `def4658d` `skipped`, `49b43ed7` `labeled`; applied with `fix_label.py update --manual` after a backup, their LLM labels deleted on the negatives, and added to `HUMAN_RULINGS`. The seeded spot-check of the changed rows follows, before #154 PR2. On Running's pattern matching "on running" is #287
- **2026-11-21**: A brand named only in a site's cookie notice does not count as named (#273, D047). reebok.com store pages were stored `success` with the site's cookie notice as their text, which names the brand, so #227's check passed them. The brand test is now `brand_match.brands_in_article_text`: `brands_in_text` over the text without its cookie-notice paragraphs (a paragraph containing "cookie" and one of `CONSENT_NOTICE_MARKERS`, phrases in which a site states its own cookie use such as "we use cookies", ignoring case; paragraphs split on blank lines; narrow on purpose, since a news paragraph about cookie tracking read as a notice would be dropped, and its article with it when no other paragraph names the brand). The scraper and `select_no_brand_content` use it, so such a scrape takes #227's state (`skipped`, `SCRAPE_NO_BRAND_ERROR`, `unlabelable`, content kept) and `scripts/triage_no_brand_content.py` moves the stored rows like it. No collection-time block. The owner runs the triage's dry run, then the move after a backup, before #154 PR2
- **2026-11-21**: Prompt v1.14.0 is production, and `backfill_relabel.py --mode 248-relabel` relabels the rows it decides differently (#248 PR2, D046 §5). The owner accepted its eval against v1.13.0 with the reads in D046 §6 (report `v1.13.0_vs_v1.14.0_20261121T063814Z`, commit `633cf65`; hashes `817934a576fe` / `f9e786d07439`, schema `96064689a1f3`, pinned in `tests/test_prompt_v1_14_0.py`). The mode takes, of the `245-relabel` candidates (`relabel_arm`'s exclusions hold), `false_positive` rows typed `retail_only` or `mention_only`, then `skipped` rows typed `financial` with no `business` or `product` judgment (`relabel_248_arm`); a row already judged under the production version, or outside those classes, is not a candidate and is not counted as left out. Each batch records `prior_content_types` beside `prior`, and its `--report` adds transitions by prior type and lists every row now `labeled`. The owner runs it after a daily run under v1.14.0; a seeded spot-check follows, before #154 PR2. Refusing `245-relabel` after the promotion is #283
- **2026-11-20**: Candidate prompt v1.14.0 states the owner's rulings from #232's spot-check (#248, D046). A sale or deal piece that describes the product is `product` even when its genre is a deal listing (v1.13.0's wording of what describes it stands; the boundary rows `aa37cad0` and `94a563b7` are read, not barred); the brand's own marketing campaign, a story whose subject is its own sponsorship or an athlete's deal with it, or sourced demand data about it is `business` with no category (the ESG-first paragraph no longer overrides that); `financial` needs a judgment about the brand, however brief and even in a list or a market wrap, while a price move or results against consensus alone, a rating change with no reason given, a filing notice, or a preview that only fills in data is `mention_only`; a severance-cost line in results is not job cuts (narrows D040 ruling 1). Cases in `prompts/labeling/eval_cases/owner_rulings_232.json`, as corrections (rows v1.13.0 got wrong) and guards; #238's two R3 wraps join the corrections; `57acb8be` (#249's Digital row) is read outside the roll-up (#280). The owner-ruling roll-up is per family (`RULING_FAMILIES` in `src/evaluation/comparator.py`): D040's, D046's corrections (falsifier for v1.14.0 against v1.13.0) and D046's guards (no falsifier; computed new misses are #281). Production stays v1.13.0 until the eval meets D046's bar; promotion and a targeted `248-relabel` mode are #248's second PR
- **2026-11-20**: Eval cases and human rulings are checked against each other both ways (#275, D045). A case declares `owner_ruled`: `true` (its expectation is the owner's ruling, so the article must be in `HUMAN_RULINGS` at the status it maps to: not sportswear `false_positive`, ruled categories `labeled`, ruled no category or a no-category stratum `skipped`, categories not ruled only not `false_positive`), `false` (a ruled multi-brand article whose named brand's expectation is not its ruling; refused on a single-brand article when the comparison builds it), or absent, which is refused for a ruled article. `case_ruling_disagreements` (`scripts/compare_prompts.py`) runs in the test suite over every case file and before a paid run, which a disagreement refuses (a dry run warns). The product cases whose notes recorded #118's and #215's owner rulings join `HUMAN_RULINGS` at their stored status (three ruled by the owner on #275); after a backup the owner writes their `--manual` markers and deletes the stale non-human labels on the `skipped` ones
- **2026-11-20**: A paid prompt eval refuses untracked prompt and case files (#239). `compare_prompts.py`'s `git_state()` counts a file under `prompts/labeling/` git does not track (ignored included) and a `--case-file` git does not track (untracked, ignored, outside the repository) as uncommitted, and a paid run is refused for them, and when git cannot report the tree's state; a dry run warns. Git runs from `scripts/`, so the check uses `:/prompts/labeling` and absolute case paths
- **2026-11-18**: Eval-case articles agree with their stored labels (#238). A read-only check of the case files against the database found seven contradictions; the owner ruled them and `19832789` (record on #238) under #215's Product rulings, #230 ruling 1 and #248's policy rulings: three Product sale pieces move `false_positive` → `skipped`; four cases (`eb5aa27c`, `02ffd32e`, `a7eeaa13`, `b8891fbc`) flip their expectation to sportswear (`02ffd32e` moves to `no_category`); `19832789` (Nike layoffs) is a human Social −1 label in `partial_categories` + `ruling_1`. All eight are in `HUMAN_RULINGS` (pinned by `test_human_rulings_hold_the_238_rulings`), written with `fix_label.py update --manual` after a backup; stale LLM labels on the two futures wraps are deleted
- **2026-11-18**: The owner's spot-check of the #245 relabel's `false_positive` and judged-skip rows that the FP export reads is recorded (#232). `HUMAN_RULINGS` adds 99 rulings from a seeded random 50 + 50 (posted on #232 before any ruling): 7 `false_positive` rows corrected to `skipped` (sale pieces that describe the product; the brand's own marketing, sponsorship or demand data), 92 confirmed, all applied with `fix_label.py update --manual` after a backup; a cookie-notice page ruled `unlabelable` is left out. Rates and the #154 PR2 decision are on #232; policy rulings on #248
- **2026-11-09**: A scrape whose text names none of its brands is skipped (#227, D044). The scraper's brand check, which only warned, now stores such a scrape as `scrape_status='skipped'`, `scrape_error='No expected brand in scraped content'` (`SCRAPE_NO_BRAND_ERROR`), `unlabelable`, with its content, and does not re-scrape it. The patterns are in `src/data_collection/brand_match.py` (curly-apostrophe Arc'teryx, Unicode hyphens, "On Holding", `361°` before a space), checked against the collection-time extractors (`tests/test_brand_match.py`). `scripts/triage_no_brand_content.py` moves stored rows like it to the same state and deletes their brand labels, writing a manifest of each row's prior status, reason and scrape fields first (labels are restored only from the backup); human rulings, human labels, possible hand moves, eval-case articles and other statuses are left out. The owner runs it after a backup, before #154 PR2. Multi-brand articles naming only some brands: #270; title duplicates of a moved article: #272
- **2026-11-09**: The required `test` check runs the database tier (#258, D043). `ci.yml` adds a `pgvector/pgvector:pg16` service on port 5432 with no `esg_news` database and runs pytest with `RUN_DB_TESTS=1`; the database tests reach it through `TEST_DATABASE_URL`. The workflow sets no `DATABASE_URL` (its code defaults name port 5434), and the pytest step fails if it is set. The job fails if `junit.xml` is missing or shows a database test skipped for want of `RUN_DB_TESTS`; deselected or otherwise-skipped database tests are #269. The tier checks the schema `create_all` builds, not the migrations. `ScorecardSnapshot.period_start`/`period_end` are now `Date`, as migration 006 creates them; a table `create_all` built while they were `DateTime` keeps `timestamp` columns until #267's migration
- **2026-11-09**: Scorecard DB tests no longer depend on the calendar (#259). `tests/test_scorecard_database.py` dates its snapshots relative to today (UTC), the clock the windowed queries use, instead of February 2026, and the history, medal and deduplication tests each save a snapshot just outside their window that they must leave out. Tests only; unblocks #258
- **2026-11-08**: A second opinion on the FP negatives only the classifier decided (#155 PR1). `scripts/fp_census.py` sends each `fp_classifier` row with sufficient content to the labeler under the production prompt, on `claude-sonnet-5-5` at effort `medium` by default (`LABELING_MODELS` gains its spec), and appends each reply's verdict (positive, negative or unjudged as `dispose_reply` decides it, or failed when the call got no usable reply) to `data/fp_census_<model>.jsonl`; it writes nothing to the database. A run needs a positive `--max-cost`, counted over the whole file, and stops at it, after a call that cost more than its worst case, and after 3 failed calls in a row; a re-run calls again only articles whose last call got no reply; a refusal is recorded as failed, with no fallback model. `--queue` checks the records against the live cohort, reports disagreement by probability band, month and the attested cutoff, and writes the review queue (disagreements, rows with no verdict, agreements sampled per band, pre-cutoff rows; each nearest its own threshold first) and its design file. The review is #155 PR2; caching the labeling prompt is #262; counting timed-out calls in spend is #264
- **2026-11-08**: Agent processes no longer build the labeling settings at import (#211). `src/labeling/__init__.py` reads its package attributes from their submodules on access instead of importing the submodules behind them at import, so the agent's `src.labeling.exit_codes` import no longer loads `src.labeling.config`, and an unparseable labeling setting no longer stops every agent workflow at import (`tests/test_labeling_import_isolation.py`). The same shape in `src.mlops` is #260
- **2026-11-04**: The daily LLM analysis judges labels against the current policy, on Haiku 5.5 (#252, D042). The analyst is given the labeling system prompt the labeler gets (rendered for `LABELING_PROMPT_VERSION`, else the registry's production version, with the brand list from `BRANDS`) as reference material. Each sample shows who decided it (`provenance.derive_label_source`) and its stored reason, one line per brand with its `brand_judgments` content type and reasoning or "not judged", and a labeled article's stored categories; rows a human decided are left out. `AGENT_LLM_MODEL` defaults to `claude-haiku-5-5` and is the daily analysis's only (experiment reflection keeps Haiku 4.5 until #257); the request is built from the model's `labeling_model_spec`. The analysis fails, instead of reporting an empty or misleading one, when the prompt does not load, the model has no spec, the reply is empty, thinking-only, refused or truncated, or a sample query fails. The false_positive sample selects by `skipped_at`, which a false positive does not write; only a row skipped in the window and later relabeled `false_positive` is sampled, ordered by its skip time (#256)
- **2026-11-02**: A failed labeling run fails `daily_labeling` (#77, #241's report half): `run_labeling` returns `StepFailure` on any non-zero `label_articles.py` exit (exit 2 included, owner's decision), and `check_labeling_quality` on a clean exit that did nothing with articles pending, so #75's escalation counts both. Failures are counted once per article across retries (`failed_attempts` keeps the sum), the error rate is over attempted articles and is `unknown` (not 0%) without a denominator or with degraded counts, and a failed run's email subject is "Daily Labeling FAILED" with its cause
- **2026-11-02**: Relabel rows stored under an earlier prompt (#245, D041, overriding D040 §5). `scripts/backfill_relabel.py --mode 245-relabel` selects LLM-decided `labeled` rows (judged under an earlier version, or before D038) and `skipped`/`false_positive` rows judged under an earlier version, labeled first; human rulings, human-reviewed labels and possible hand moves (a `labeled` row with a reason or no label) are left out, and the pass ends when a row has a judgment under the production version. Runs are tagged `245-relabel`, with their own `--max-cost` spend and `--report`. A reply that is not `labeled` now deletes the article's non-human brand labels and their evidence (`delete_llm_brand_labels`), so a labeled row relabeled negative keeps none
- **2026-11-02**: Prompt v1.13.0 is production (#230 PR2, D040). It met D040's bar in eval run 2 against v1.12.0 on Haiku 5.5 at effort medium: 42 of 48 owner-ruling cases (v1.12.0: 16) and 25 of 27 ruled-category cases (v1.12.0: 14), with no parse failures, refusals or truncated replies (report `v1.12.0_vs_v1.13.0_20261101T100534Z`, commit `10405fc`; hashes `dc8d18caea25` / `f9e786d07439`, schema `96064689a1f3`, pinned in `tests/test_owner_rulings_prompt.py`). v1.12.0 is superseded. Rows stored under earlier prompts are relabeled by #245, which overrides D040 §5
- **2026-10-31**: Candidate prompt v1.13.0 states the owner's policy rulings from #192's backfill review (#230, D040), revised after #234: job cuts the brand announces or carries out are Social -1 wherever reported (automation-driven too; cost-cutting language is not cuts), a data breach is Digital -1 (Governance on board oversight), activist or concentrating stakes and board fights are Governance, sponsorships, brand-hosted events and celebrity pieces are not Social while a quantified charity donation is, one passing sentence carries no category (a reported workforce reduction excepted), a template stock page with an appended news summary is `mention_only`, Allbirds' AI pivot is another entity unless the sale of the shoe business is part of the subject, and the Can-Am Spyder is another entity. Cases in `prompts/labeling/eval_cases/owner_rulings_192.json` (and `fbefe459` in `ruling_1`). `compare_prompts.py` takes a repeatable `--case-file` (conflicting expectations refused), scores `expected.sentiments`, counts all-failed cases as unanswered, prints D040's per-ruling roll-up (with its falsifier verdict for v1.13.0 against v1.12.0 only), splits accuracy by stratum, records the commit, tracked changes and each case file's sha256 before any call, and refuses a paid run from a tree with tracked changes. Production stays v1.12.0 until the eval meets D040's bar; promotion is #230 PR2
- **2026-10-30**: The owner's rulings are made consistent (#234): `fbefe459` (Puma earnings call) is `labeled`, Social −1 for its job cuts, as `a70e6272`'s are; 6 Allbirds rows whose subject includes the sale of the shoe business move from `false_positive` to `skipped` (a passing mention stays `false_positive`). `HUMAN_RULINGS`, the eval case and the DB match, and a test checks cases against rulings. `fix_label.py update --manual` stores a human marker as the reason (`MANUAL_SKIP_REASON` for `skipped`, read as `human`); a free-text reason is not offered. Unblocks #230
- **2026-10-28**: `HUMAN_RULINGS` adds 86 owner rulings from #192's backfill review (110 in all; record on #192, 2026-10-28; the 3 `unlabelable` rulings are left out). The FP export reads them as `human`, the backfill leaves them out, and `compare_prompts.py --human-rulings` evaluates 110 articles. Policy rulings from the review are #230
- **2026-10-27**: The backfill relabels `failed` rows (#86). `scripts/backfill_relabel.py` adds a fourth arm, `failed` (119 rows on 2026-10-27, most from a call that got no reply: credit, usage limit, invalid key), read through `fp_export_query(also_failed=True)`; the FP export is unchanged. A failed write has no timestamp, so the pass ends on `tried_reasons`: a `failed` row whose reason differs from the one the first tagged run recorded was failed by the backfill and is left out (`failed_in_backfill`); one whose status was kept is retried. The cron's retry policy (#86 options 1 and 2) stays open
- **2026-10-25**: Backfill tooling for #192's relabel (#192 PR3, D039). `scripts/backfill_relabel.py` relabels a cohort derived on each invocation (`select_backfill_cohort` in `src/data_collection/provenance.py`, which now also holds `fp_export_query`): unjudged skips at a reason a reply writes, LLM-decided `false_positive` rows, and judged skips since the production version's first run, each with no `brand_judgments` row. Human-ruled rows, possible hand moves (fail-closed: a negative whose reason is not a reply's `"<brand>: <reason>"`) and human-reviewed labels are left out, and each batch is decided again before it is labeled. `label_articles` takes `prefilter`, `dedupe_titles`, `run_tag`, `run_config` and `keep_status_without_reply` (defaults unchanged); the backfill bypasses the pre-filter, novelty and dedup, so `dispose_reply` decides the status of every reply, and a call that fails with no reply for a reason that is not transient keeps the article's status and stops the invocation after its batch (exit 4). Runs are tagged `192-backfill` and left out of `daily_labeling`'s run outcomes (its LLM analysis still samples relabeled articles; `AGENT_LLM_ANALYSIS=false` avoids that); each records its articles' prior status. Refusals before any call: a labeler that cannot be built, a prompt fallback, a non-production version, a model, effort or `max_tokens` unlike the registry's `model_recommendations` (or none recorded), an unfinished tagged run with no recorded worst case or a first one with no bound, an observed cost per call above the worst case, `--batch-size`/`--limit` below 1, and `--max-cost`. Run one invocation at a time. `check_labeler`, `prompt_input_chars` (`src/labeling/labeler.py`) and `worst_case_call_cost_usd` (`src/labeling/config.py`) are shared with the contrastive eval. The run itself follows, owner-gated
- **2026-10-24**: Each brand's content type is stored (#192, D038). A new `brand_judgments` table (migration 009; the pipeline's `init_db()` also creates it) holds one row per sent brand the reply judged, with reasoning, confidence, gated categories, prompt version, model and run, on every outcome the LLM decides, in the status write's session, replaced on relabel. `ReplyDisposition.judged` picks each brand's analysis. Readers of `brand_labels` are unchanged. Apply 009 before #192 PR3's backfill
- **2026-10-24**: A labeling failure after chunking no longer strands the article (#222). The pipeline writes no `embedded`/`chunked` status before the LLM call, so after a transient error or an exception the article keeps the status it had (`pending` stays selectable, a re-run skip keeps its reason and `skipped_at`). `chunked`/`embedded` stay valid for `fix_label.py` as legacy statuses; none were stored. Blocks #192 PR3's backfill
- **2026-10-23**: Prompt v1.12.0 is production, and `LABELING_MODEL` defaults to `claude-haiku-5-5` (#219): it passed its contrastive eval against v1.10.0 on Haiku 5.5 at effort medium (run 6; hashes `6ab0c3af777b` / `f9e786d07439`, schema `96064689a1f3`), after in-place revisions to the content-type boundaries between runs. The eval report checks a case's ruled categories (`expected.categories`). Run with `LABELING_MODEL=claude-haiku-5-5` and `LABELING_EFFORT=medium`. Next: #192 PR3's backfill
- **2026-10-22**: Candidate prompt v1.12.0 (#219, D037): each brand analysis writes `reasoning`, then a `content_type` (`other_entity`, `mention_only`, `retail_only`, `product`, `financial`, `business`) under structured outputs (`reply_schema.json`, sent as `output_config.format`); `BrandAnalysis` derives `is_sportswear_brand` and `not_sportswear_reason` from it and drops the categories of every type but `business`, recording them for the eval report. Sentiment measures the brand's conduct, not the article's stance (#117). A version without a schema is called as before. Production unchanged (v1.10.0) until v1.12.0's eval on Haiku 5.5
- **2026-10-22**: Candidate prompt v1.11.0 revised in place after failing its first contrastive eval (#215): a sale listing that also describes the product is `is_sportswear_brand: true` and a line of specs is a retail detail (the Brooks example moved to the true side, the Skechers example dropped), and judging every brand is not a reason to find a category for it. Four expected verdicts in the case file ruled `true` by the owner, and six cases added (five `false`, one `true`). The revised text failed its second eval (7 of 22 Product cases wrong, all on the `false` side), so v1.11.0 stays frozen as the evaluated record and v1.12.0 supersedes it. Production unchanged (v1.10.0)
- **2026-10-20**: Contrastive evaluation of labeling prompt versions (#192 PR2a, D036). `scripts/compare_prompts.py` + `src/evaluation/` label the same articles fresh under a baseline and a candidate prompt, write nothing to the database, and report four-class transitions (unjudged vs judged skips, plus failed calls), the newly-labeled rate, sportswear flips, compliance, duplicates, truncation at `max_tokens`, stability and Product-article accuracy; before any call it refuses equal versions, an unloadable version, a labeler that fell back to the hardcoded prompt, and a worst-case cost over `--max-cost`. A promotion is judged against D036's criteria, and the hashes evaluated are the hashes promoted (v1.11.0's are pinned in `tests/test_labeling_prompts.py`). Named cases: `prompts/labeling/eval_cases/`. `labeling_runs.incomplete_replies` stores the run summary's counter (migration 008; apply before running). `src/labeling/article_input.py` holds the content rule the pipeline and the comparison share, and `llm_cost_usd` in `src/labeling/config.py` prices tokens from the one rate table. Production prompt unchanged (v1.10.0)
- **2026-10-20**: The FP skip threshold derives from the served model by default (#141 PR2, D035 §4). The labeling pipeline skips an article below the threshold the FP API served with its prediction; `FP_SKIP_LLM_THRESHOLD` is an optional override (0 to 1, checked when a `LabelingPipeline` is built, not at import, so an out-of-range value does not stop agent workflows; a non-number still fails at import, #211), logged beside the served threshold once per batch the FP API answers, and `threshold_used` records the value applied. A batch that raises records the override, or `FP_FAILED_BATCH_THRESHOLD` (0.5), for every article. Where the environment sets the override, behavior is unchanged until it is removed; a pointer move does not move it (`docs/MLOPS.md`)
- **2026-10-19**: The registry entry binds the served FP threshold (#141 PR1, D035). `check_registered_bytes` (`src/deployment/versioning.py`), run by the build guard and by pointer moves, refuses a config whose `threshold` is not exactly the entry's, or is missing or not a number; FP `v2.4.0`'s entry threshold was reconciled to its config's full-precision value (a one-off hand edit, D035 §3). `write_version` takes the entry's threshold from the config it stamps, at full precision, and the writers refuse a config without one before their side effects. D035 also decides that the LLM-skip threshold will derive from the served model's threshold, with `FP_SKIP_LLM_THRESHOLD` as an optional override; #141 PR2 implements that, and until then the pipeline is unchanged
- **2026-10-18**: Supported image builds use only the registry pointer's registered bytes (#172, D034). The Dockerfile's builder stage runs `check_build_artifact` (`src/deployment/versioning.py`, run by path under `python -I`), which refuses a `null` pointer by name (EP), an unregistered or hashless pointer, a joblib whose sha256 is not the entry's, and a config not stamped with the pointer and that hash; the runtime stage copies the checked files from the builder and `registry.json` stays out of it. `deploy.yml`'s model-file checks are deleted. `--build-arg SKIP_MODEL_GUARD=true` is for a local candidate smoke test only, never through compose. `registry.check_pointer_move` shares the byte check. Refusals and reconciliation: `docs/DEPLOYMENT.md`
- **2026-10-18**: Registry version names are immutable (#189, D033). Every registry writer refuses an existing or malformed name before any side effect (for `register_model.py`, before MLflow registration only with `--update-registry`), then writes through `write_version` (`src/deployment/registry.py`), which checks the name again, records `pipeline_sha256` in the entry and stamps the same hash into the config. New versions are numbered from the highest registered version, so `retrain.py`'s default no longer collides with `v2.5.0`. `promote_model.py --pointer-only` moves `production` to an existing version without rewriting it, and refuses unless the entry's hash matches the `models/` joblib and the config stamp. FP `v2.4.0` records its hash (a one-off hand edit); a move to any other version registered before #189 is refused until that version is reconciled
- **2026-10-16**: The labeling prompt judges every brand (#192 PR1, D032). Prompt v1.11.0 (registered as a candidate; production stays v1.10.0 until #192 PR2's eval) asks for every brand sent with `is_sportswear_brand` set, empty `categories` when no ESG category applies, and states one Product-article rule judged per brand (`true` if the article describes or evaluates the brand's product or reports its release; `false` if it gives the brand only retail details). Under every prompt version, `dispose_reply` (`src/labeling/disposition.py`) decides the article's status; a reply that is all non-sportswear and leaves out a sent brand is now `skipped` / "Some brands not judged; the rest not sportswear" (unjudged in the FP export) instead of `false_positive`, and an analysis with no `is_sportswear_brand` and no applicable category counts as left out. The run summary prints `Incomplete replies`
- **2026-10-16**: EP usage instructions say EP is on hold (#185, after #180). The README diagrams, checklist and Classifier Deployment section, the `ep`/`all` deploy options in `.github/DEPLOYMENT_SETUP.md`, `docs/ML_ZOOMCAMP_GUIDE.md` and `scripts/deploy_cloudrun.sh`, and the EP examples in `Dockerfile`, `scripts/predict.py`, `scripts/train.py`, `prompts/workflow_learning/project_context.md`, `docs/DEPLOYMENT.md` and the ep3 notebook's Next Steps cell now say EP is on hold. Images build from the working tree, so with ep3's output in `models/` an EP build or `deploy_cloudrun.sh ep` uses an EP model that is not registered (`docs/MLOPS.md`). No behavior change
- **2026-10-15**: The FP training export records where each label came from and leaves out labels nobody but the classifier decided (#154 PR1, D030). `label_source` is derived at export time in `src/data_collection/provenance.py` (`llm`, `pre_classifier`, `human`, `unattributed`, plus the default-excluded `fp_classifier`, `unjudged` and `rule`). The export excludes classifier-only negatives (latest FP prediction a skip, stored reason still that skip's), skips that never judged sportswear status, and `cleanup_false_positives.py`'s keyword-sweep negatives, with one `--include-*` flag per cohort and an opt-in `--attested-before` tier. The exclusion shifts the class balance; the export prints what it excluded and both classes by source. Rows are ordered by article id so splits are reproducible. Skip-reason and FP action strings are named constants in `src/data_collection/models.py`, shared with `pipeline.py`. The human rulings from #182 are a code list until #143's audit log; D-9.3's confirmed-sample carve-back moved to #146. The registry's production F2 predates the exclusion, so #154 PR2 (retrain, still open) compares like-for-like
- **2026-10-09**: Puma label audit for the FP training set (#182). `notebooks/fp_label_audit_puma.ipynb` is a read-only triage of Puma-brand training rows in both directions, with policy-correct negatives (template stock articles, another meaning of the name) set aside. Human-ruled corrections are applied outside git and recorded on #182. Root cause found: a "no ESG" reply never judges sportswear status, but the FP export counts it as a positive; #154 PR1 (open) is to exclude such rows, and #192 (open) to fix the prompt
- **2026-10-01**: The EP registry pointer is retired while EP is on hold (#180, D029). `ep.production` is `null`; the v1.0.0 record stays as the reference for a retrained EP. The unpromoted SVM artifacts from `2a14794` are deleted (recoverable from that commit), so `deploy.yml`'s `deploy-ep` job fails at its model-file check and an EP image cannot be built from the tree; `ep-classifier-api` is behind the compose `ep` profile. `tests/test_committed_model_registry.py` pins the retired EP entry and checks that git tracks no `models/ep_*` file. With no pointer, nothing compares a retrained EP with v1.0.0; that is proposed to #172
- **2026-09-30**: The FP registry pointer, committed artifact and the model served to the labeling pipeline agree on v2.4.0 (#176, D028). v2.4.0's bytes (from `aa1e589`) are committed and the pointer moved from v2.5.0; `FPFeatureTransformer.__setstate__` defaults `include_negative_context` to `True` for pickles that predate it, without which v2.4.0 fails every prediction under today's code. `tests/test_committed_model_registry.py` checks the committed stamp against the pointer and joblib, and the committed artifact's probabilities against recorded values; EP is an expected failure until #180. No container was rebuilt, and the drift reference needs no regeneration
- **2026-09-29**: Which FP/EP models are served, registered and committed is established (#175). The local FP container the labeling pipeline calls serves registry v2.4.0's bytes, the `fp.production` pointer names v2.5.0, and the committed artifact is an unpromoted candidate. EP v1.0.0's bytes are not in git and nothing serves EP. `docs/MLOPS.md` states the invariant (the pointer decides what is built and deployed, enforced once #172 lands) and lists the divergence points, each with a proposed fix (or none) and owner. The evidence and timeline are in #175's comments. D027 records the #172 split
- **2026-09-28**: FP predictions record the version of the artifact the API loaded - every registry writer stamps `version` + `pipeline_sha256` into the artifact config (`src/deployment/versioning.py`), the API reports it only when the hash matches the loaded joblib, `/model/info` returns `version` + `artifact_sha256`, and a missing version is recorded as `unversioned`/`unreported`/`unavailable` instead of `unknown`; from merge the running image's rows record `unreported`, a rebuild from the current tree gives `unversioned`, and which artifact to serve is #172; the drift-reference regeneration rule now names drift columns only (#115, D026)
- **2026-09-27**: Drift is report-only in the `drift_monitoring` workflow - a `degraded` drift verdict no longer recommends retraining or sends any notification; every non-dry-run run of the alert step records `drift_not_alerted` (`reason: drift_report_only` when drift was the only finding), `send_drift_notification` is deleted, the check-failure alert is unchanged, and the opt-in `monitor_drift.py --alert` webhook is out of scope; no email no longer means no drift (#140, D025)
- **2026-09-27**: An FP skip reason states the stored risk band instead of always claiming "High-confidence false positive", and the run summary and `daily_labeling` report count skips outside the `low` band (`fp_skipped_not_low`); the skip decision is unchanged (#116, D024)
- **2026-09-26**: A drift check that could not assess a core column says so - every offered Evidently column is assessed or recorded in `columns_skipped` with a reason (`no metric returned` catches a renamed metric), core columns on both paths share one set of input checks, and an offered core column that was not assessed makes the check indeterminate on both paths; brand shortfall and a core column missing from the reference stay record-only (#105, D023)
- **2026-09-25**: What a drift check assessed reaches the run archive - `COVERAGE_KEYS` + `columns_checked` are carried by every `DriftReport`, emitted in the machine-readable summary, and copied into the drift workflow's context, report and run archive (a NOTE on partial coverage, and in the `degraded` alert); `null` means not recorded or not applicable, and the fields are a record, not a verdict input (#104, D022)
- **2026-09-25**: A drift reference no longer contains the default comparison window, and says which window it is - `--create-reference` ends at the default comparison window's start (`DEFAULT_DRIFT_WINDOW_DAYS`), and the requested window is stored in the parquet and reported with each drift result that loaded a reference; the gated-off EP drift skip fails the run when at least `DRIFT_MIN_SAMPLE_SIZE` EP predictions were recorded in the drift window (#97, #96)
- **2026-09-23**: The test suite can no longer write into the real agent run archive - a per-test autouse `_isolate_agent_state` fixture plus a `pytest_configure` redirect that runs before `src.agent`'s import-time singletons are built, pinned by `tests/test_agent_state_isolation.py` (#124)
- **2026-09-16**: A workflow that runs and fails every time is escalated - `archive.consecutive_failures()`, two new `run_audit` steps carrying a high-water mark in the auditor's own archived context, delivery-gated so a failed send retries, and `AGENT_CONSECUTIVE_FAILURE_THRESHOLD` parsed at the point of use rather than at import (#75)
- **2026-09-14**: The run archive is read, so a workflow that stops running is detected - `src/agent/archive.py` as the shared reader, a `run_audit` liveness workflow on its own sub-daily cadence, a one-shot `scripts/audit_archive.py` sweep for runs that reported success over a failure, and a stalled job mapped to `degraded` rather than `unknown` (#76)
- **2026-09-11**: `backup_db.sh` distinguishes "could not check Docker" from "container is not running" - the `docker ps | grep -q` pipeline replaced by a captured query, so the failing command's own output is shown under a label instead of reaching stderr unattributed; an exit-code contract (`2` = never established / `unknown`, `3` = checked and absent, `1` stays generic); whole-line literal name matching; and `status` reporting partial results instead of aborting (#93)
- **2026-09-09**: The health verdict becomes a shared contract - `verdict_of`/`summarize`/`unresolved` in `src/agent/health.py`, a reusable `fail_on_unresolved_verdicts()` gate in `base.py` returning `StepFailure`, drift's hand-rolled bridge retired onto it, and a non-vacuous "all healthy" (#74)
- **2026-09-08**: A step that reports its own failure now marks the workflow FAILED - `StepFailure` return contract, one shared `_finalize()` for `run()`/`resume()`, a FAILED step beats a pause, and `WorkflowState.error` echoes the real step errors (#73)
- **2026-09-07**: A failed drift check no longer reports "all classifiers healthy" - typed `DriftReport.indeterminate`, a 0/1/2 exit-code contract, `HealthVerdict` vocabulary, explicit EP skip, and a workflow that fails when a check produced no verdict (#71)
- **2026-09-06**: A failed `pg_dump` no longer records a good backup - `set -eo pipefail` plus reachable failure branches in `scripts/backup_db.sh`, so a truncated archive is removed instead of rotated (#89)
- **2026-09-05**: Labeling retry no longer erases a run's results - partial-failure exit code, `labeling_runs` outcome columns as the metrics source, stderr tail on failure (#81)
- **2026-09-05**: JSON parser recovers LLM responses that quote the article verbatim - interior-quote escaping, staged repair, error-position logging (#82)
- **2026-02-26**: Workflow learning ↔ experiment log bridge - decision extraction from narration, KB seeding, heuristic CLI, replay-time knowledge consultation
- **2026-02-26**: Experiment log workflow integration - automatic experiment tracking in model training workflow with LLM reflection
- **2026-02-26**: Experiment log schema - YAML-based experiment store with RL-parallel structure (state/action/observation/reward/reflection)
- **2026-02-16**: Workflow learning module - record workflows via Screenpipe and generate Agent Skills with Claude analysis
- **2026-02-11**: Scorecard history storage - daily snapshots saved to `scorecard_snapshots` and `scorecard_brand_scores` tables
- **2026-01-27**: Domain blacklist for data collection - block low-quality sources via `BLOCKED_DOMAINS`
- **2026-01-26**: Sustainability scorecard for website - brand ranking with deduplication
- **2026-01-20**: Cross-encoder reranking for evidence quality

**Stock article classification guidelines:** See [docs/LABELING.md#stock-article-classification](docs/LABELING.md#stock-article-classification)
