# AI-Based Article Labeling Pipeline

This document provides detailed information about the LLM-based labeling pipeline used to generate training data for the ML classifiers.

> **Quick Start:** For a high-level overview, see the [main README](../README.md#ai-based-article-labeling).

## Overview

The project uses Claude to label articles with ESG categories, sentiment, and supporting evidence. This labeled data is then used to train ML classifiers that can perform routine classification at scale.

## LLM Labeling Workflow

The LLM labeling pipeline processes articles through these steps:

1. **Chunking**: Articles are split into paragraph-based chunks (~500 tokens each) with character position tracking
2. **Embedding**: Chunks are embedded using OpenAI's `text-embedding-3-small` model for semantic search
3. **LLM Labeling**: Claude analyzes each article and returns structured JSON with:
   - Per-brand ESG category labels (Environmental, Social, Governance, Digital Transformation)
   - Ternary sentiment for each category (+1 positive, 0 neutral, -1 negative)
   - Supporting evidence quotes from the article
   - Confidence score and reasoning
4. **Evidence Matching**: Evidence excerpts are linked back to article chunks via exact match, fuzzy match, or embedding similarity

The labeled data is then exported to train ML classifiers that can handle routine classification at scale.

## Data Labeling Scope

Articles are only labeled if they are **primarily about** the sportswear brand's activities. The labeling pipeline filters out two types of false positives:

**1. Brand Name Conflicts**: When a brand name refers to something other than the sportswear company:
- "Puma" (the animal), "Patagonia" (the region), "Columbia" (the country/university)
- "Vans" (vehicles), "Anta" (Indian political district), "Decathlon" (investment firms)

**2. Tangential Brand Mentions**: When the brand name correctly refers to the sportswear company, but the article is not actually about that brand:
- Former executives now working at other companies (e.g., "Ex-Nike VP joins Tech Startup")
- Biographical context in profiles about people who no longer work at the brand
- Articles about other companies that briefly mention a sportswear brand for comparison

**Key Test**: Is this article primarily about the sportswear brand's current activities, products, or ESG initiatives? If the brand is only mentioned as background context, historical reference, or biographical detail, it should be marked as a false positive.

## Running the Labeling Pipeline

```bash
# Check labeling statistics
uv run python scripts/label_articles.py --stats

# Test with dry run (doesn't save to database)
uv run python scripts/label_articles.py --dry-run --batch-size 5

# Label a batch of articles
uv run python scripts/label_articles.py --batch-size 10

# Label a specific article by UUID
uv run python scripts/label_articles.py --article-id 12345678-1234-1234-1234-123456789abc

# Skip embedding generation (faster but no semantic evidence matching)
uv run python scripts/label_articles.py --batch-size 10 --skip-embedding

# Verbose mode for debugging
uv run python scripts/label_articles.py --batch-size 5 -v
```

## Labeling Command-Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--batch-size N` | Number of articles to process | 10 |
| `--dry-run` | Show what would be done without saving | False |
| `--article-id UUID` | Label a specific article | - |
| `--skip-chunking` | Skip chunking for articles that already have chunks | False |
| `--skip-embedding` | Skip embedding generation | False |
| `--stats` | Show labeling statistics and exit | False |
| `-v, --verbose` | Enable verbose/debug logging | False |

## Cost Estimation

LLM prices and each model's request surface (whether it takes `temperature` or `output_config.effort`, and its default `max_tokens`) are in `LABELING_MODELS` in `src/labeling/config.py`, matched on the exact id or the id plus a `-YYYYMMDD` snapshot date. A labeler for a model with no entry is refused before any call. Haiku 5.5 and Sonnet 5.5 (the FP census's model, #155) think by default: the labeler reads the reply's text blocks by type, sends no sampling parameters and sends its effort (`LABELING_EFFORT`, default `medium`, unless the caller passes one, as the FP census's `--effort` does), and records a refusal (`stop_reason: "refusal"`; the labeler sends no server-side `fallbacks`, which Haiku 5.5 does not offer) as a failed article with error type `refusal`. Neither a refusal nor a reply that stopped at `max_tokens` and did not parse is retried; find them with `labeling_error LIKE 'Model declined the request%'` or `LIKE 'Reply stopped at max_tokens%'` (`FAILED_REFUSAL_PREFIX`, `FAILED_MAX_TOKENS_PREFIX` in `src/data_collection/models.py`). Each run's config JSON records the model and effort it ran (`labeling_runs` has no model column).

| Component | Approximate Cost |
|-----------|------------------|
| OpenAI embeddings (text-embedding-3-small) | ~$0.02 per 1000 articles |
| Claude labeling | ~$3-5 per 1000 articles (Haiku 4.5) |
| **Total** | **~$3-5 per 1000 articles** |

## Promoting a Prompt Version (Contrastive Evaluation)

A prompt version becomes production (`registry.json`'s `production`) only after a contrastive evaluation, judged against criteria fixed before the run (D036). `scripts/compare_prompts.py` labels the same articles fresh under the baseline (by default the prompt the pipeline runs) and the candidate, and writes nothing to the database. A prompt contrast holds the model fixed; a model contrast (below) holds the prompt fixed. Each reply's outcome comes from `dispose_reply`, as in the pipeline.

The same harness compares two models, or one model at two efforts, under one prompt version (#212): pass `--baseline-model` / `--candidate-model` (or `--baseline-effort` / `--candidate-effort`) and leave out `--candidate`, which defaults to the baseline's version. A side is a prompt version and a call (model and effort), and the two sides must differ in exactly one of them.

```bash
# Haiku 4.5 vs Haiku 5.5 under one prompt version; drop --dry-run to run
uv run python scripts/compare_prompts.py --baseline v1.11.0 \
  --baseline-model claude-haiku-4-5-20251001 --candidate-model claude-haiku-5-5 --effort medium \
  --case-file prompts/labeling/eval_cases/product_and_stability.json \
  --sample-size 100 --most-brands 10 --human-rulings --dry-run
```

Each side's `max_tokens` defaults to its model's (`LABELING_MODELS` in `src/labeling/config.py`: 2000 for Haiku 4.5, 8000 for Haiku 5.5, whose thinking counts toward the cap); `--max-tokens` sets both. `--effort` (default `LABELING_EFFORT`) sets both sides' effort, and is sent only to a model that takes it, so asking Haiku 4.5 for two efforts is refused as equal sides. Models are compared by table key, so an alias and its dated snapshot count as one model. The noise floor counts articles stored under the baseline's prompt version *and* model; under a prompt version that was promoted recently, few or none qualify, and the report says when the floor is empty.

```bash
# Selection and worst-case cost, no API call
uv run python scripts/compare_prompts.py --candidate v1.11.0 \
  --case-file prompts/labeling/eval_cases/product_and_stability.json \
  --sample-size 100 --most-brands 10 --human-rulings --dry-run

# The run; stops before a pair of calls could take spend past --max-cost (USD)
uv run python scripts/compare_prompts.py --candidate v1.11.0 \
  --case-file prompts/labeling/eval_cases/product_and_stability.json \
  --sample-size 100 --most-brands 10 --human-rulings --max-cost 10

# Several case files in one run (#230): the regression cases and the owner's rulings
uv run python scripts/compare_prompts.py --baseline v1.12.0 --candidate v1.13.0 \
  --case-file prompts/labeling/eval_cases/product_and_stability.json \
  --case-file prompts/labeling/eval_cases/owner_rulings_192.json \
  --sample-size 100 --most-brands 10 --human-rulings --dry-run
```

`--case-file` may be repeated (#230, D040). An article in two files keeps one expectation: the two must be equal, or one file must have none; any other difference, and an article listed twice in one file, is refused before the database is read. Strata are joined, the larger repeat count is kept and the notes are concatenated. Before any call the script reads the commit, whether the tree differs from it, and each case file's sha256, and the report records them with the case files. A paid run is refused when tracked files differ from the commit, a file under `prompts/labeling/` is not tracked (ignored files included), a case file is not tracked (untracked, ignored or outside the repository), or git cannot report the tree's state (#239); a dry run warns instead. A tracked file git is told to ignore changes to (`skip-worktree`, `assume-unchanged`) is not checked; the prompt and case-file hashes still record what ran.

A case may declare `owner_ruled` (#275, D045). `true` says its expectation is the owner's ruling on the article; the article must then be in `HUMAN_RULINGS` at the status the expectation maps to: not sportswear is `false_positive`, ruled categories are `labeled`, ruled no category (`categories: []`, or a stratum that expects none: `product_true`, `product_false`, `product_gray`, `financial`, `no_category`) is `skipped`, categories not ruled only rule out `false_positive`, and a case with no expectation must be ruled and, in a no-category stratum, not `labeled`. `false` does **not** mean "not ruled": it says the article is ruled but this brand's expectation is not its ruling (a multi-brand article, and refused on an article with fewer than two brands when the comparison builds it); the article must still be ruled, a sportswear expectation still rules out `false_positive`, and ruled categories still need `labeled`. A case on an article in `HUMAN_RULINGS` must declare one or the other. Two files that declare the same article differently are refused. Any disagreement refuses a paid run, before the database is read (a dry run warns), and the test suite checks every file in `prompts/labeling/eval_cases/`. Adding a case on a ruled article, or a ruling on a case's article, needs the other side in the same change.

- **Articles.** Named cases (`prompts/labeling/eval_cases/`, reusable for any candidate: #182's stability set with repeats, Product-article cases with the verdict v1.11.0's rule gives one brand, gray-zone cases reported but not scored; #230's cases for the owner's policy rulings from #192's backfill review, in `owner_rulings_192.json`); a seeded random sample, within `--since-days`, of articles whose stored status came from a reply of the labeling LLM (label source `llm` or `unjudged`, leaving out the skips written before any LLM call); the articles of that kind with the most brands, from the whole database; and the articles a human ruled on in #182 and #192's backfill review (`HUMAN_RULINGS`). The content sent is the pipeline's (`src/labeling/article_input.py`). The baseline defaults to the prompt the pipeline runs (`LABELING_PROMPT_VERSION`, else the registry's production).
- **Guards.** Before any call, the script refuses two sides that are equal or that differ in both prompt and call, a model with no entry in `LABELING_MODELS`, an unknown effort level, a version that does not load, a labeler that runs another model or effort, a labeler that fell back to the hardcoded prompt (it reports `legacy`), a case expecting a verdict for a brand its article does not list, a case file that does not parse (an expected sentiment must be -1, 0 or 1, for a category the case also rules) or that conflicts with another (above), a paid run from a tree that differs from the commit or whose state git cannot report (above), and a run whose worst-case cost exceeds `--max-cost` (a dry run only warns of these last two). The dry run logs each case whose title matches a quoted example in the candidate prompt (`prompt-example case:`); such a case leaves the accuracy count, so check that none of the cases a candidate is meant to be judged on is listed.
- **Report** (`data/evaluation/comparisons/`, not committed): outcome transitions over four classes (`labeled`, judged skip, unjudged skip, `false_positive`) plus `failed` for a call that errored or did not parse; the newly-labeled rate over the baseline's non-labeled replies, by class; per-brand sportswear flips; category flips on brands both versions labeled, and brands only one labeled; sentiment agreement; every-brand compliance (no sent brand left out, as `labeling_runs.incomplete_replies` counts) and duplicate entries per version; output tokens, including on the most-brands articles, with a reply counted as truncated when the API stopped it at `max_tokens` (output tokens include thinking, so the count is not the test); refusals, apart from parse failures; stability across repeats, with a case the spend cap cut short marked incomplete; sportswear-verdict accuracy per case (correct, wrong, or not judged when no reply judged the brand), over every case file, with each miss's strata and a per-stratum table so the Product-article cases (`product_*`) read apart from the others, leaving out cases whose article is the source of a quoted example in the candidate prompt; the score answering `true` for every judged case, across every case file, would get, the bar a rule has to beat; for a content-type candidate (v1.12.0, D037), the content types stated, the categories kept on the expected brand of a Product, financial or no-category case, or on any brand of one that names none (there should be none), and every category the content type dropped, each to be read; for a case that rules its brand's categories (`expected.categories` in the case file), whether every answered reply gave exactly those (unanswered when every reply failed), with what was missing or extra (a type that keeps no category loses a ruled label silently, since the gate only lists categories a reply gave); for a case that also rules their sentiments (`expected.sentiments`, #230), whether every reply that kept a ruled category gave it the ruled sentiment (matched, mismatched, not assessed when an answered reply exists and none kept one, a case already a miss under categories, or unanswered when every reply failed); an owner-ruling roll-up per family in `RULING_FAMILIES` (`src/evaluation/comparator.py`): D040's `ruling_1` to `ruling_8`, D046's v1.14.0 corrections and guards (#248), and D049's v1.15.0 corrections and guards (#290); a case passes when every answered reply has the expected side, the ruled categories and the ruled sentiments, and each listed case gives its `answered` and `passed_replies` counts; a family with a per-case bar (D049's, at least four passing replies) also lists every case's bar outcome and gives its falsifier from the bar's rate; each family with a falsifier gets its decision's verdict against the baseline's rate for the pair it was fixed for (D040: v1.13.0 against v1.12.0; D046's corrections: v1.14.0 against v1.13.0; D049's corrections: v1.15.0 against v1.14.0) and `not applicable` for any other pair, and the guard families have no falsifier (D046 §4 compares the candidate's failures with the baseline's; a computed list is #281); a family whose falsifier applies to the pair is shown even with no case; a noise floor (random-sample articles stored as labeled under the baseline prompt and model whose fresh baseline call answered, and how many of those it still labels); cost.
- **Criteria (D036).** No parse failures; no refusals, or each one read and explained (a refused reply is `failed`, which leaves it out of compliance and the newly-labeled rates, so refusals would otherwise flatter the candidate); no reply at `max_tokens`; candidate every-brand compliance at least 95%; each stability case consistent across repeats or explained; each Product-article case on its expected side or the miss explained; a human reads every labeled to non-labeled and non-labeled to labeled transition and every per-brand sportswear flip. A candidate may add criteria of its own, fixed before its run in its decision (v1.13.0's are D040's). The prompt hashes promoted are the hashes evaluated, and so is the reply schema's hash for a version that has one (the report prints it as `system/user/schema <hash>`); a text or schema change after the run needs a new run.

## Backfill Relabel (#192, D039)

`scripts/backfill_relabel.py` relabels, under the production prompt, the rows whose status the labeling LLM decided, or could decide, with no stored judgment per brand (`brand_judgments`, D038), and the `failed` rows the LLM never judged (#86). The cohort is derived on each invocation (`select_backfill_cohort` in `src/data_collection/provenance.py`), from the FP export's rows and `label_source`, plus the `failed` rows, which the export does not read:

| Arm | Rows |
|---|---|
| `unjudged` | `unjudged` skips at a reason a reply writes or wrote ("No ESG content found", "Some brands not judged; the rest not sportswear", and "No sportswear brand ESG content" from the pipeline before #200) |
| `false_positive` | `false_positive` rows sourced `llm` or `pre_classifier` |
| `judged_skip` | judged skips (`llm`/`pre_classifier`) skipped since the production version's first run |
| `failed` | `failed` rows, whatever the error (#86). Most never reached the LLM: a credit balance too low, a usage limit, an invalid key. A failed write records no timestamp, so a row a tagged run tried and left `failed` with another reason is not retried (`failed_in_backfill`) |

Every arm needs no `brand_judgments` row, at least one brand, and content the pipeline would send. Left out and reported, never relabeled: `HUMAN_RULINGS` ids whatever their status and other `human` rows; articles with a `brand_labels` row a human reviewed or wrote; skips the pipeline writes before any LLM call; and **possible hand moves**. `fix_label.py update` keeps the old reason, or with `--manual` stores a human marker (`FP_REASON_MANUAL`, `MANUAL_SKIP_REASON`), never a reply's form (#234), so the `false_positive` arm takes only a reason in the form a reply writes, `"<brand>: <reason>"` (joined by `"; "`) for a brand the article mentions; every other reason (a labeler error kept by a move from `failed`, a skip reason, a title-duplicate reason, a reason a human wrote, none, an FP classifier skip's reason) is left out, until #143's audit log records such moves. The dry run lists the reasons it left out.

Each article goes through `LabelingPipeline.label_articles(prefilter=False, dedupe_titles=False, keep_status_without_reply=True)`: no novelty score, no FP call, no `classifier_predictions` row, no title dedup, so `dispose_reply` decides the status of every reply; a reply the labeler could not use (a refusal, a parse failure, a `max_tokens` stop) is written `failed` by the pipeline, and the script sets no status. A relabeled row keeps its era's `label_source` (`llm` or `pre_classifier`).

```bash
# Cohort by arm, reason and month, what is left out, and the cost bounds; no API call, no write
uv run python scripts/backfill_relabel.py --dry-run

# A first slice, then the rest; stops before a batch whose worst case would take spend past --max-cost
uv run python scripts/backfill_relabel.py --limit 50 --max-cost 5
uv run python scripts/backfill_relabel.py --max-cost 30

# What the tagged runs did so far
uv run python scripts/backfill_relabel.py --report
```

- **Runs.** One `labeling_runs` row per batch (`--batch-size`, default 25), tagged `config["run_tag"] = "192-backfill"`; `daily_labeling`'s run outcomes (counts, rates, cost) leave tagged runs out. Its LLM analysis samples articles by `labeled_at`/`skipped_at`, so while the backfill runs it samples relabeled ones; set `AGENT_LLM_ANALYSIS=false` for the backfill's days to avoid that. Each run's `config["run_config"]` records every article's status, reason and arm from before the relabel (`prior`), the rows its recheck dropped, the bound, and the batch's worst-case cost.
- **Recheck.** Each batch is decided again just before it is labeled, with the same cutoff and bound; a row whose arm, status or reason changed since selection (a move by hand, a label a human reviewed) is dropped and logged, and recorded in the batch's run config when the rest of the batch still runs (a batch the recheck empties is not run, so its rows are only logged).
- **One pass.** Every outcome but a transient failure, a call that failed with no reply, or a raised exception leaves the cohort: an LLM-decided outcome writes judgments, a reply the labeler could not use is `failed` with the labeler's error, which differs from the reason the tagged run recorded before the relabel, and a skip still unjudged is dated past the bound (recorded by the first tagged run), so it is not retried. A `failed` row that fails again with the same text (a second parse failure) is retried on each invocation. A transient failure, a call that failed with no reply, or a raised exception keeps the article's status, and the next invocation retries it.
- **Stops.** A call that fails with no reply for a reason that is not transient (a revoked key, credit used up) keeps the article's status instead of writing `failed`, which would take it out of the cohort and the FP export for good; that, or an exception that is not transient, stops the invocation after its batch (exit 4). Exit codes: 0 done, 2 refused, 3 stopped before a batch that would pass `--max-cost`, 4 stopped after an error that is not transient; an uncaught error exits 1.
- **Refusals before any call.** A labeler that cannot be built (no API key), fell back to the hardcoded prompt or loaded another version; `LABELING_PROMPT_VERSION` naming a version that is not production; a production entry with no `model_recommendations` model or `max_tokens`, or a model, effort or `max_tokens` unlike them (set `LABELING_MODEL` and `LABELING_EFFORT` to match); an unfinished tagged run that recorded no worst case, or a first tagged run that recorded no bound; a recorded cost per call, over finished untagged runs of that version on that model, above the mean worst case per call; `--batch-size` or `--limit` below 1; and spend so far plus the first batch's worst case above `--max-cost`. A run needs `--max-cost`.
- **Spend** is the recorded cost of finished tagged runs plus each unfinished one at its recorded batch worst case, read before every batch, so the cap holds across invocations for every call that returned usage (a call whose article then raised is counted from the labeler's totals; a retry after a client-side timeout may be billed and is not). The worst case (`worst_case_call_cost_usd`, shared with the contrastive eval) covers the LLM call; a run's recorded cost also carries a small embedding estimate.
- **One invocation at a time.** Nothing locks the cohort, so a second invocation would pay again for the same articles; the cap still holds, since it counts the other's unfinished runs.
- **Before the run:** apply `migrations/009_brand_judgments.sql`.
- **Report** (printed at the end of a run, or with `--report`): prior → current status and source by arm, brand judgments by content type, `failed` outcomes by arm, the articles still unjudged, split into those skipped again (not retried) and those not yet relabeled (retried next invocation), and the `failed` rows whose status a run kept (retried next invocation).

### Targeted relabel under v1.14.0 (#248, D046 §5)

`--mode 248-relabel` relabels the two classes v1.14.0 decides differently from v1.13.0, with its own run tag (`248-relabel`), `--max-cost` spend and `--report`. Of the rows `--mode 245-relabel` would select (D041: LLM-decided, judged under an earlier version, with its exclusions for human rulings and labels, possible hand moves and content the pipeline would not send), it takes:

| Arm | Rows |
|---|---|
| `relabel_248_false_positive` (first) | `false_positive` rows with a `retail_only` or `mention_only` judgment; a row typed only `other_entity` is not targeted |
| `relabel_248_financial_skip` | `skipped` rows with a `financial` judgment and no `business` or `product` one; other brands typed `other_entity`, `mention_only` or `retail_only` do not change that |

A row already judged under the production version (by this pass or by the daily run) is not a candidate, nor is a row outside those classes, and neither is counted as left out: the dry run's selected plus left-out rows are the targeted rows not yet judged under production, and the pass ends when it selects none. Its progress is the report's, read from the tagged runs' recorded `prior`. Each batch's run config records the content types each row had (`prior_content_types`, beside `prior`), since the relabel replaces the judgments; the report adds transitions by those prior types and lists every relabeled row whose status is now `labeled` (a pipeline `labeled` write stores brand labels the scorecard and the feed read). The rows `labeled` → `skipped` for a severance line (R6) are not in this cohort.

```bash
uv run python scripts/backfill_relabel.py --mode 248-relabel --dry-run
uv run python scripts/backfill_relabel.py --mode 248-relabel --max-cost 10
uv run python scripts/backfill_relabel.py --mode 248-relabel --report
```

Start the paid run after at least one daily run under v1.14.0, so the check of observed cost per call against the worst case has a finished run to read. A seeded spot-check of the relabeled rows follows, before #154 PR2.

### Old-era unattributed skips (#293)

`--mode 293-relabel` relabels `skipped` rows the Sonnet-era pipeline stored and that were later moved to `skipped` without a reason any pipeline writes (`unattributed` in the FP export). None has a `brand_judgments` row, so the earlier modes left them out as possible hand moves. It has its own run tag (`293-relabel`), `--max-cost` spend and `--report`.

| Arm | Rows (dry run, 2026-11-29) |
|---|---|
| `relabel_293_no_reason` (first) | skipped with no reason (209; 185 still carry the old pipeline's brand labels, which a reply that is not `labeled` deletes) |
| `relabel_293_reclassified` | skipped with the 2026-01-11 batch reclassification's reason, "Article is about the sportswear brand but contains no ESG content (all categories False). Reclassified from labeled to skipped on 2026-01-11." (187) |

Both arms take only rows skipped before 2026-02-01 (`OLD_ERA_END`; the old era's skips were written 2026-01-04 to 2026-01-11). Left out, fail-closed: human rulings (10), and as possible hand moves (113) every other unattributed reason (the free-text corrections, such as "Product article (sale/review/release) - not ESG news content", which may be human rulings), a no-reason skip written from 2026-02-01 on (`fix_label.py update --clear-reason`), and a row with a judgment. The dry run lists the possible hand moves by reason. The pass needs no bound: a reply writes a reason a pipeline writes, or another status, so the row leaves the cohort; a row whose status was kept (a transient failure) is selected again.

```bash
uv run python scripts/backfill_relabel.py --mode 293-relabel --dry-run
uv run python scripts/backfill_relabel.py --mode 293-relabel --max-cost 5
uv run python scripts/backfill_relabel.py --mode 293-relabel --report
```

The dry run's worst case is $2.62 for 396 rows (about $0.95 at the observed cost per call). A seeded spot-check of the relabeled rows follows, before they reach a retrain.

Run 2026-11-30 ($0.90; results on #293): 62 rows moved to `false_positive`, 10 to `labeled`, 324 stayed `skipped`.

### Early free-text skip corrections (#300)

`--mode 300-relabel` relabels the unattributed skips `293-relabel` leaves out: free-text corrections written during the early review sessions (112 on 2026-11-30, written 2025-12-28 to 2026-02-19, one with no `skipped_at`). They were human decisions, but against the earliest labeling prompts, so they are relabeled under the production prompt, and the owner reviews the rows whose new verdict disagrees with `skipped`, plus a seeded sample of those that agree. One arm, `relabel_300_free_text`: an unattributed skip at any reason but #293's two, written before 2026-03-01 (`FREE_TEXT_END`) or with no `skipped_at`. Left out: human rulings, and as possible hand moves a later write, a reason in a reply's `"<brand>: <reason>"` form (a negative moved to skipped by hand), and a row with a judgment. The two modes split the unattributed skips: no row is in both.

```bash
uv run python scripts/backfill_relabel.py --mode 300-relabel --dry-run
uv run python scripts/backfill_relabel.py --mode 300-relabel --max-cost 2
uv run python scripts/backfill_relabel.py --mode 300-relabel --report
```

The dry run's worst case is $0.75 for 112 rows. Back up the database before the paid run.

**Why it writes in place (architect review on #301).** The owner ruled these decisions were made against a superseded policy (#300), and they are not in `HUMAN_RULINGS`, so rewriting them follows the owner's ruling rather than overriding a human. A read-only second opinion would leave every unreviewed row at its free-text reason, still `unattributed` and still held to the old policy. Each row's prior status and free-text reason stay in its run's recorded `prior` (`first_prior`), and `--report` lists every row whose status changed. A reply that is not `labeled` deletes the old pipeline's brand labels on a row. Those are Sonnet-era LLM output the human had already overruled.

**Gate:** record #300's review (every row whose status changed, plus the seeded sample of agreements) in `HUMAN_RULINGS` before any relabel under a later production prompt (#290). Until then, no mode selects these rows again: each now has a judgment under the production version. Unsampled agreements stay `llm`-sourced. They are decided under the current policy, and they are not attested as human. If the agreement sample's error rate reaches #289's exclude band, add a `300-relabel` stratum to `EXCLUDED_STRATA`. Rows that come back `labeled` reach the feed on its next export, so review those first.

## Exporting Training Data

Export labeled data for ML classifier training:

```bash
# Export false positive classifier data (sportswear vs non-sportswear brands)
uv run python scripts/export_training_data.py --dataset fp

# Export ESG pre-filter data (has ESG content vs no ESG)
uv run python scripts/export_training_data.py --dataset esg-prefilter

# Export full ESG multi-label classifier data
uv run python scripts/export_training_data.py --dataset esg-labels

# Export only new data since a date (for incremental updates)
uv run python scripts/export_training_data.py --dataset fp --since 2025-01-01

# Export to specific file
uv run python scripts/export_training_data.py --dataset fp -o data/fp_data.jsonl

# FP only: put back a cohort the export excludes by default (see below)
uv run python scripts/export_training_data.py --dataset fp --include-classifier-labels
uv run python scripts/export_training_data.py --dataset fp --include-unjudged-skips
uv run python scripts/export_training_data.py --dataset fp --include-rule-labels
uv run python scripts/export_training_data.py --dataset fp --include-spot-check-strata

# FP only: owner-attested tier (see below)
uv run python scripts/export_training_data.py --dataset fp --attested-before YYYY-MM-DD
```

**Export Formats (JSONL):**

| Dataset | Fields | Use Case |
|---------|--------|----------|
| `fp` | article_id, title, content, brands, source_name, category, is_sportswear, source, label_source (+ fp_reason on negatives, attested_cutoff on attested rows, spot_check_stratum on rows kept with `--include-spot-check-strata`) | False positive brand classifier |
| `esg-prefilter` | article_id, title, content, brands, has_esg | ESG content pre-filter |
| `esg-labels` | article_id, title, content, brand, E/S/G/D flags + sentiment | Multi-label ESG classifier |

### FP label provenance

Each `fp` record carries `label_source`: who decided its label. It is derived at export time
from the article's status, its stored reason, its latest FP prediction and the human rulings
(`src/data_collection/provenance.py`, #154, D030); nothing is stored. Where the writer stores
evidence (a `skipped` row's reason, an FP skip's reason) the source rests on it; where it does not
(`false_positive` and `labeled` rows), the source is inferred from the FP prediction, so a status
moved by hand reads as `llm` until #143's audit log records such moves.

| `label_source` | Meaning | Default |
|---|---|---|
| `llm` | The labeling LLM decided it, with an FP prediction recorded (pre-filter running, failed, or disabled with a novelty score). Inferred for `false_positive`/`labeled` rows (see above) | kept |
| `pre_classifier` | As `llm`, but no FP prediction is recorded: labeled before the FP classifier existed, or with the pre-filter off and no novelty score | kept |
| `human` | A human ruled on it (today: the `HUMAN_RULINGS` list from #182, until #143's audit log; `cleanup_false_positives.py`'s manual marks) | kept |
| `unattributed` | A `skipped` row whose reason no pipeline path writes (no reason, or one left by a status move) | kept, counted |
| `fp_classifier` | A `false_positive` whose latest FP prediction is a skip and whose stored reason is that skip's own reason, so nothing has relabeled it since | excluded (`--include-classifier-labels`) |
| `unjudged` | A `skipped` row whose reply, or lack of one, does not establish whether the article has a sportswear brand ("No ESG content found", "Insufficient content", "No brands mentioned", "No sportswear brand ESG content", "Some brands not judged; the rest not sportswear") | excluded (`--include-unjudged-skips`) |
| `rule` | A `false_positive` from `cleanup_false_positives.py`'s keyword sweep (`Auto-detected:`) | excluded (`--include-rule-labels`) |

The fp notebooks and `scripts/ablation_study.py` read `data/fp_training_data.jsonl`,
`scripts/train.py` reads it unless `--data-path` names another file, and `scripts/retrain.py` reads
whatever `--data` names. The exclusions reach training and evaluation only when those read this
export's output: `-o data/fp_training_data.jsonl` (and `--data` set to it for `retrain.py`), or the
`model_training` workflow, which copies its export to that path. A file exported before #154 has no
`label_source` and still holds the excluded rows. The export's rows are ordered by article id, so
the same data gives the same splits. The export prints what it
excluded (classifier-only negatives by the month of the FP skip, unjudged skips by reason) and
both classes broken down by `label_source`. Unjudged skips are "no ESG" rows, so excluding them
shrinks the "sportswear, no ESG" part of the positive class: read the composition, not only the
class ratio, before retraining (#192 re-judges those rows).

**Spot-checked relabel strata (#289).** The export also leaves out the unreviewed rows of a relabel
stratum whose seeded spot-check measured an error rate in the exclude band (`EXCLUDED_STRATA` in
`src/data_collection/provenance.py`). Today that is one stratum: the rows #248's targeted relabel
moved from `false_positive` to `skipped` (4 of 25 sampled rows wrong; 152 unreviewed rows on
2026-11-25). The stratum is the pass #289 measured, the `248-relabel` runs that started before
2026-11-23, so a later invocation of the mode adds no row to it. A row is in it while it holds that
pass's verdict: the pass recorded `false_positive` as its prior status, it is `skipped` now at the
reason a judged reply writes, and all its `brand_judgments` rows come from the pass's runs. A status
move, a hand move or a later relabel takes it out. Human rulings are kept. This is an exclusion beside
`label_source`, not a source: the rows stay `llm`. The export prints the count per stratum;
`--include-spot-check-strata` keeps the rows, each with `spot_check_stratum`.

**Promotion-gate holdouts (#154 PR2).** Articles a promotion gate scores (`FP_EVAL_HOLDOUTS` in
`src/data_collection/provenance.py`) are never exported, whatever their source or include flags, so
a candidate cannot pass a gate by having trained on it. Today that is #154's Puma gate: three
wildlife-puma articles held out by #182's AC3 decision. The export prints the count per gate.

**Owner-attested tier.** `--attested-before YYYY-MM-DD` also keeps classifier-only negatives whose
FP skip (UTC) predates the date, on the owner's attestation that articles before it were reviewed.
It is weaker than a per-article human ruling: those rows keep `label_source: fp_classifier` and gain
an `attested_cutoff` field. The export has no default date. #155 records the owner's initial
cutoff, 2026-02-19 (the FP census's `--cutoff` default, below); the census reports disagreement
either side of it and queues pre-cutoff rows, and #155 PR2's review tests the attestation. It cannot be combined with `--include-classifier-labels`.

### Second opinion on the classifier-only negatives (#155)

`scripts/fp_census.py` sends every `fp_classifier` row with sufficient content
(`has_sufficient_content`, the pipeline's rule; a run prints how many it leaves out) to the labeler,
under the production prompt, on `claude-sonnet-5-5` at effort `medium` by default (`--model`;
`--effort`, sent only to a model that takes it), and appends what each reply decides to
`data/fp_census_<model>.jsonl`. It reads the database and writes nothing to it. No LLM had judged
these articles: the FP pre-filter skipped them before the labeler.

```bash
uv run python scripts/fp_census.py --dry-run                   # cohort by band and month, worst-case cost
uv run python scripts/fp_census.py --limit 3 --max-cost 1      # a first slice
uv run python scripts/fp_census.py --max-cost 60               # the rest; the cap counts every record in the file
uv run python scripts/fp_census.py --queue                     # summary + review queue + design; no API call
```

A parsed reply's verdict comes from `dispose_reply`: `positive` (labeled, or a judged skip),
`negative` (`false_positive`, which includes `mention_only` and `retail_only` replies) or `unjudged`
(the reply did not establish sportswear status). A call with no usable reply is `failed` (an API
error, a refusal, or a reply that did not parse). A positive disagrees with the classifier and a
negative agrees; unjudged and failed rows are counted, not compared, and are queued for review.

**Spend.** A run needs `--max-cost` (a positive number), counted over every record in the file, and
stops before a call whose worst case would pass it, after a call that cost more than its worst
case, and after 3 failed calls in a row. A re-run calls an article again only when its latest record
is a failed call that got no reply; a failure the model was billed for (a reply that did not parse,
or one cut at `max_tokens`) and a refusal are final. No other model answers in place of a refused
call. Articles are tried least recently tried first (never called, then retries by their last
attempt). Run one invocation at a time: each counts only the records written before it
started. The cap cannot see a call interrupted after the API billed it and before its record was
written (at most one call's cost per interruption; the unterminated last line such an interruption leaves
is ignored, removed before the next record is written, and that article called again; any other
malformed line is refused), nor a call that timed out (recorded at $0; #264).

**Queue.** `--queue` re-reads the cohort (read only), drops records of articles no longer in it,
and refuses when a cohort article with sufficient content has no usable record yet, unless
`--partial`, which queues an article whose latest call got no reply as a row with no verdict and
leaves out articles never called. It prints disagreement rates overall, per probability band (`[0, 0.2)`, `[0.2, 0.4)`,
`[0.4, threshold)`), per month of the FP skip (UTC), and either side of `--cutoff` (default
2026-02-19), and writes `data/fp_census_<model>_queue.jsonl` in review order: every disagreement;
every row with no verdict; `--agreements-per-band` agreements (default 20) drawn uniformly within
each band; then the pre-cutoff rows, all of them when there are at most 100, else a uniform sample
of 60. Within each section rows run nearest their own recorded threshold first; the order never
changes which rows are drawn. Each row lists why it is queued, and the draws are seeded (`--seed`).
`data/fp_census_<model>_queue_design.json` records the records file's sha256, the parameters, and
each draw's pool and size, which a weighted estimate needs. An existing queue is replaced only with
`--force`. The review, its weighted estimate and the corrections it makes are #155 PR2.

## ML Classifier Opportunities

The project is designed to train three progressively complex classifiers that can reduce Claude API costs while maintaining accuracy:

**1. False Positive Brand Classifier** ✅ (Complete)
- **Purpose**: Filter out articles where brand names match non-sportswear entities (e.g., "Puma" the animal, "Patagonia" the region, "Black Diamond" the power company)
- **Input**: Article title + content + detected brand name
- **Output**: Binary classification (is_sportswear: 0 or 1)
- **Training Data**: 993 records from `--dataset fp` export (856 sportswear, 137 false positives)
- **Impact**: Prevents ~15% of articles from requiring expensive LLM labeling
- **Best Model**: Random Forest with sentence-transformer + NER features (Test F2: 0.974, Recall: 0.988)

**2. ESG Pre-filter Classifier** ✅ (Complete)
- **Purpose**: Quickly identify whether an article contains any ESG-relevant content before detailed classification
- **Input**: Article title + content + metadata
- **Output**: Binary classification (has_esg: 0 or 1)
- **Training Data**: 870 records from `--dataset esg-prefilter` export (635 has ESG, 235 no ESG)
- **Impact**: Skip detailed ESG labeling for articles with no ESG content
- **Best Model**: Logistic Regression with TF-IDF + LSA features (Test F2: 0.931, Recall: 100%)

**3. ESG Multi-label Classifier** (Planned)
- **Purpose**: Classify articles into specific ESG categories with sentiment, replacing Claude for routine classification
- **Input**: Article title + content + brand name
- **Output**: Multi-label (Environmental, Social, Governance, Digital Transformation) with ternary sentiment (-1, 0, +1)
- **Training Data**: 554 records from `--dataset esg-labels` export
- **Impact**: Replace Claude API calls entirely for high-confidence predictions

## Stock Article Classification

Guidelines for distinguishing between `false_positive` (pure metrics) and `skipped` (substantive content) for stock/finance articles. This matters because the FP classifier bypasses LLM - articles incorrectly marked `false_positive` are permanently excluded from future labeling.

### Substantive Content (→ `skipped`, send to LLM)

Articles with human-written analysis or commentary about the brand's business:

- Analyst reports **with reasoning** (e.g., "Needham downgrades Nike citing brand weakness in North America")
- Earnings coverage **with context** (e.g., "Deckers reports record revenue as global demand for Hoka continues")
- CEO/CFO quotes or business strategy discussion
- Investment thesis articles with company-specific analysis
- Competitive analysis or market position commentary

### Template / Raw Metrics (→ `false_positive`, skip LLM)

Auto-generated or template content with no human analysis:

- **Institutional holdings** (13F filings): "Midwest Trust Co Invests $1.64M in NIKE" — just SEC filing data
- **Stock price/volume**: "Adidas Sees Strong Trading Volume" — just price and volume numbers
- **Short interest**: "Short Interest in Adidas AG Rises By 88.3%" — just share counts
- **Boilerplate analyst roundups**: "Columbia Sportswear Receives Consensus Rating of Hold" — rating lists without reasoning
- **Stock comparisons**: "Oxford Industries vs. Under Armour Head to Head" — side-by-side financial metrics
- **Return calculators**: "$100 Invested In Deckers 20 Years Ago" — just math
- **Template pages with an appended news summary** (#230, D040): the MarketBeat family's templates (13F holdings, options volume, earnings guidance, price moves) that end with a section of recent stories about the company (key stories, recent or trending headlines). The summary repeats other outlets' reporting, so the page is `false_positive` even when the summary reports ESG news; the real news is better taken from the outlets it links to
- **Sale listings**: "Under Armour Tech 2.0 tee now $15" — `false_positive` only when the article gives every brand nothing but retail details; a product article is decided per brand by the Product-article rule below, not by its genre

**Telltale signs of template articles:** "Get Free Report", "according to its most recent 13F filing", "200-day moving average of $X", "Several other research analysts also recently issued reports", "shares of the footwear maker". Sources like MarketBeat, MarketScreener, HoldingsChannel, tickerreport.com, themarketsdaily.com.

### Classification Examples

| Article Type | Example | Has Substantive Content? | Label |
|-------------|---------|-------------------------|-------|
| Raw metrics | "NKE stock up 4% today, 50-day MA $94.67" | No | `false_positive` |
| Short interest | "ANTA short interest up 535%, ratio 0.8 days" | No | `false_positive` |
| Institutional 13F | "Vontobel Holding Boosts Position in Under Armour" | No | `false_positive` |
| Boilerplate ratings | "Columbia Sportswear Receives Consensus PT of $60.50" | No | `false_positive` |
| Stock comparison | "Reviewing Victoria's Secret & Allbirds" (just metrics) | No | `false_positive` |
| Sale listing | "Under Armour Tech 2.0 tee now $15" (name, price and a one-line blurb or a line of specs only) | No | `false_positive` |
| Sale listing with a description | "Brooks Adrenaline GTS 24 now $20 off" (describes cushioning, support, upper) | Yes | `skipped` |
| Release announcement | "Reebok Angel Reese 1 releases November 14" | Yes | `skipped` |
| Analyst with reasoning | "Needham downgrades Nike citing brand weakness" | Yes | `skipped` |
| Earnings + context | "EPS $1.50 missed estimates, CEO outlines a new strategy" | Yes | `skipped` |
| Earnings with job cuts | "Puma Q2 earnings call: workforce reduction of 500 + 900 positions" | Yes | `labeled` (Social −1, #234) |
| Investment thesis | "Sinking 48%, Is Lululemon a Buying Opportunity?" | Yes | `skipped` |
| Business analysis | "Deckers record revenue driven by Hoka global demand" | Yes | `skipped` |

### is_sportswear_brand Policy

`is_sportswear_brand` is about **substantive content**, not just identity:
- `true` → Article has substantive content (product descriptions, reviews or releases per the Product-article rule below, business news, strategy, analyst commentary **with reasoning**)
- `false` → Brand refers to something else OR pure stock metrics/template content only

**The critical distinction:** Does the article contain **human-written analysis or commentary** about the brand's business? Or is it **auto-generated/template content** that just plugs financial data into a standard format? Template content = false positive.

**Finance Category Test:** Would this be useful with a "Finance" category? YES → `is_sportswear_brand: true`. Just raw Yahoo Finance metrics or template 13F data → `false`.

**Product-article rule** (prompt v1.11.0, #192): one rule for every product article, built like the Finance Category Test above. Judge each brand by what the article gives that brand, not by the article's genre: would it be useful under a future "Product" category? Product articles never receive ESG categories either way.
- `is_sportswear_brand: true` → for this brand, the article describes or evaluates a specific product, or reports its release (what it is made of or does, what is new, how it performs, or that it is releasing or launching and when). A release date counts on its own, however it is phrased: "releases November 14", "available from November 14" or "goes on sale November 14" for a product not sold before
- `is_sportswear_brand: false` → for this brand, the article gives only retail details: product names, prices, discounts, links, stock or where to buy, or promo codes. A restock, the dates a discount or sale event runs ("20% off until Sunday"), or a one-line sales blurb ("perfect for cold months") is a retail detail, not a release or a description

The genre is a hint, not the test: reviews, release announcements and collaboration launches are usually `true`, and sale listings, price-drop alerts, deals roundups and gift guides usually `false`. A release roundup is `true` for each brand whose release it describes and `false` for a brand it only names with a price or a link; a buying guide that tested the products is `true` for each brand whose product it assesses; a review that also mentions a discount is `true`; a sale listing that also describes the product (what it is made of, how it is built, how it performs, or how buyers say it holds up) is `true`, whatever the sale framing, while a line of specs (capacity, sizes, a feature list) is a retail detail; a release announcement is `true` even when it gives only the product, the date and a price.

v1.7.0 through v1.10.0 state both "shopping/deals → `false`" and "product announcements, reviews, sales → `true`" (v1.0.0 to v1.6.0 state only the second); v1.11.0 replaces both with this rule. v1.11.0 also rewords the brand-specific notes for Mizuno, ANTA, Vans and Decathlon, which listed the article topics that count ("Only ANTA Sports articles about shoes, apparel, athletes, or sports sponsorships are valid"), so that they say only which company is the brand and leave substantive content to the rules above.

v1.11.0's text was revised in place on 2026-10-22, after the first contrastive eval (#215) and before any database row recorded it. The articles behind its two sale-listing `false` examples (Skechers slippers reduced to £19, Brooks Adrenaline GTS 24 $20 off) both describe the product, so under the rule they are `true`: the Brooks example moved to the `true` side, the Skechers one was dropped, and an invented name-price-blurb listing took the `false` side. The revision also states that judging every brand is not a reason to find a category for it (no Digital Transformation for marketing, app features or facilities, no Environmental for a product's materials), after the eval found replies whose reasoning said a category did not apply while assigning it.

### Every brand judged (reply disposition)

Prompt v1.11.0 asks for every brand in the prompt's brand list in `brand_analyses` exactly once, with `is_sportswear_brand` set, and for empty `categories` when no ESG category applies. Earlier versions (v1.10.0 was production until v1.12.0 replaced it on 2026-10-23, #219) tell the model to leave out a sportswear brand with no ESG content, and v1.8.0 to v1.10.0 also a brand mentioned only as a competitor, reference point or context, which is not sportswear by the brand-verification rules. So a reply that leaves a brand out does not say what the brand was.

The article's status is decided by `dispose_reply` (`src/labeling/disposition.py`, D032) under every prompt version. Brand names are matched ignoring case and surrounding space; a name the reply spells differently counts as left out, and so does an analysis that sets no `is_sportswear_brand` and no applicable category (the reply model defaults the field to true, which is not a verdict).

| Reply | Status / reason | Judged? |
|---|---|---|
| No analyses, or none that states a verdict | `skipped` / "No ESG content found" | no |
| A sportswear brand with an applicable category | `labeled` | yes |
| Sportswear brands, none with an applicable category | `skipped` / "No ESG categories apply to sportswear brands" | yes |
| Only non-sportswear brands, a sent brand left out | `skipped` / "Some brands not judged; the rest not sportswear" | no |
| Only non-sportswear brands, covering every sent brand | `false_positive` | yes |

The fourth row is a change for every prompt version: until #192 such a reply was stored as `false_positive`, although under v1.10.0 the brand left out may be a sportswear brand with no ESG content, which that version tells the model to omit. Rows already stored that way keep their status until they are relabeled. The rows the fourth row writes are `unjudged` in the FP export, so they are left out by default, and `--include-unjudged-skips` would put them back as positives. The `esg-prefilter` export reads every `skipped` row as `has_esg=0`, these included (EP is on hold). The run summary's `Incomplete replies` line counts replies that left out at least one brand sent, an empty reply included. Under v1.10.0 that includes every "No ESG content found" reply, so the count measures compliance only under v1.11.0. It is stored per run in `labeling_runs.incomplete_replies` (from #192 PR2; NULL on earlier runs), so read it with `labeling_runs.prompt_version`.

### Content type (prompt v1.12.0, D037)

From v1.12.0 a reply does not state `is_sportswear_brand`. Each brand analysis writes `reasoning` first and then a `content_type`, under structured outputs: the version's `config.json` names `reply_schema.json`, and the labeler sends it as `output_config.format` (beside `effort` on Haiku 5.5). A version without a schema is called exactly as before. `BrandAnalysis` derives the verdict at parse time from one mapping, `CONTENT_TYPE_RULES` in `src/labeling/models.py`:

| `content_type` | What the article gives the brand | `is_sportswear_brand` | Categories |
|---|---|---|---|
| `other_entity` | The name means something else (the animal, the region, vehicles) | false | dropped |
| `mention_only` | A reference point, a tangential mention, or template financial data | false | dropped |
| `retail_only` | Only retail details, per the Product-article rule | false | dropped |
| `product` | A description, evaluation or release of its product, per the Product-article rule | true | dropped |
| `financial` | Stock, earnings or analyst coverage with human-written analysis | true | dropped |
| `business` | Substantive news about the company: strategy, operations, ESG | true | kept |

`not_sportswear_reason` is `"<content_type>: <reasoning>"`, so `false_positive` reasons stored under v1.12.0 start with the type (the retail-only group is separable in the FP export, #154 PR2). The categories a type drops are recorded on the analysis (`gated_categories`) and listed in the eval report; they are not stored. `dispose_reply` is unchanged and counts a content type as a verdict. Replies under v1.0–v1.11 carry no content type and parse as they always have.

Three rules decide between types (revised in place after #219's P1 runs, before any row recorded v1.12.0). ESG content decides first: an article that reports the brand's ESG initiative, partnership, donation, policy, commitment or controversy is `business`, however much of it is product, campaign or financial content, unless the article only recounts the event as history or background. An owned brand that is not itself tracked (UGG or Teva for Deckers, Jordan Brand for Nike) is judged as its owner; a tracked one (Converse, Hoka) is judged on its own. A brand the article is not about is `mention_only` even when the line about it is financial: one or two lines in a market wrap, a place in a list of companies an event affects, the goods or store in an incident it is not a party to, or an automated valuation template (DCF, fair value).

### The owner's rulings from #192's review (prompt v1.13.0, D040)

The owner's review of #192's backfill (2026-10-27 to 28) ruled on cases the prompt did not decide, or decided otherwise. Prompt v1.13.0 states them (#230); D040 records them as policy and fixes the bar its eval was judged against. v1.13.0 was production from 2026-11-02 (#230 PR2, eval run 2) until v1.14.0 replaced it on 2026-11-21 (#248 PR2, D046); rows labeled before 2026-11-02 were labeled under v1.12.0 or earlier until #245 relabeled them.

1. Job cuts the brand announces or carries out are Social, usually -1, wherever the article reports them (an earnings summary included), including cuts made to automate or adopt AI, which are not Digital Transformation. Cost-cutting language with no cuts reported is not job cuts.
2. A data breach or cybersecurity incident is Digital Transformation -1, and Governance as well when the subject is the board's oversight of it.
3. An activist shareholder, a stake that concentrates ownership, or a board fight is Governance; a CEO pick made during a board fight is Governance. Sentiment follows the Sentiment Guidelines, as everywhere.
4. A sponsorship, an event the brand hosts (for young athletes, and every year, too), or a celebrity piece that only mentions a program is not Social; a quantified donation to a third-party charity is, even at a brand event.
5. A single passing sentence does not carry a category, except a reported workforce reduction.
6. A template stock page is `mention_only` (`false_positive`) even with an appended news summary (see Stock Article Classification).
7. A company that left the sportswear category is another entity in stories about its new business (Allbirds' AI pivot). An article whose subject includes the sale of its shoe brand, or the brand under its new owner, is sportswear news even when it also reports the pivot, and the AI business gives it no category; a passing mention of the sale does not count (#234).
8. A name that is another company's product line is `other_entity`, even in a review (the Can-Am Spyder).

The cases are in `prompts/labeling/eval_cases/owner_rulings_192.json`, one per source row, with the owner's ruling as the expected outcome. A ninth ruling (an evergreen marketing explainer is not news) is borderline and is a gray-zone case only.

### The owner's rulings from #232's spot-check (prompt v1.14.0, D046)

The owner's spot-check of the #245 relabel (#232, 2026-11-18) found `false_positive` rows wrong in two classes, and #248 found template stock and filing pages typed `financial`. v1.14.0 states the rulings (#248); D046 records them and the bar its eval was judged against. It is production since #248 PR2 (2026-11-21), on an eval the owner accepted with the reads in D046 §6.

1. A sale or deal piece that describes the product is `product`, even when its genre is a deal listing. What counts as describing it is v1.13.0's Product-article wording: the owner's ruling names build, materials, fit or comfort, but code review found no sentence-level wording that separates a fit or comfort line from a listing's attributes on the ruled cases, a boundary D040 §6 measured as noisy (D046). A line of specs or a one-line blurb that only praises it stays `retail_only`; the boundary rows `aa37cad0` and `94a563b7` are read, not barred, in v1.14.0's eval (neither counts as a new miss).
2. The brand's own marketing campaign, a story about its own sponsorship or an athlete's deal with it (a story whose subject is the deal, by either party; one sentence on the deal in a story about something else, such as a match report, does not count), or sourced consumer-demand data about it is `business` with no category, not `mention_only`.
3. `financial` needs a judgment or analysis about the brand, however brief and even in a list of companies or a market wrap. A price move, or results against consensus, is `mention_only` on its own. A rating or price-target change with no reason given is `mention_only` too. A teaser of human-written analysis counts. A filing notice, a short summary restating reported figures, and an earnings preview or options page that only fills in data are `mention_only`.
4. A partner's story (a franchise retailer opening a store, a club's merchandise revenue) is `mention_only` for the brands it carries.
5. A template insider-trading page reporting a large holder's purchases stays `mention_only`.
6. Brand-hosted events stay `business` with no Social category; a line of employee severance costs in reported results is not job cuts.

Rulings 4 and 5 are guarded by cases rather than restated, since v1.13.0 already decides them; ruling 6's events are guarded by D040's `ruling_4` cases in `owner_rulings_192.json`. The cases are in `prompts/labeling/eval_cases/owner_rulings_232.json`: corrections (rows v1.13.0 got wrong) and guards (rows it got right), every one an owner ruling; `aa37cad0`, the R1 boundary row, is in neither group. `57acb8be` (#249's Digital +1 row) is a case outside the roll-up: no v1.14.0 text addresses it, so it is read rather than barred, and the Digital question is #280.

### The owner's rulings from #289, #282 and #300 (candidate prompt v1.15.0, D049)

#289's spot-check of #248's relabel (with its short-skip review), the owner's ruling on #282 and #300's review found classes v1.14.0 decides against the owner. Candidate v1.15.0 states the rulings (#290); D049 records them and the bar its eval was judged against. v1.15.0 failed that eval (D049 §6) and is not promoted: production stays v1.14.0, which does not state these rulings.

1. Sale, deal and shopping pieces are judged on the whole article, not one sentence (#282). `product` when describing or evaluating the brand's products (build, materials, fit, feel, performance, tests, reviews; named items or a category of them) is a substantial part of the piece, however it is framed; `retail_only` when it mainly gives where to buy, prices, sizes and shipping, and its description is stock features any similar item has or praise of the brand in general (durable, repairable, quality, sustainable). Licensed team or fan merchandise is `retail_only`. v1.14.0's one-sentence threshold and its genre prior (sale listings and gift guides "usually `retail_only`") are withdrawn.
2. A distinct product the brand released (a special, limited, commemorative or seasonal edition, or a collaboration) is `product` in a roundup even with a line each.
3. A reported results story that breaks the brand's results down and gives the company's reasons is `financial`; results or guidance reported on their own (against consensus or not), a one-line teaser, a short preview that asks a question about the stock without judging the brand, a price move with only the event that triggered it (results, guidance), or a template page stays `mention_only`, while a stock drop the article explains by tariffs or demand is `financial`; an executive's quote that only restates the figures is not analysis.
4. A product named in passing in a story about something else (worn by a celebrity's child, recreated as an installation) is `mention_only`.
5. An event named after its title sponsor is `mention_only` unless the story is about the brand's role in the event.

The cases are in `prompts/labeling/eval_cases/owner_rulings_289.json`, each repeated five times: D049's corrections (rows v1.14.0 got wrong, plus #282's boundary cases) and guards (rows it got right); #289's short-skip review rows join ruling 1's. `aa37cad0`, `0956d655` (the criterion's two edges), `05b0ed9e`, `8b0719e4` (#290's guard comment; no v1.15.0 text addresses them), and the short-skip rows `afe77d4c`, `14ff9195`, `817009ec` (their shape matches a `financial` example or D046's teaser guards) are read, not barred. Both families carry a per-case bar (`min_passed_replies`, 4): the roll-up lists every case with its `answered` and `passed_replies` and whether it met the bar, missed it, or is read, not counted (fewer than four answered replies). A correction must meet the bar, and D049's falsifier is given from the bar's rate, not the every-reply rate.

### FP Classifier Limitation

The FP classifier may underweight less common brands (Anta, Puma, Xtep) compared to Nike/Adidas/Lululemon. Review FP classifier predictions for these brands during labeling audits.
