# ESG Digest Blog Series: Research and Plan

Status: **in progress** as epic #309, milestone `sportswear-sustainability-review` (planned
2026-10-29; owner decisions recorded 2026-10-30 and 2026-12-01). The publishing machinery is #310.
This records what was found when surveying the three sibling repos that publish to the Pages site,
what the database can support, and the recommended shape of the series. Decisions and the questions
still open are at the end.

## The idea

A biweekly post summarizing the sportswear ESG news the pipeline labeled in the past two weeks,
with a longer-window trends section (2 to 3 months). Posts are published to the Jekyll Pages site
(`frederick-douglas-pearce.github.io`, blog name "Ground Truth") with the same folder structure,
CI gates and publish-on-merge workflow the sibling repos use. The summarization prompt is versioned
because it will need iteration, and again as the data changes.

## What the data can support (measured 2026-10-29)

Counts are by `published_at`, `labeling_status = 'labeled'`, before deduplication.

| Window                     | Labeled articles | Notes                                                                      |
| -------------------------- | ---------------- | -------------------------------------------------------------------------- |
| Last 14 days               | 10               | 6 brands; Nike 4, Puma 2; 0 Environmental, 7 Social, 5 Governance labels   |
| Last 90 days               | 128              | Weekly counts range 1 to 20; median two-week window is about 15            |
| Same 90 days, all statuses | 1,150            | 463 skipped, 316 false positive, 229 unlabelable, 10 deduplicated, 4 pending |

Daily `scorecard_snapshots` exist from 2026-02-10 to today (253 rows), with per-brand ranks in
`scorecard_brand_scores`.

What this means for the series:

- **The two-week section is a short digest, not a survey.** Expect 5 to 20 distinct stories after
  deduplication, often concentrated on two or three brands. Some windows will have no Environmental
  story at all. The format has to work when the window is thin, and say so when it is, rather than
  pad.
- **The trends section is where the volume is,** but 128 articles over 50 brands means most brands
  have n of 3 or fewer. Trend claims need per-brand counts printed next to them, and brand-level
  "trends" below a stated minimum n should be left out. That fits the voice already ("n=2 is below
  threshold"), and the scorecard history gives a deterministic rank series to anchor it.
- **The corpus is "what this pipeline saw," not "the industry's ESG news."** Collection is GDELT plus
  NewsData.io with a domain blocklist, so coverage is a sample with its own biases. Every post should
  say so once, plainly.
- **Labels are still being corrected.** #192's backfill moved rows between `skipped`,
  `false_positive` and `labeled`, and #230 (policy rulings from the review) is next. A digest written
  now summarizes a labeled set that is still changing, and the 463 skipped rows in the 90-day window
  are exactly the cohort the cleanup is re-deciding. See open question 1.
- **Frozen snapshots vs relabeled data.** A scorecard snapshot records ranks as they were computed
  that day. After a relabel, a trend read from snapshots and a trend recomputed from today's labels
  can disagree. The data pack (below) should pick one source per number and name it.
- **A prompt change is a step in the series.** v1.12.0 (promoted 2026-10-23) and every version
  since give product and financial articles no ESG categories, so they label fewer articles than
  v1.10.0 did. A 90-day window may span that change or a later promotion; the production version is
  the `production` pointer in `prompts/labeling/registry.json`. The pack records the prompt versions behind each window's
  labels, and the trends section says when it compares across one.

### Data density is part of the story, stated as a funnel

The 14-day window that produced 10 labeled articles started from 150 collected: 66 skipped,
36 unlabelable, 34 false positive, 10 labeled, 4 pending. "Not much happened" is a real statement,
but only about the stage that measured it:

| Stage                                 | What a low count means                                       |
| ------------------------------------- | ------------------------------------------------------------ |
| Collected                             | Little coverage of these brands (or a collection problem)    |
| Unlabelable / false positive          | Pipeline loss or brand-name noise, says nothing about ESG    |
| Judged sportswear, no ESG content     | **The real "quiet" signal:** the brands were in the news, not for ESG |
| Labeled                               | ESG news, with categories and sentiment                      |

So each issue opens with the funnel ("150 articles mentioned these brands; N were about the
brands' own business; K had ESG content"), and compares K with the 90-day median. A quiet fortnight
then reads as a finding with a baseline, not as an excuse. The pack has to split `skipped` by
reason to get the third row, which the provenance code (`src/data_collection/provenance.py`)
already distinguishes.

### ESG share of coverage (owner interest, 2026-10-30)

The funnel's ratio, ESG-labeled over judged-relevant, is worth reporting in its own right: what
fraction of the news about these brands concerns ESG. Readers who care about sustainability, and the
brands, would want it. It measures **coverage, not effort**, and the post must say so:

- **Negative coverage counts.** A labor scandal raises a brand's ESG share. Report the share split
  by sentiment, never as one number that reads as a score.
- **The denominator is the brand's whole news footprint.** Nike's product and financial coverage
  dwarfs any ESG story, so its share stays low whatever it does; a small brand with one press
  release can show a high one. Per-brand shares appear only in the trend window and above the
  minimum n; each issue reports the industry-wide share.
- **The denominator must be judged articles only.** Unlabelable, false positive and unjudged skips
  say nothing about the brand. Since v1.12.0, `brand_judgments` holds a content type per brand
  (`business`, `product`, `financial`, `retail_only`, ...), which is the right denominator and
  breaks down cleanly. It exists only for articles labeled under v1.12.0, so the share's history
  starts there, or wherever #192's backfill reaches.
- **Collection is unbiased toward ESG here.** The cron collects with brand-only queries
  (`scripts/cron_collect.sh`; `--with-keywords` is off), so the denominator is general brand
  coverage, not coverage pre-selected for ESG terms. If that ever changes, the share changes
  meaning.
- **Coverage is decided by journalists and PR teams.** Quiet supply-chain work gets no articles.
  The methods footer says this once.

**Future idea (owner, 2026-10-30): scrape the brands' own newsrooms.** Collecting each brand's
press releases and sustainability pages alongside the news would separate what PR teams put out
from what journalists pick up: which announcements got covered, which coverage had no
announcement behind it (often the negative stories), and how the two shares differ by brand. Out of
scope for the first build; it is a collection change, not a digest change.

Wording example: "Of the 40 articles about Nike's business this fortnight, 3 were about ESG
(2 positive, 1 negative)."

## How the sibling repos publish

Three repos publish into the same Pages `_posts/` namespace, each with its own series category:
`claude-code-sessions`, `us_presidential_vote_analysis` and `claude-code-loop`
(`display_categories` in the site's `_config.yml`). The pattern is the same in all three, ported
sessions → vote (#132) → loop. Each repo's `posts/README.md` is the authoritative spec.

### The pieces

| Piece                                    | What it does                                                                                                                                                                       | When it runs                                                       |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `tooling/publish-to-pages.py`            | Transforms frontmatter (strips upstream-only fields), resolves and copies each post's OG card, writes only changed bytes, refuses to overwrite a card another repo published (#157) | Called by `pages-sync.yml`; runnable locally with `--dry-run`      |
| `.github/workflows/pages-sync.yml`       | Cross-repo checkout with a fine-grained PAT, then commit and a bounded reconcile-retry push to Pages `main`                                                                        | Push to `main` touching `posts/**`; `workflow_dispatch` dry run    |
| `tooling/check-og-cards.py`              | PR guard: runs the publisher's own `build_plan`, so a post without a resolvable card fails on the PR                                                                               | `og-card-guard.yml`, PRs and `main` pushes                         |
| `.github/workflows/prettier.yml`         | PR guard: `posts/` must be Prettier-clean under the site's exact pinned versions                                                                                                  | Every PR and `main` push                                           |
| `tooling/check-humanizer-pass.py`        | PR guard: every post records `humanizer_pass: vX.Y.Z` or `none`                                                                                                                    | `humanizer-guard.yml`                                              |
| `tooling/render-og-card.py`              | Renders a 1200×630 card from a committed TOML brief (PEP 723 header, Inkscape on PATH)                                                                                             | By hand, before the PR                                             |
| `tooling/attestation.py` (loop only)     | One definition of the `vX.Y.Z`-or-`none` grammar shared by the frontmatter test and the humanizer guard                                                                            | Imported                                                           |
| `tests/test_posts_frontmatter.py` (loop) | Every field required and non-empty, date matches filename                                                                                                                          | The repo's required test job                                       |

This repo extends the loop's frontmatter test: digest posts also chain by date through the packs
committed under `data/digest_packs/` (#329, D055).

Supporting files: `package.json` + `package-lock.json` (Prettier and
`@shopify/prettier-plugin-liquid` pinned exactly), `.prettierrc`, a `.prettierignore` that ignores
everything except `posts/`, `AI-DISCLOSURE.md`, `LICENSE-prose.md` (CC BY 4.0 for `posts/`, with the
root `LICENSE` excluding it).

**Shipping a post is a merge.** Draft in gitignored `social/drafts/`, move the finished post into
`posts/` on a branch, run the humanizer pass as its own commit, open a PR, let the guards run,
squash-merge. `pages-sync` publishes from `main` only; a dispatch from another ref must be a dry run.

### Which repo to port from: `claude-code-loop`

| Difference          | sessions                | vote                     | loop                           |
| ------------------- | ----------------------- | ------------------------ | ------------------------------ |
| Prettier pin        | 3.9.10                  | 3.9.10                   | **3.9.10, matches the site**   |
| Namespace guard     | not ported              | yes (#157)               | yes                            |
| OG card location    | `social/images/`        | `social/images/` carve-out | `posts/images/<slug>/`       |
| Frontmatter test    | no                      | no                       | yes, plus shared attestation grammar |
| `claims_verified`   | no                      | no                       | yes                            |
| Publisher wiring tests | partial              | partial                  | yes (#199)                     |

The site pins Prettier **3.9.10** (checked 2026-12-02; this table first recorded 3.9.6 for the
site and 3.9.5 for sessions and vote, since bumped), and all three siblings now match it. Each
follows the site's bumps by hand, the drift their own READMEs call "the one way it can pass here
and still fail there." #310 pins this repo to the same versions.

Port from loop, with these adaptations:

- **OG cards in `posts/images/<slug>/`.** This repo's `.gitignore` already ignores `social/*`, the
  same reasoning loop used.
- **Tests go in `tests/` under pytest**, so they run in the existing `ci.yml` (loop uses
  `unittest` on bare `python3`; keep the tooling itself stdlib-only so the guards need no `uv sync`).
- **This repo had no `LICENSE` file.** Decision 6 settled it: MIT at the root, CC BY 4.0 for
  `posts/`, both stating that third-party article text and excerpts are not licensed by this repo
  (#310).
- **Keep the namespace guard.** This repo is the fourth publisher, and it is also the source of the
  site's daily ESG-feed commits (`website_export`, from the `-feed` worktree). The reconcile-retry
  loop already handles that race; the feed commit subjects (`Update ESG news feed - …`) do not look
  like a sync subject, so provenance stays unambiguous.

### Owner setup (one-time, outside this repo)

1. Fine-grained PAT, contents read/write on the Pages repo only, named for this repo.
2. GitHub Environment `pages-sync` in this repo with secret `PAGES_SYNC_TOKEN`.
3. Add the new category slug to the site's `display_categories`, or the filter chip never appears.
4. Verify with a `dry_run` dispatch before the first real publish.

## Recommended architecture for the digest

Three layers, each doing the thing it is good at.

### 1. A deterministic data pack (code, tested)

`scripts/build_digest_pack.py` writes one JSON file per issue: the window, every labeled article in
it (title, source, URL, date, brands, categories, sentiment, top evidence excerpts by rerank score),
deduplicated with the scorecard's own embedding dedup (0.56), plus the trend tables (per-brand,
per-category counts and sentiment over the long window, and scorecard rank movement), each with its
n. The pack records its query parameters, row counts and a content hash.

**Schema (D052, `schema_version` 1.0).** Categories and sentiments come from the `brand_labels`
columns of `labeled` articles only. Every tally counts distinct (article, brand, category) tuples:
an article has no single sentiment, a brand with duplicate label rows (#201) counts once and is
listed in `label_duplicates`, and disagreeing rows count `conflicting`. The funnel splits `skipped`
by `derive_label_source`; from schema 1.3 (#420, D080) it also counts the skips outside the ESG
share's denominator by reason class (`funnel.skips_outside_judged`), and the funnel caption refuses
a pack holding a class its remainder sentence does not describe. The ESG share's denominator is
`labeled` or `skipped` articles with a sportswear `brand_judgments` row, its numerator the labeled
ones among them, `null` when none was judged; labeled articles outside the denominator are counted
apart. Per-brand shares appear only in the trend tables, for brands with at least `--min-n` judged
articles. Trend tables (91 days by default since decision 10, D063; 90 under decision 5, D054; a
pack can hold several, each at least the window's length) are keyed by brand then category, with
scorecard rank movement read from stored snapshots, which are frozen when saved while the rest of
the pack is recomputed over current labels. The same database state, arguments and environment (embedding model and
library versions, `DEDUP_*`, `NOVELTY_EMBEDDING_MODEL`) give the same bytes and `content_sha256`.

Why code and not prompt: every number the series computes must be re-derivable (a figure from a
cited article's full text is checked by the owner instead, D081), and an LLM counting rows is
the failure mode. The prompt receives numbers; it never computes them. This is also what makes a
prompt change testable: the same pack under two prompt versions isolates the prompt.

### 2. A versioned summarization prompt

`prompts/digest/` with the same layout as `prompts/labeling/`: `registry.json` with a `production`
pointer (each version's `config.json` pins its model, max_tokens and effort, D053), and `vX.Y.Z/` directories holding `system_prompt.txt`,
`user_prompt.txt`, `config.json`. `PromptManager` already takes a `prompts_dir`, so it can load
these without changes.

A version is only reproducible if the model and its parameters are pinned with it. That argues for
calling the prompt through the API from a script (`scripts/draft_digest.py --pack … --version …`),
not running it as free-form instructions to whatever model the Claude Code session is on. Each post
records the prompt version, model and pack hash in upstream-only frontmatter (stripped on publish,
like `og_card_source`), so any post can be regenerated.

Iteration loop: keep the raw prompt output as `social/drafts/<date>-<slug>.raw.md` beside the edited
version, as the sibling repos do for the marketer. The raw-vs-shipped diff is the eval signal for the
next prompt version. A lighter version of D036 applies: compare two versions on the same packs before
moving `production`, judged on grounding (every claim traces to a pack row), coverage, and edit
distance to what shipped. Do not build a scoring harness until there are several issues to compare.

### 3. A skill that orchestrates, and the marketer for the framing

A project skill (`.claude/skills/sustainability-review/SKILL.md`, #313) runs one issue end to end: build the pack,
show its summary (counts, thin categories, below-threshold brands) for a go/no-go, draft with the
production prompt, save raw and working copies to `social/drafts/`, run the claim check against the
pack, then hand off to the post PR. The skill holds the procedure; the prompt version holds the
words. Built in #313 (D056): `scripts/digest_issue.py` derives the previous pack from `origin/main`
and checks the draft's links and quotes; a quote must come from an excerpt that names its brand. Putting the prompt text inside `SKILL.md` would version it only through git history, with no
pinned model and no registry.

**The marketer is the wrong tool for the digest body, and the right one around it.** Its voice
signatures are first-person narrative: self-deprecation openers, contrast pairs, optimization
framing. A news digest reports what third parties did, with citations, in a neutral register. It
also has no database access. Use it for:

- the series launch post (why this series exists, what the pipeline is, its limits),
- the one-paragraph editorial framing at the top of each issue, if the owner wants a personal note,
- the LinkedIn post announcing each issue,
- series planning (`social/series-outline.md`).

`marketer-retrospective` then calibrates those pieces, and the digest prompt's own versions
calibrate the body.

## Editorial guardrails (proposed)

The vote repo's guardrail is "nothing critical of a data source is published." This series has a
different risk: it summarizes news, much of it negative, about named companies.

- **Every factual claim links to the source article,** and says what the article reported, not what
  happened ("Reuters reported that …"). No claim that is not in a cited article.
- **Short quotes only,** from the stored evidence excerpts, linked to the source. No reproducing
  article text.
- **Sentiment is the pipeline's label, presented as such.** "The classifier labeled this negative on
  worker rights," not "Brand X behaved badly."
- **`claims_verified` is required,** as in the loop series: the date every claim was checked against
  the pack and its source URL. LLM summarization of 15 articles can still attribute a claim to the
  wrong brand.
- **State the window, the n, and the collection caveat** in every issue.

## Series shape (draft)

- **Cadence:** every two weeks, window aligned to the scorecard's default 14-day period, so the post
  and the `/esg-news` page agree.
- **Category:** `sportswear-sustainability-review` (owner, 2026-12-01; to add to
  `display_categories`). Tags carry the kind, exactly one of `launch` or `digest`, and topics
  (`esg`, `sustainability`, `trends`, brand names). `trends` is a section of every digest, so it is
  a topic tag rather than a kind (#310).
- **Sections:** superseded by decision 10 (the reader-facing format, #357, D062). Before it: a
  short first-person note; the funnel; what happened (by ESG category, brands named, cited);
  bright spots; where coverage stood over the 90-day trend window; a methods footer.
- **Charts:** superseded by decision 10 and D064 (#359): the charts are inline SVG in the post
  body, generated from the pack by `src/digest/charts.py`, with no publisher change. Before it: the
  site has Chart.js, ECharts and Plotly enabled via post frontmatter, so trend charts could be data
  in the markdown, and inline images would need a publisher extension.
- **OG card:** one series chassis with a two-panel per-issue specimen, generated from the pack
  (#343, D060; `posts/README.md` → Share cards). Under the reader-facing format (#365, D069) the
  panels are the window's funnel as the post states it and the issue's brands with their ESG items
  in this issue.

## Build order

1. Port the publishing machinery from `claude-code-loop` (one PR, no post; `pages-sync` stays inert
   until a dated post exists). Owner setup in parallel. #310
2. Data pack script with tests. #311
3. `prompts/digest/v0.1.0` and the draft script; generate a few back-issues from past windows as
   the prompt's first iteration set (not published). #312
4. The `sustainability-review` skill. Scripts and `prompts/digest/` keep "digest" as the code term
   for one issue of the series, since "review" already means label review in this repo
   (`review-labels`, and the planned `review-fps`). #313
5. Launch post (marketer), then the first digest. #314

## Decisions (owner, 2026-10-30)

1. **Build now, publish after the label cleanup (#230) settles.** Met (2026-12-01): #230's
   follow-ups are done through #300. #290 stays open, but it only moves rows between non-ESG
   content types, so it does not change the `labeled` set the digest reads (comment on #290).
2. **Prompt runs through the API with a pinned model,** so it can be automated later (cron or an
   agent workflow). Automation drafts; it does not publish. The cron builds the pack, drafts the
   issue and opens a PR; `humanizer_pass` and `claims_verified` are human attestations, so merging
   stays a person's act. A `digest_drafting` workflow under `src/agent/workflows/` is the natural
   home once the scripts exist.
3. **Two-week window, biweekly.** A week would be more actionable but the data flow cannot support
   it; four weeks would be stale. The pack script takes the window as a parameter, so if collection
   volume grows the cadence can tighten without code changes. Data density is reported in every
   issue as the funnel above.
4. **The trends section reports only notable changes since the previous issue,** as narrative: for
   example, coverage of a brand's environmental record turning positive after a new initiative,
   following months of negative coverage. It is not a standing table repeated every issue. Two
   consequences:
   - "Since the previous issue" means the previous issue's pack as published, not a recomputation
     (relabels would change it). **Settled in #311 (owner, 2026-12-03; D052): packs are committed.**
     A pack is published only when the post PR commits it as `data/digest_packs/<end-date>.json` on
     `main`, and the next issue reads the previous issue's pack from there. `build_digest_pack.py`
     writes drafts and back-issues to the gitignored `data/digest_packs/drafts/` by default, so an
     unpublished pack never looks like a published one. Packs hold article titles, URLs and short
     excerpts, which the public `esg_news.json` feed already publishes; from schema 1.2 (#360,
     D065) each window article's feed description (at most 600 characters) and the opening of its
     text (at most 1,200), which the feed does not publish: a bounded amount of new third-party
     text per article, never the full text. `LICENSE` and `LICENSE-prose.md` exclude third-party
     text.
   - A "turnaround" claim is causal and the data is thin. The prompt states only what coverage
     showed, with n on both sides ("coverage shifted from 4 negative to 3 positive items after X
     launched"), never why a brand changed, and a change below a minimum n is not reported as a
     trend. The minimum is to be set from the packs.

   **Revised in #312 (owner, 2026-12-04; D054): for the MVP the section reports current levels
   over the trend window, not changes since the previous issue.** The back-issue packs below
   showed that consecutive 90-day windows overlap by about 85%: between consecutive packs,
   no sentiment bucket of any row or category moved by more than 2 items and no row or category total by more than 3 (Nike, social went 7 to 10 and back to 7), and the industry ESG share moved by 0.2 to 1.5 percentage points. That
   is noise a post would narrate as news.
   Digest prompt v0.2.3 (production from #331, D057, until #361, D067; view 3, which also marks each excerpt by
   whether it names its brand, so only those are quoted) states, as v0.2.1 did, from
   code-computed and gated rows: categories across all brands and
   (brand, category) rows with at least `min_n` items; the industry-wide ESG share of coverage; a
   per-brand share for brands with at least 3 labeled articles (`share_min_labeled`, pinned in the
   version's `config.json`; this shows well-covered brands and leaves out brands with a measured
   low share, which the post counts); and how many brands or rows each gate left out. The previous
   issue's pack is still checked as the predecessor and only its window reaches the prompt. Change
   narration returns as a new prompt version once a measured issue-to-issue change exceeds noise;
   the comparison code (`trend_changes`, view 1) stays for it.
5. **Trend window 90 days, minimum n 5 (settled in #312, owner, 2026-12-04; D054).** 60 days had
   less n and reached the minimum in no row that 90 days missed (evidence below). A minimum of 3
   lets one- or two-item rows through; 8 leaves the section empty. `min_n` gates both a trend row's
   items and a brand's judged articles for its share; it is read from each pack, so the defaults
   (`DEFAULT_TREND_DAYS = (90,)`, `DEFAULT_MIN_N = 5` in `src/digest/pack.py`) govern new packs
   only. Revised to `(91,)` by decision 10 (#358, D063).

   **Back-issue evidence** (five packs for 14-day windows ending 2026-10-08, 10-22, 11-05, 11-19 and
   12-03, built 2026-12-04, not published). Labeled articles per window: 4 to 18; deduplicated
   labeled articles in the trend window: 18 to 22 at 60 days, 25 to 33 at 90. (Brand, category)
   rows reaching each minimum, and rows at or above it in both packs whose sentiment counts changed
   from the previous pack (the item total may be unchanged; rows crossing the minimum are not
   counted), at 60 / 90 days:

   | Issue ending | Rows ≥ 3 | Changed at 3 | Rows ≥ 5 | Changed at 5 | Rows ≥ 8 |
   |---|---|---|---|---|---|
   | 2026-10-22 | 2 / 2 | 2 / 2 | 1 / 1 | 1 / 1 | 0 / 0 |
   | 2026-11-05 | 2 / 2 | 1 / 1 | 1 / 1 | 1 / 1 | 0 / 1 |
   | 2026-11-19 | 1 / 2 | 1 / 2 | 1 / 1 | 1 / 1 | 0 / 0 |
   | 2026-12-03 | 2 / 4 | 1 / 1 | 0 / 1 | 0 / 1 | 0 / 0 |

   At 90 days the one row at minimum 5 was Nike, social, in each issue in the table (the 10-08 pack,
   used only as a predecessor, also had Nike, governance). Across all brands,
   social had 16 to 19 items, governance 8 to 11, environmental 4 to 6 and digital 0 to 6; between
   consecutive packs no sentiment bucket moved by more than 2 items, a category total by up to 3
   (social 19 to 16, digital 3 to 6), and the industry ESG share by 0.2 to 1.5 percentage points.
   Brands with at least 5 judged articles whose labeled articles reached 3: 5 or 6 in each issue in
   the table, 4 in the 10-08 pack (Nike, Adidas, Converse, Puma, Lululemon, Under Armour).
6. **MIT `LICENSE` for the repo,** with `LICENSE-prose.md` (CC BY 4.0) for `posts/`, as in the
   siblings.
7. **A short first-person note opens each issue, with some optimism.** The optimism has to be
   sourced: the pack lists the window's positive-sentiment items (and the 90-day ones as a
   fallback), and the note or a "bright spot" section draws from them with a citation. When the
   window has none, the note says so rather than inventing one. Under cron automation the body is
   drafted by the pinned prompt, and the note is written at PR time (by the owner, or the marketer
   in an interactive pass; D081 §7: Claude Code drafts it and the owner chooses and edits it), so the first-person voice stays the owner's.
8. **Series title Sportswear Sustainability Review, category slug
   `sportswear-sustainability-review`** (owner, 2026-12-01). The site's other series use their full
   names as slugs. The skill is `sustainability-review` (build order step 4).
9. **A window ends on a Sunday (UTC); the issue is built and published on the Tuesday after**
   (owner, 2026-12-08; #355, D061). Not Monday: cron runs on local time (PST), so a Sunday UTC's
   tail is collected Sunday evening and early Monday, scraped at 03:00 and 09:00 Monday, and only
   Tuesday's 06:30 `daily_labeling` run has labeled all of it. A pack built on Monday would miss
   part of Sunday (#341 is the gate for that). The first issue's window, 2026-11-23 to 2026-12-06,
   already ends on a Sunday.
10. **The reader-facing format (owner, 2026-12-09; #357, D062).** The first issue's v0.2.3 draft
    read as a pipeline audit. The readers are nontechnical: people following the brands they buy,
    and employees watching competitors. They come for a brand, so the post is written as news,
    organized by brand, with the pipeline's counts at the bottom. The owner reviewed a hand-written
    mockup of the first issue (window 2026-11-23 to 2026-12-06, pack `39e71449`) and approved it as
    the MVP shape; tweaks follow once it is live. The mockup is `docs/mockups/sustainability-review-issue-1.html`
    (open it in a browser; its yellow boxes are review notes, not post text).

    **Structure, top to bottom:**
    - **Working headline**, proposed by the model with the draft and edited by the owner at PR time.
      It names no brand.
    - **Opening note** (first person, the owner's, decision 7). Positive items are mentioned here,
      sourced; the tone is measured, never tabloid. There is no separate Bright spots section.
      D081 records who drafts the title and note, and how details from a full article are checked.
    - **Lead-in funnel chart** with three numbers: articles that mentioned a tracked brand
      (`funnel.collected`), articles about the brands (`esg_share.judged_articles`) and articles
      about ESG topics (`esg_share.labeled_judged_articles`, Digital included: the caption names
      all four categories, and counts the articles between the first two bars without calling them
      judged, #386), plus the date range. No other pipeline
      count appears above the methods footer.
    - **"Brands in this issue"**: a row of links to each brand's section.
    - **What the news said**: one section per brand, **alphabetical** (predictable, so readers find
      their brand). Each section summarizes what the coverage says in plain language, with the
      ESG category and sentiment as tags, and cites articles by number. Articles are references,
      not the subject of each sentence. Articles the pack groups as one story (#358) are written as
      one story and cite all of them. Quotes follow D057: verbatim, only from excerpts that name
      the brand.
    - **Brand context** under each section: the brand's items over the trend window, one square per
      item colored by sentiment (neutral hollow, so color is not the only cue), this issue's items
      outlined, and one sentence stated as counts. Below `min_n` the sentence says there are too
      few to call a trend; no "improving" or "worse" without the items behind it (D054's noise
      finding stands).
    - **Sources**: one numbered list for the whole post, so an article about two brands is listed
      once.
    - **The last 13 weeks**: a weekly chart across all brands of articles about the brands, with
      the ESG articles in color and this issue's two weeks marked. Counts are after near-duplicate
      removal. No per-brand series.
    - **How this was made**: the methods footer (code-written) with the full funnel in plain words,
      prompt versions and the pack hash.

    **Trend window 91 days** (13 weeks ending Sunday, one quarter; revises decision 5's 90), so the
    weekly bars are whole weeks (D061). `min_n` stays 5. The default changed with #358 (D063); packs
    keep the window they were built with.

    **The pack's schema 1.1 sections (#358, D063).** `story_groups`: the window's deduplicated
    articles that cover one story, by text similarity alone (threshold 0.70, no label guard,
    anchor-based so groups do not chain); the build's summary lists them for the owner's go/no-go.
    In each trend table, `brand_items`: every deduplicated (article, brand, category) item of each
    brand in the window, below `min_n` included, with this window's items marked (the brand
    context's squares; the counting unit is the scorecard's deduplicated items, not story groups);
    and `weekly`: collected, judged and ESG (labeled and judged) articles per week ending Sunday,
    after near-duplicate removal, nested so that ESG <= judged <= collected every week. The
    funnel chart counts before near-duplicate removal and the weekly chart after, so the window's
    weeks do not sum to the funnel. Prompt views 1-3 leave these sections out.

    **Settled in the implementing issues, with the architect's review:**
    - Whether brand context counts stories or articles (#358). Counting stories reads better (the
      two Adidas verdict articles are one story), but the scorecard counts deduplicated articles,
      and the post and the `/esg-news` page should not disagree. Settled: the pack's deduplicated
      items (D063 §4).
    - What the prompt reads beyond the excerpts (#360). Settled: each article's feed description
      and a capped lede, in pack schema 1.2, not the full text, which committed packs would
      redistribute (D065). Prompt v0.3.0 (superseded by v0.3.1, production since #361, D067; decision 11) replies in structured JSON, and
      code writes the post around it: the headline and owner-note comments, chart markers, brand
      row and headings, tags, numbered citations and the Sources list, and the methods footer with
      the funnel in the chart's words. Brand context's "too few to call a trend" is in each brand
      chart's caption.
    - Charts as committed images or as chart data in the post (#359). Settled: neither; inline
      SVG in the post body, generated from the pack by `src/digest/charts.py` between
      `<!-- digest-chart: <id> -->` markers and checked byte for byte against it (D064). No
      publisher change; text and outlines in `currentColor` follow the site's theme toggle; each
      chart's title names it and its caption states every number in words.
    - The citation markup (#360) and how the claim check resolves it (#361). Markup settled: an
      inline `<sup class="digest-ref">` token whose anchors carry per-issue keys, numbered by first
      citation, and a generated Sources list, renumbered by `digest_issue.py refs --write`
      (grammar in `posts/README.md`, D065). The claim check already counts a token's articles as
      its paragraph's links; section scoping is checked since #361 (D067).

11. **The reader-facing prompt's evaluation, and where prompting stops (owner, 2026-12-10; #360
    PR2, D066).** v0.3.0 and then v0.3.1 drafted the four back-issue windows ending 2026-10-22,
    11-05, 11-19 and 12-03 and the first issue's window (ending 2026-12-06), from packs rebuilt
    at schema 1.2 with a 91-day trend table (not published). Each draft was rendered, checked by
    `digest_issue.py check` and read by a fresh reader against its request input (the skill's
    6b). v0.3.1 changes only v0.3.0's system prompt, against what v0.3.0's drafts got wrong.

    | | v0.3.0 | v0.3.1 |
    |---|---|---|
    | Claims the readers found misstated, five drafts | 6 | 6 |
    | Claims they found untraced | about 10 | 7 |
    | Drafts with a quote `check` fails | 2 | 5 |

    Different reader instances counted each version, so the counts are a rough comparison. v0.3.1
    fixed some of what its rules named: headlines no longer name a brand or describe the volume of
    news, the one quote that held an excerpt's own attribution with the speaker's words (11-05)
    now holds only the speaker's words, a qualifier of scope was kept, and most "the report says"
    framing went. Rule 3's example is taken from that 11-05 excerpt, so the quote fix was seen
    only on the window its example came from and is unconfirmed elsewhere. It did not fix habits
    its rules also named: quoting a description or a lede (the commonest `check` failure),
    crediting a brand with facts from text that does not name it, and placing a remark at the
    wrong event (11-19 under both versions). It brought new slips of the same kinds (an announcer
    named, an actor added), a story group written twice and a sentence with no citation. Two of
    its rule-1 changes contradict other rules or leave a claim with no allowed form: articles that disagree are to be given version by version,
    each cited, while an article may not be a sentence's subject, and attribution is kept only
    when made to a person or an organization (D066 §5 lists v0.3.1's known defects).

    **Settled:** more rule text no longer pays; v0.3.1 is the candidate #361 evaluates (D066 §1
    gives the reason over v0.3.0), and what a draft still gets wrong is caught by `check`, the 6b
    reader and the owner, and fixed by the owner's edits in the post PR before merge. A further
    version changes what the model sees (for example, per-sentence brand flags in a description or
    lede, a flag on the title; #369), not what it is told, takes the architect gate first, and
    carries the fixes for v0.3.1's contradictory rules. `render` now refuses a segment with a letter or
    digit and no citation key, which v0.3.1 returned once. A quote holding a quotation of its own
    and a citation check on what the owner edits after rendering are #361's; a deterministic check
    for long passages copied from an article without quotation marks (#370) blocks the first
    digest.

    **Promoted (owner, 2026-12-11; #361, D067).** v0.3.1 is production. `check`, now reading brand
    sections and nested quotes, resolved every draft's numbered references; what it still flags on
    v0.3.1's drafts is quotes the owner removes and one uncited segment (10-22, a working copy made
    before `render` refused one), both fixed in the post PR. Production is not the same as
    publishable: #365, #370, #342 and #335 still block the first digest.

## Still open

- **Change narration** (decision 4, revised): when issue-to-issue changes exceed noise, as a new
  prompt version over view 1's `trend_changes`.
