# posts/

Markdown sources for the **Sportswear Sustainability Review**, a biweekly blog series on the
sportswear ESG news this repository collects and labels (epic #309; plan in
[`docs/ESG_DIGEST_SERIES.md`](../docs/ESG_DIGEST_SERIES.md)). It publishes into the same Pages
`_posts/` namespace as three sibling series: `claude-code-sessions`, `us-presidential-vote-analysis`
and `claude-code-loop`, whose machinery this directory's tooling was ported from (#310).

**These are sources, not drafts.** Work in progress lives in `social/drafts/` (gitignored). A file
lands here when it is ready to be reviewed as a publishable post, on a branch, through a PR.

## AI disclosure

**[`AI-DISCLOSURE.md`](../AI-DISCLOSURE.md)** states how this repository and its posts are produced
and who stands behind every published claim.

## License

**[`LICENSE-prose.md`](../LICENSE-prose.md)** places everything in this directory and everything
under it, at any depth, under **CC BY 4.0**, this README included. The root
[`LICENSE`](../LICENSE) is MIT and excludes the top-level `posts/` directory, so the two grants cut
at the same boundary. Quotations and excerpts from news articles are their publishers', and
neither license covers them.

## Shipping a post

1. Draft in `social/drafts/`. For a digest, the `sustainability-review` skill does this and the
   claim check, and prints the rest of this list (#313, D056).
2. Move the finished post into `posts/` on a feature branch, with its OG card (below).
3. Run the humanizer pass as its own commit, and set `humanizer_pass`. For a digest, then re-run
   `uv run python scripts/digest_issue.py check --draft posts/<post>.md --pack data/digest_packs/<end>.json`
   and get exit 0: the pass can bring back a quote whose excerpt does not name its brand, or an
   article's wording without quotation marks (`COPY`).
4. Check every claim against its source, and set `claims_verified` to that date.
5. Open a PR. The guards below run on it.
6. Squash-merge. `pages-sync` publishes from `main`.

## Formatting

**Every file in this directory that Prettier can parse is checked by it, and nothing else in the
repo is.** [`.github/workflows/prettier.yml`](../.github/workflows/prettier.yml) runs
`prettier . --check` on every PR and every push to `main`, pinned to the **exact** formatter
versions the Pages site pins ([`.prettierignore`](../.prettierignore) scopes it to `posts/`).

These bytes are published to the Pages site, which runs its own `prettier . --check`. A file that
is dirty here turns the _site_ red, and keeps it red, because this repo's daily feed export pushes
to that repo every day and re-runs the check. Nothing enforces that this repo's pin matches the
site's: re-check it when the site upgrades.

**The trap: Prettier rewrites `*emphasis*` to `_emphasis_`, and that is not a configurable
style.** Write `_emphasis_`. Before you open the PR, from the repo root:

```bash
npm ci               # once
npm run format:write # rewrites posts/ in place
```

`npm run format:check` is what CI runs.

## Frontmatter convention

Every post requires this block. **Every field is required and must be non-empty, and no other
field is allowed**; `tests/test_posts_frontmatter.py` enforces the shape on every CI run.

```yaml
---
layout: post
title: "Post title"
date: YYYY-MM-DD HH:MM:SS-0800
description: "One-sentence summary used for previews and SEO"
categories: ["sportswear-sustainability-review"]
tags: ["esg", "sustainability", "launch | digest"]
og_image: https://frederick-douglas-pearce.github.io/assets/img/<slug>-og.png
og_card_source: posts/images/<slug>/og-card.png
featured: false
enable_math: false
humanizer_pass: vX.Y.Z | none
claims_verified: YYYY-MM-DD | none
---
```

`date` carries a time and a UTC offset, not a bare date, and its date part must match the
filename.

`enable_math: false` is fixed (#344, D059). The Pages site loads MathJax on a page unless the page
sets `enable_math: false` (`_includes/scripts.liquid`), and MathJax reads text between two `$` signs
as inline math, so a paragraph with two dollar figures would render the words between them as math.
The contract takes exactly one line, `enable_math: false`, unquoted: a quoted `"false"` is a string to
Jekyll and MathJax loads. There is no opt-in; a post that needs math changes the contract.

The field governs the post's own page only, and only because posts use `layout: post` (the distill
layout ignores it). The title is also shown on `/blog/`, the archive pages and other posts'
related-posts lists, and the description on `/blog/`, where MathJax follows the site default. So the
contract refuses any `$` in `title` or `description`: write `USD 2B`, not `$2B`. The field stops only
MathJax's in-browser typesetting: kramdown's `$$` math is a different thing, reported in a digest's
body by `scripts/digest_issue.py check` (#337) and, on committed digest posts, by
`tests/test_posts_frontmatter.py` (#361); the launch post is not checked.

**No `"` in `title` or `description` either** (#342, D071). The site writes both into meta tags
unescaped (`content="{{ page.title }}"`), so a straight double quote would cut the tag short on the
live page. Use curly quotes (“ ”) or none.

**A `digest` post also carries its provenance** (#312, D053), required on `digest` posts only
and refused on the `launch` post:

```yaml
digest_prompt_version: v0.2.1
digest_model: claude-sonnet-5-5
digest_trend_days: 91
digest_pack_sha256: <the pack's 64-hex content_sha256>
digest_previous_pack_sha256: <the previous issue's pack's content_sha256> | none
```

Copy them from the raw draft's frontmatter (`scripts/draft_digest.py`). With the packs committed
under `data/digest_packs/`, they identify the inputs the post was drafted from. The contract checks
that the prompt version is in `prompts/digest/registry.json` and that the model is the one its
`config.json` pins; the raw draft also records the request's sha256, which `--from-draft` checks.

**The post PR commits the issue's pack** as `data/digest_packs/<window end>.json` (copy it from
`data/digest_packs/drafts/`), and the contract checks the digest posts together against the
committed packs (#329, D055): each pack's `content_sha256` must match its body and its filename
its `window.end`; each post's `digest_pack_sha256`, and its `digest_previous_pack_sha256` unless
`none`, must name a committed pack that passes verification (D055 §3); every committed pack must be
the `digest_pack_sha256` of exactly one digest post; ordered by `date`, the first digest post says
`none` and each later one names the previous post's pack, and each pack's window starts after
the previous one ends (a skipped fortnight is fine).

**Adding a field** means editing the contract in `tests/test_posts_frontmatter.py`
(`_REQUIRED_FIELDS`, or `_DIGEST_FIELDS` for a field only a digest carries) and, if the field must
not reach the site, `DROP_FIELDS` in `tooling/publish-to-pages.py`; a field that does reach the site
goes in the `published` set of `tests/test_publish_to_pages.py`'s
`test_every_contract_field_is_either_published_or_stripped`. The field set is closed.

### Where an OG card lives

**`posts/images/<slug>/og-card.png`, committed.** `<slug>` is the post's filename without the
date prefix or the `.md`, so `posts/2026-12-15-sustainability-review-launch.md` pairs with
`posts/images/sustainability-review-launch/og-card.png`. The card must be committed, because the
publisher resolves it on a CI runner that has only what the checkout contains. Cards are not kept
under `social/`, which is gitignored here.

### The attestation fields

`humanizer_pass` and `claims_verified` record that a manual, judgment-heavy step was performed.
**Each guard enforces that an attestation was made, never that the underlying work was done
well.** A pattern-matcher cannot judge whether prose reads human or re-check a claim against its
source; what it can do is make an omission visible before merge instead of after publication.

- `humanizer_pass` — the version of the [humanizer](https://github.com/blader/humanizer) pass run
  on the post, `vX.Y.Z`, or `none`.
- `claims_verified` — the date every claim in the post was checked against its source (for a
  digest, the issue's data pack, and the cited article for any detail the pack does not hold),
  `YYYY-MM-DD`, or `none`.

`none` records a step deliberately declined. It keeps the post green without claiming work that
never happened, and it stays visible in the file. There is deliberately no `predates` value.

`tests/test_posts_frontmatter.py` enforces both, in `ci.yml`'s required `test` job. For
`humanizer_pass` there is also `tooling/check-humanizer-pass.py`, run by
`.github/workflows/humanizer-guard.yml`, which reports each post's value and counts the `none`s.
Both take the `vX.Y.Z`-or-`none` grammar from `tooling/attestation.py`.

## Share cards

Every post needs an OG card before it can publish: `og_card_source` is required and
`.github/workflows/og-card-guard.yml` (`tooling/check-og-cards.py`) fails a PR whose card does not
resolve. Cards are built from a **committed TOML brief**, so a card can be re-rendered after a
title edit:

```
uv run tooling/render-og-card.py posts/images/<slug>/og-card.toml
```

Inkscape must be on PATH; `uv` resolves Pillow from the renderer's PEP-723 header.
`tooling/og-card.example.toml` documents the brief format. **Only `og-card.png` (1200×630) is
committed**; `og-card.svg` and `og-card@2x.png` are intermediates `.gitignore` keeps out.

`tooling/og-card-template.svg` is the chassis shared with the sibling series (canvas, palette,
wordmark, renderer code all unchanged). **This series' frame** (#343, D060) uses its two-panel
specimen, both panels with the same number of rows, under the title `Sportswear Sustainability` / `Review · <window end>`
and the series mark `Sportswear Sustainability Review`:

- **A digest issue's card** (#343, D060; redesigned for the reader-facing format, #365, D069)
  shows in its panel rows figures the post states, in its words, except the overflow row's count, which is derived (below). Left, `This issue`: the
  funnel chart's three labels and counts (`funnel.collected`, `esg_share.judged_articles`,
  `esg_share.labeled_judged_articles`, counted before near-duplicate removal), then "ESG, after
  removing duplicates" (`dedup.after`, as the methods footer states it); its sublabel's day count
  is derived from the window dates the post states. The right panel, `Brands in this issue`,
  lists each window brand, in the post's order, with its ESG items in this issue (one per article
  and topic, so the rows can sum past the left panel's last row), the count its brand chart
  caption states. More than six brands show the five with the most items and "and <k> more
  brands", a count derived from the post's brand row; an issue with none says "No brand with ESG
  items". The shorter panel is padded with blank rows. The brief is generated, never hand-filled:

  ```
  uv run python scripts/digest_issue.py card --pack data/digest_packs/drafts/<end>.json \
      --trend-days <the post's digest_trend_days> --out posts/images/<slug>/og-card.toml
  ```

  It fills `tooling/og-card.digest.toml` (`src/digest/card.py`) and refuses a pack whose hash does
  not match, a pack whose named trend table lacks the chart sections (`brand_items`, `weekly`;
  every schema 1.0 pack), a `--trend-days` the pack does not hold, a window whose `days` differs
  from its dates, a malformed count, date or item, an existing `--out` without `--force`, and a
  pack holding several trend tables without `--trend-days`. **The card's figures are claims**, checked with the rest of the post
  under `claims_verified`; `digest_issue.py check` reads the post's markdown, not the card, and
  checking a committed brief against its pack is #349. The subhead's "about 50 sportswear and
  outdoor brands" is the template's fixed description of the series (the digest prompt's
  wording), not a pack field. The card reads the funnel labels, funnel counts and per-brand
  window items from `src/digest/charts.py`, so they change with the charts; the "after removing
  duplicates" row is the card's own wording and follows the methods footer.

- **The launch post's card** has the same chassis and series mark, titled `Review` with no
  window end, and no pack figures:
  `posts/images/sustainability-review-launch/og-card.toml`.

## Charts in a digest post

A digest post carries its charts as inline SVG in the body (#359, D064), generated from the
issue's pack by `scripts/digest_issue.py charts` (`src/digest/charts.py`), never written by hand.
Each chart sits between two marker lines, each alone on its line, with a blank line before the
opener and after the closer:

```markdown
<!-- digest-chart: funnel -->
<!-- /digest-chart -->
```

The ids are `funnel` (the window's three counts), `weekly` (the trend window's weekly totals) and
`brand:<Brand>` (one per brand with items in the window, the brand's name as the pack spells it,
e.g. `brand:Under Armour`). A post on a schema 1.1 pack holds exactly those charts; `charts
--write` fills the blocks from the trend table the post's `digest_trend_days` names and the pack
its `digest_pack_sha256` names. A marker nested in another, unclosed, repeated, not in this exact
form or without its blank lines, any other HTML comment naming `digest-chart`, an unknown id, a
brand with no items, and a block that differs from what the pack generates are findings in
`digest_issue.py check` (`CHART`) and in `tests/test_posts_frontmatter.py`'s chart check on
committed posts. In a draft an empty pair counts as not there yet, though its id is still checked once the draft records `digest_trend_days`. For prompt v0.3.0
onward, `digest_issue.py render` writes every pair into the working copy (#360).

The blocks need no frontmatter switch and no image files: the publisher copies the body as it is.
Text, axes and outlines use `currentColor`, so the charts follow the site's light/dark toggle;
`charts --preview <file.html>` shows them on both backgrounds and at a phone's width. Each has a
title, and a caption that states its numbers in words, which is what a screen reader reads with
it and what a feed reader that drops SVG shows. A brand chart's legend and caption name the mixed
mark (an item whose duplicate labels disagree on sentiment) only when that chart draws one (#367).

## Citations in a digest post

From digest prompt v0.3.0 (#360, D065) a digest post cites articles by number, and one Sources list
serves the whole post. The model cites by key; code writes every piece of markup below, and
`scripts/digest_issue.py refs --write` (`src/digest/refs.py`) renumbers it after an edit. Keys are
`a1`, `a2`, ... for the pack's window articles in pack order and `p1`, `p2`, ... for positive items
from the trend window that are not window articles.

- **Inline citation**, one token per citation point, right after the text it supports:
  `<sup class="digest-ref"><a href="#digest-ref-a2">1</a>, <a href="#digest-ref-a5">2</a></sup>`
  (anchors joined by `, `). The anchor carries the key; the number is the key's place in order of
  first citation.
- **Brand heading**: `<h3 id="digest-brand-<slug>">Brand</h3>`, the slug as the charts' ids slug it
  (`under-armour`). Only the exact heading of a brand the pack's articles name is masked from the
  quote check; any other heading is prose to it.
- **Brand row**, between `<!-- digest-nav -->` and `<!-- /digest-nav -->`, exactly one line:
  `<nav class="digest-brands" aria-label="Brands in this issue">Brands in this issue: <a href="#digest-brand-<slug>">Brand</a> · <a …>…</a></nav>`,
  the window brands (the trend table's `brand_items` keys) alphabetical ignoring case, joined by a space, a middle dot and a space.
- **Sources**, between `<!-- digest-refs -->` and `<!-- /digest-refs -->` under `## Sources`:
  `<ol class="digest-refs">`, then one line per cited key in number order,
  `<li id="digest-ref-<key>" style="scroll-margin-top: 66px"><a href="<url>">Title</a> · Source · Mon D</li>`
  (source and date left out, each with the separator before it, when the pack has none; the title falls back to the
  URL), then `</ol>`. A cited article whose URL is not a plain `http(s)://` link with no whitespace,
  quote, angle bracket or control character is refused.

Every brand, title, source and URL in generated markup is written with `refs.escape`: HTML-escaped
(quotes included) with braces as `&#123;` and `&#125;`, so no Liquid can form.

Each marker is alone on its line, with a blank line before the opener and after the closer, as for
the charts. A token in an HTML comment or inside a generated block is not a citation. `digest_issue.py
check` reports (`REFS`) a malformed token, a key the pack does not hold, numbers out of order and a
block that differs from what `refs --write` writes, and blanks both blocks before the quote check,
which counts a token's articles as its paragraph's links. These blocks belong to view-4 posts only:
on an earlier version's file `check` reports a refs or nav marker and any citation token, and blanks nothing.

**Brand sections (#361, D067).** On a view-4 file `check` reads the region between
`## What the news said` and `## Sources` (each exactly once, in that order, with a blank line on
each side) as the brand sections, split only at the generated brand headings. One reader
(`refs.sections`) decides which section a line is in, and the claim check and the chart check
take its line ranges. `check` reports (`SECTION`):

- any other heading or rule line in the region (`#`, also after list markers, a setext underline, a
  thematic break, an HTML heading), text before the first brand heading, a comment sharing a line
  with other text anywhere after the frontmatter, a brand heading without a blank line on each side
  (blank as kramdown reads it: spaces, tabs, form feeds, vertical tabs) or outside the region, and
  window brand headings missing, repeated or out of alphabetical order. Any other heading added
  inside the region never ends a section: the text after it is still checked as the brand's. A
  second `## What the news said` or `## Sources` is reported, and no section is read. A heading
  outside the region that only resembles a generated one is not read yet (#373);
- a tag line (the first paragraph after a brand heading) that differs from what the pack's labels
  give;
- a paragraph or list item whose text after its last citation token holds a letter or digit, or that
  has no token. Only the tail is read: a sentence inserted before a later token counts as that
  token's, and the owner's read of the post PR (post-PR checklist, step 8) covers it;
- a token citing an article not labeled for the section's brand, or a positive item's key;
- a quote whose matching excerpt is not stored under the section's brand naming it (in a section,
  the brand is the section's, not a brand the paragraph names);
- a line indented as a code block;
- in the body, an inline link (the Sources list holds the only article
  links), citation-like text that is not a token (`[^1]`, `[3]`, `[ 3 ]`, `［3］`, `[a4]`; `(3)`, `³`
  and `^3` are left to the reader), a backtick and three tildes in a row (a fence at any indent or
  after a list marker; code shows a token as text). An indented code block in the owner's note is
  not read yet (#373).

From the `## Sources` line to the end of the file, a view-4 post is exactly what `render` writes
(`LAYOUT`, #335, D068): `## Sources`, the refs block, `## The last <n> weeks`, the weekly chart
block and the methods footer (`draft.methods_footer` for the post's pack, `digest_prompt_version`
and `digest_trend_days`), each separated by one blank line, with one newline after the footer and
nothing else. The block contents are compared by `REFS` and `CHART`; every other line that differs
is a finding. When the `## Sources` line is unique, the claim check reads none of the tail (it is
blanked), Liquid and kramdown syntax in it is still reported (`SYNTAX`), and nothing is cut at a
methods footer, so a footer-like block above `## Sources` is reported as unparsed. A change to the
view-4 wording of `methods_footer`, to the funnel caption it reuses, or to the tail's headings makes
committed view-4 posts fail the test suite (a new prompt version does not: each post's footer is
built from its own `digest_prompt_version`). Until #375 adds a tool, the repair is a hand edit of
the post's tail guided by the `LAYOUT` findings; whether a published post's generated wording is
rewritten or the renderer is versioned is #375's decision.

Line endings are read as `\n`, a lone carriage return included, and only `\n` breaks a line.
Each brand chart must sit in its brand's section (`CHART`). In every view a quote that holds a
quotation of its own (an opening or doubled single quote, or an inner double quote: an excerpt's
own quotation, or an attribution that carries one) is reported, for the owner to cut it to the
speaker's words, and so is a quote that dropped quotation marks its excerpt holds (#370, D070).
In every view, article text copied without quotation marks is reported (`COPY`, #370, D070): a run
of 8 or more words of prose (`claims.COPY_MIN_WORDS`, the owner's threshold) that a window
article's title, description, lede or excerpt, or a positive item's title, holds verbatim. `check`
lists each run under its sentence (a location aid: an abbreviation's period can start one), with
each source's citation key, field and URL; the committed-post check lists each run. Text in the
quotation marks the check pairs (curly always, straight when they pair; otherwise the paragraph is
also `UNPARSED`), citation tokens, generated headings, a tag line equal to code's, chart blocks,
the Sources list, the brand row, HTML comments and the code-written tail are not read. Link text
is prose and joins the words around it (the link's target is not read); single-quoted text is
prose. The owner rewrites each run in other words or drops it; only a run with an excerpt among
its sources may instead be quoted, and the re-run quote check decides whether that quote stands.
Article text is its publishers', and an unquoted copy would ship as this post's CC BY 4.0 prose.
Lowering the threshold, changing the word rule (`claims.tokens`) or adding a source kind re-checks
committed posts (#375).
`tests/test_posts_frontmatter.py` runs the same check (`src/digest/postcheck.py`'s `check_text`)
on committed digest posts against their committed packs, citations, quotes, brand sections and
the code-written tail alike, and their charts' placement. The markup renders as written under the site's kramdown
(2.5.2, kramdown-parser-gfm 1.1.0, GFM input): tokens, ids and the tag line's emphasis survive and
nothing is read as a footnote, by a probe whose run is recorded on PR #371; the production build
checks them on every post PR and before every publish (The site build check, below).

The render step also writes two HTML comments a post must not keep: `<!-- HEADLINE: … -->`, the
model's working headline, and the `<!-- OWNER NOTE … -->` scaffold. `check` on a post and
`tests/test_posts_frontmatter.py` report either as `PLACEHOLDER`.

## Categories and tags

`categories` names the **series**, not the kind of post, and is always
`["sportswear-sustainability-review"]`. The Pages site drives its blog filter chips off categories.

> ⚠ **The slug must be in the site's `display_categories` allowlist** (`_config.yml` in the Pages
> repo) before its chip appears. Nothing here can detect that it is missing.

The kind of post lives on the **tags** axis. Exactly one kind tag, from this closed set:

- `launch` — the one post that introduces the series.
- `digest` — each biweekly issue.

Add topic tags alongside the kind: `esg`, `sustainability`, `trends`, ESG categories, brand names.

## Linking to repo files

Posts deploy to a separate site, so relative paths into this repo will not resolve. **Always use
full GitHub URLs:**

- File: `https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/blob/main/<path>`
- Directory: `https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/tree/main/<path>`

## Filename convention

`YYYY-MM-DD-short-slug.md`, Jekyll-style. The date must match the `date:` frontmatter field.

## Publishing

`tooling/publish-to-pages.py` and
[`.github/workflows/pages-sync.yml`](../.github/workflows/pages-sync.yml) sync `posts/` to the
Pages site on every push to `main` that touches `posts/`. The Action owns auth and the
reconcile-retry push; the script owns the frontmatter transform, the OG-card resolution, and the
content-compare that makes re-runs idempotent. **The script never formats anything**: the body is
copied byte-for-byte.

**Upstream-only fields are stripped on publish**: `og_card_source`, the two attestations, and a
digest's five `digest_*` provenance fields.

**`pages-sync` publishes from `main` only.** A run from any other ref must be a `dry_run` dispatch,
or the first step of its `sync` job fails (`tests/test_pages_sync_guard.py`); that job runs after
`build-check` (The site build check, below), and a failed `build-check` stops the run first.

### The shared-namespace guard

Four repos write into one `_posts/` directory, so a slug collision would mean one series silently
overwriting another's published post. `assert_no_foreign_overwrite` prevents it: before any write,
a target that already exists with different bytes must have been published last by a sync from
**this** repo, or the run aborts. Ownership is read from the Pages repo's history, from the commit
subject `chore(sync): publish posts from <repo>@<sha>` under the author `pages-sync[bot]`. Those
two strings are a cross-repo API shared with the siblings' guards: do not change them.

This repo's daily feed export also commits to the Pages repo (`Update ESG news feed - <date>`,
feed files only). Those commits are not sync commits and touch no post or card, so the guard
ignores them.

**Reciprocity is partial.** `us-presidential-vote-analysis` and `claude-code-loop` carry this
guard; `claude-code-sessions` does not, so a sessions sync can still overwrite anyone's. **Keep
slugs distinct across all four series.**

### The site build check

Before a post reaches the site, the site is built with it (#342, D071).
[`.github/workflows/site-build-check.yml`](../.github/workflows/site-build-check.yml) checks out
the Pages repo's `main`, copies every dated post in with `tooling/publish-to-pages.py` (as
`pages-sync` does, so a namespace-guard refusal shows up too), builds the site with the site's own
recipe (Ruby 3.3, `bundle install --jobs 4`, `JEKYLL_ENV=production bundle exec jekyll build`),
and runs `tooling/check-site-build.py` on the result.

**It reads the built pages, not only the build's exit status**, because `jekyll build` exits 0 on
a missing layout, frontmatter it cannot read and a post it skips. For each post it reports:

- a build-log line that names the post and says warning, error or exception;
- no page at the post's permalink (`/blog/:year/:title/`, read from the site's `_config.yml`), or a
  page whose `twitter:title` is not the post's title;
- an `og:image` that is not the post's `og_image`, or that image missing from the built
  `assets/img/`;
- on a `digest` post (by its kind tag): no chart figure, or a built page whose chart figures
  (`<figure class="digest-figure" id="digest-chart-…">`, each with an `<svg>`), citation tokens and
  anchors, brand headings, Sources entries or brand row differ from the source, or that holds
  footnote markup. It compares elements, never comments: the production minifier may strip the
  `<!-- digest-chart -->` markers.

**It runs in two places.** On a pull request that touches a post or the publishing code, where it
is path-filtered and so not a required check (owner setup, step 6); and inside `pages-sync`, as
the `build-check` job that `sync` needs, so nothing is pushed unless the site built with the posts.
A publish now waits for a full site build, and a dry-run dispatch runs it too. What is built is the
Pages repo's `main` as of `build-check`'s checkout; `sync` clones it again afterwards, so commits
that land there in between (a sibling's post, the feed export) are pushed alongside posts that were
never built with them.

**It holds no write credential to the Pages repo.** It names no environment and no secret, checks
out the public Pages repo with no `token:` input (so with the job's read-only `GITHUB_TOKEN`),
persists no credential, and has `contents: read` only (`tests/test_site_build_workflow.py`). On a
publish it does run the Pages repo's Gemfile and plugins inside this repo's Actions; what that
code can reach, and why the PAT is not among it, is D071's threat statement. Keep it that way: never add `secrets: inherit` to the
`build-check` call, and never give either job an `if:` (a skipped `build-check` skips `sync` with
nothing failed).

**Deliberate differences from the site's build:** `--future`, so a post dated after the build is
still built and checked (the check prints a notice; the site shows the post from its first build
after its date); no purgecss (CSS only); Python 3.12, the interpreter `pages-sync`'s publisher and
the checker run on, not the site's 3.13, and no pip cache. A tripwire step fails when the site's `deploy.yml` no
longer contains one of the recipe's four key strings; update the workflow to match. An added flag
or step there is not caught, and neither is the site's Python version.

**What the production build does to a digest, observed.** A digest post generated from the test
fixture was built once on a throwaway branch (draft PR #382, never merged): the production build removed every HTML comment, the chart markers included, and kept the figures, their SVGs, the citation tokens, brand headings, Sources entries and brand row. The SVG markup is not byte-identical to the source, and the checker asserts an `<svg>` in each figure without comparing its content. That post and its built page are
`tests/fixtures/site_build/`, which `tests/test_check_site_build.py` checks the checker against.

**Reading a failure.** The check step lists each failing post and why. A build that fails with no
log line naming one of this repo's posts may be the site's own `main`: check the Pages repo's
latest Deploy site run. On a pull request the built site is uploaded as the `built-site` artifact
(7 days): unzip it and serve it with `python3 -m http.server` to look at a post, at phone width
too. After a failed `pages-sync`, fix the cause and **dispatch the workflow from `main`; never
re-run the failed run**. A re-run behind a later change to `posts/` is refused (see below).

There is no local equivalent of the workflow: it needs Ruby and the site's gems. To look at a built
post, use the pull request's `built-site` artifact.

## Owner setup (one-time)

Do steps 1 to 3 **before merging the PR that adds this file**: merging touches `posts/`, which
triggers `pages-sync`, and a workflow that names an environment that does not exist makes GitHub
create it with no branch restriction.

1. **Create the `pages-sync` environment** (Settings → Environments → New environment, named
   exactly `pages-sync`) and **restrict its deployment branches to `main`**. The workflow's "only
   main may publish" guard gates _publishing_, not _token exposure_: a dry-run dispatch from any
   branch still enters the environment and runs that branch's publisher in a step that holds the
   token.
   The branch restriction is what closes that, and no test in this repo can check it. It also
   means dry runs are dispatched from `main` only.
2. **Create a fine-grained PAT** with `contents: read and write` on the Pages repo
   (`frederick-douglas-pearce.github.io`) **only**, named for this repo.
3. **Add it to the `pages-sync` environment as a secret named exactly `PAGES_SYNC_TOKEN`.** An
   environment secret is exposed only to jobs that name that environment; a repository secret
   would be reachable from every workflow here.
4. **Add `sportswear-sustainability-review` to `display_categories`** in the Pages repo's
   `_config.yml`, or the series' filter chip never appears.
5. **Verify with a dry run** before the first real publish: Actions → Pages sync → Run workflow
   from `main` with `dry_run` ticked. With no dated post both jobs exit green at their `detect`
   steps; with one, `build-check` builds the site with the posts and checks them, then `sync` writes
   the diff to the job summary and exits before the push. A failed `build-check` fails the run
   before `sync` starts.
6. **Do not make `og-card-guard`, `humanizer-guard` or `Site build check` required status
   checks.** All three are path-filtered, so a PR that touches no post would wait on them forever. The required check
   stays `ci.yml`'s `test`, which runs the frontmatter contract on every PR.

The token reaches three places: the preflight's presence check, the Pages clone, and the Publish
step. No checkout persists a credential (`persist-credentials: false`), so nothing under
`pages/.git/` or `source/.git/` holds one. The Publish step copies the token into a shell variable and
unsets it, so no child process inherits it, and passes it, as a masked auth header in one command's
environment, only to `git push` and the reconcile `git fetch`. That guards against accidents, not
hostile code: a process running as the same user in that step can still read the step shell's
starting environment from `/proc/<pid>/environ`. The boundary against hostile code is step 1's
branch restriction (only reviewed `main` runs in the environment). Never dump `env` in that step,
and never upload the workspace as an artifact.

**Do not re-run an old failed publish.** A re-run keeps its original commit, so it can cancel a
pending newer publish. Dispatch the workflow from `main` instead.

The `sync` job's stale-run guard (#320, D078) refuses any publishing run whose commit is behind a
later commit on `main` that changes the publisher's inputs: `posts/` (OG cards included, because
they live under `posts/images/`) or `tooling/publish-to-pages.py`. It also refuses a commit that
`main` no longer contains, a commit whose guarded paths differ from `main`'s though no later
commit is listed as changing them (a merge resolution), and a run whose fetch of `main` fails.
Every refusal comes before the token, the Pages clone and the transform. A refusal for a later
change names the newest such commit and the count. Dry runs are exempt.

A refused run publishes nothing, and no newer run is promised. **After a refusal, dispatch the
workflow from `main`.** If a later run already published `main`'s posts, the dispatch pushes
nothing (the publisher compares content).

- **Two post merges minutes apart.** The first run can be refused. The newer run, queued behind
  it, publishes unless something cancels it.
- **A change to `tooling/publish-to-pages.py` alone** triggers no run, because the push filter is
  `posts/**`. A post run it overtakes is refused with nothing queued, so dispatch from `main`.
- **A re-run** can cancel the pending newer run before it is refused itself. Dispatch from `main`.
- **A change and its revert** still refuse. Dispatch from `main`.
- **Runs created before the guard existed.** A re-run of such a run uses that run's workflow file,
  which has no guard. Do not re-run those.

The guard fetches `main` itself, without credentials, into `refs/pages-sync/main`. It does not read
`origin/main`, because `actions/checkout` resets that ref to the run's commit when `main` has
moved.

## Tests

The publishing tests (`tests/test_publish_to_pages.py`, `test_check_og_cards.py`,
`test_check_humanizer_pass.py`, `test_posts_frontmatter.py`, `test_pages_sync_guard.py`,
`test_publish_dry_run.py`, `test_check_site_build.py`, `test_site_build_workflow.py`) run under
`uv run pytest` with the rest of the suite. The four ported
from claude-code-loop's stdlib `unittest` suite still run under bare `python3 -m unittest`, but
`test_pages_sync_guard.py`, `test_publish_dry_run.py` and `test_site_build_workflow.py` need pytest
and PyYAML, and `test_check_site_build.py` imports the digest test fixtures, so it needs the
project's environment. The publisher,
guards, site-build checker and attestation grammar stay stdlib-only, so the guard workflows and the
site build check run them with no `uv sync`;
the card renderer is run by hand with `uv run`.
