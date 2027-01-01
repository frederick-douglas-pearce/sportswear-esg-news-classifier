---
name: sustainability-review
description: Produce one issue of the Sportswear Sustainability Review end to end, stopping before the post PR - build the data pack, take the owner's go/no-go, draft with the production digest prompt, save raw and working copies, run the claim check, have the owner check every quoted excerpt, then print the post-PR checklist. Use when the owner asks for the next issue, a back-issue, or "run the sustainability review".
---

# Sustainability Review: one issue, end to end

This skill holds the **procedure** for one issue (#313, D056). The draft's words are the digest
prompt's, in `prompts/digest/` under the registry's `production` version; never write prompt text
here or in the draft call. The series' own numbers (counts, charts, tags, footer) come from the
data pack (D052); a figure or detail from the full text of a cited article is source-backed and the
owner's to check (D081, step 6d). Every quote must be verbatim from an excerpt that names the brand
it is credited to.

**It stops before the post PR.** Moving the draft into `posts/`, the OG card, the humanizer pass and
`claims_verified` are the post PR's (step 7 prints its checklist). Nothing here commits or pushes.

## Inputs

Ask for, or take from the request:

- **Window end** (`END`, `YYYY-MM-DD`): in `issue` mode, default the most recent Sunday on or
  before yesterday (UTC): a window ends on a Sunday and the issue is built and published on the
  Tuesday after, once the Tuesday 06:30 `daily_labeling` run has labeled Sunday's tail (#355,
  D061). If the owner names an end that is not a Sunday, or runs the skill before that Tuesday
  run, say so and ask whether to go on. In `back-issue` mode, default yesterday (UTC). Must be a
  complete UTC day.
- **Mode:** `issue` (default; the next published issue) or `back-issue` (a past window for
  iteration: no predecessor from `main`, always stops before the PR, every output named
  `backissue-<END>…` so it is never mistaken for a published issue's file). Earlier iterations
  left `backissue-*` files in `drafts/`; when a name below is taken, ask the owner for a suffix
  (e.g. `-skill`, `-2`) rather than overwriting.
- **`--max-cost`** for the draft call (default `0.5` USD; the draft's worst case is printed first).

## Step 1: Preconditions

```bash
docker compose ps postgres            # the pack reads the database: must be running
git status --porcelain -- src/digest src/labeling scripts prompts/digest
```

The API key is checked by step 4's dry run, which refuses without one (do not read `.env`). The
`git status` command must print nothing: the draft's request hash depends on that code (the request
builder in `src/digest/draft.py` imports `src/labeling`'s message, model-spec and prompt modules),
so a tracked change there makes the raw draft unregeneratable from what it records. Untracked files elsewhere
(images, notebooks) do not matter. Stop and tell the owner if any check fails.

## Step 2: The previous issue's pack (mode `issue` only)

```bash
uv run python scripts/digest_issue.py predecessor --end END
```

- It fetches `origin/main` and reads the latest pack committed under `data/digest_packs/` there
  (never the working tree or `drafts/`). A failed fetch, a symlinked or misnamed pack, a pack that
  fails its hash, or a new window that does not start after the predecessor's end is **refused
  (exit 2)**: stop and show the owner the message. Do not work around it.
- On success it copies the pack to `data/digest_packs/drafts/main-<its window end>.json` and prints
  `--min-n` and `--trend-days` to use for the build. Use those unless the owner explicitly overrides
  them (say so in the report). `none` means this is the first issue: build with no `--min-n` or
  `--trend-days` (the defaults, 5 and 91, D062, D063) and pass no `--previous-pack` in step 4.

In `back-issue` mode skip this step (no predecessor) unless the owner names one.

## Step 3: Build the pack, then the owner's go/no-go

Build **once**, and ask for the go/no-go on that file, so the pack the owner approves is the pack
that is drafted (a second build can differ if labeling ran in between).

```bash
# issue, with a predecessor (N and T as step 2 printed them)
uv run python scripts/build_digest_pack.py --end END --min-n N --trend-days T
# first issue (step 2 printed none)
uv run python scripts/build_digest_pack.py --end END
# back-issue
uv run python scripts/build_digest_pack.py --end END -o data/digest_packs/drafts/backissue-END.json
```

The script refuses to overwrite an existing file. **Never pass `--force` without asking the
owner.** Show the owner the summary it printed (window, funnel, labeled after dedup, articles per
category with thin ones marked, story groups with their titles, trend tables with brands below
min n, prompt versions, and the `content_sha256`). Ask the owner to confirm each story group is one
story: from #360's prompt on, the draft writes a group as one story, so a wrong group is then a
no-go. A `REFUSED:` line in the summary is a no-go: the funnel chart, methods footer and OG card
cannot use the pack, so the owner relabels or rules the window's articles in the statuses or classes
it lists (it gives counts, not ids) and the pack is rebuilt (a `human_ruled` refusal waits on
#426); step 4's draft refuses such a pack too (#420, D080). Then ask with
AskUserQuestion: **go** (draft from this pack) or **no-go**. On
no-go, stop; ask whether to delete the pack file or leave it.

## Step 4: Draft with the production prompt

`D` below is **one** trend length: `91`, the series' trend window (13 weeks ending Sunday, D062,
D063; packs built before #358 hold `90`). The draft takes a single
`--trend-days`, even when the pack (or step 2's line) holds several.

```bash
uv run python scripts/draft_digest.py --pack PACK [--previous-pack PREV] --trend-days D --dry-run
```

Show the worst-case cost. **A dry run that exits non-zero stops the skill**: show the owner the
refusal and do not work around it (never `--force` an existing draft). Then the real call, with the same arguments plus
`--max-cost` (and, in back-issue mode, `-o social/drafts/backissue-END-<version>.raw.md`, the
version being the one drafted: the registry's `production`, or the candidate the owner named):

```bash
uv run python scripts/draft_digest.py --pack PACK [--previous-pack PREV] --trend-days D --max-cost 0.5 [-o OUT]
```

Never pass `--version`: the issue is drafted under the registry's `production`. The one exception
is a candidate's evaluation the owner asks for by name, run in back-issue mode only: the back-issue windows and the first issue's window alike,
each written as a back-issue draft (`backissue-END-<version>`), never as an issue's working copy. **Any non-zero exit
stops the skill**: 1 (refused before any call), 2 (unusable reply), 3 (API error), 4 (write failed;
the paid reply is on stderr). Report it to the owner.

## Step 5: The working copy

Make the working copy from the raw draft, and **never edit the raw draft**: raw-vs-shipped is the
digest prompt's evaluation signal.

- issue: `social/drafts/END-sustainability-review.md`
- back-issue: `social/drafts/backissue-END-<version>.md`

For a view-3 version (v0.2.x) copy the raw draft. For a view-4 version (v0.3.0 onward, D065) the raw
draft holds the model's reply JSON; render the working copy from it:

```bash
uv run python scripts/digest_issue.py render --draft RAW_DRAFT --out WORKING_COPY
```

It writes the post body around the reply: the working headline and the owner-note scaffold (both
HTML comments, the scaffold listing the pack's positive items with a citation token each), the chart
marker pairs, the "Brands in this issue" row, one section per brand (heading, tags, the model's
paragraphs with numbered citations), the Sources list and the methods footer. It refuses (exit 2) an
existing output, a reply whose brands, citation keys or strings the pack does not admit, and a
segment with a letter or digit and no citation key: show the
owner the message; the draft is regenerated, never edited.

## Step 6: Claim check

### 6a. Links and quotes (deterministic)

```bash
uv run python scripts/digest_issue.py check --draft WORKING_COPY --context \
  --write-input SCRATCHPAD/digest-input-END.txt
```

`SCRATCHPAD` is the session's scratchpad directory, written out as an absolute path; the input
file must not exist yet (`--write-input` never replaces a file).

Exit 0 means no finding; 1 means findings; **2 means refused, and stops the skill** (a pack whose
hash differs from the draft's `digest_pack_sha256`, a draft that no longer regenerates, an existing
input file, a database error under `--context`): show the owner the message. The findings are:

- **links** not in the pack;
- **quotes** not verbatim, word for word and in order, in an excerpt of an article their paragraph
  links (`unmatched`); that match only an article the paragraph does not link
  (`not_in_linked_article`); or where no matching excerpt names, under its stored brand, a brand
  the paragraph also names (`excerpt_does_not_name_brand`), in a view-4 brand section the
  section's brand (`excerpt_does_not_name_section_brand`); a quote that holds a quotation of its
  own, in every view: cut it to the speaker's words; and a quote that dropped quotation marks its
  excerpt holds (#370, D070): quote the speaker's words only;
- **copied article text** (`COPY`, every view, #370, D070): a run of 8 or more words of prose,
  outside quotation marks (as the check pairs them), that a window article's title, description,
  lede or excerpt (or a positive item's title) holds verbatim, listed per sentence with each
  source's citation key, field and URL. Link text is prose and joins the words around it. Article
  text is its publishers' (`posts/README.md`), so put each to the owner: rewrite it in other words,
  or drop it, or, only for a run with an `excerpt` among its sources, put it in quotation marks and
  re-run `check`, whose `QUOTE` status then decides whether the quote stands (the prompt quotes
  excerpts only; a title, description or lede is never quoted). There is no "keep". Record the
  owner's ruling on each in your report;
- **unparsed** text: a quote mark, URL, link syntax, raw HTML tag or HTML entity the check could
  not account for (straight double quotes that do not read as alternating opening and closing
  marks, such as an inch mark; a curly single quote; a blockquote line, also in a list item; a
  reference link, an autolink, a bare URL, a titled link; a methods footer before the last, or on
  view 4 any methods footer outside the code-written tail). URLs,
  tags and link syntax are looked for inside quotes and link text too. The check fails closed:
  what it cannot read, it reports.
- **Jekyll syntax** (`SYNTAX`, by file line): a Liquid tag (`{{`, `{%`), a kramdown attribute list
  or extension (`{:`, `{::`) or kramdown math (`$$`) anywhere after the frontmatter, HTML comments
  and the methods footer included, except inside a chart block, which must instead equal the
  generated chart. Jekyll would run or render it, and a malformed Liquid tag fails the site build,
  so it never ships: put each to the owner to remove or rewrite.
- **charts** (`CHART`, #359, D064): a chart marker that is malformed, nested, unclosed, repeated or
  without its blank lines, an unknown id or a brand with no items, or a non-empty block that
  differs from what the pack generates. In a draft or working copy an empty marker pair counts as
  not there yet, though its id is still checked; a post must hold every chart (post-PR checklist).
- **citations** (`REFS`, view 4 only, D065): a citation token that is malformed, names a key the
  pack does not hold, or is not numbered in order of first citation, and a Sources list or brand row
  that is missing or differs from what `digest_issue.py refs --write` writes. After any edit that
  adds, moves or removes a citation, run `refs --write` (below) before re-checking. A token's
  articles count as the paragraph's links for the quote rules. `check` refuses a raw view-4 draft
  (render it first).
- **brand sections** (`SECTION`, view 4 only, #361, D067): a heading or rule the owner added inside
  the brand sections, a missing or out-of-order brand heading, a comment sharing a line with text
  there, a tag line that differs from the pack's labels, a paragraph with text after its last
  citation token, a citation of an article not labeled for the section's brand, an indented code
  line, and in the body an inline link, citation-like text that is not a token, a
  backtick and three tildes in a row (a code fence). A brand chart outside its brand's section is a `CHART` finding.
  Only a paragraph's tail is read for citations: a sentence added before a later token counts as
  cited, and the owner's step-8 read of the post PR covers it.
- **the code-written tail** (`LAYOUT`, view 4 only, #335, D068): from `## Sources` to the end the
  file must be exactly what `render` writes: the Sources block, `## The last <n> weeks`, the weekly
  chart, then the methods footer byte for byte with one newline after it and nothing else. Every
  differing line is reported; block contents are `REFS` and `CHART`'s. The humanizer pass and the
  owner leave the tail as `render` wrote it: its wording is `draft.methods_footer`'s and
  `render.tail_text`'s. A change there to the view-4 footer wording, the funnel caption or the
  tail's headings fails committed view-4 posts (a new prompt version does not); until #375 the
  repair is a hand edit guided by `LAYOUT`, and the policy for published posts is #375's.

Then it lists **every quote** with its brand, category, sentiment, excerpt and the matched brand
text (the patterns can be lenient: "Columbia" in "British Columbia", "Converse" the verb), and
quotes under 4 words that match no excerpt as `short_unchecked`. It does not check numbers, a
figure in parentheses, or text in straight single quotes or opened with a curly apostrophe (6b
does). `--context` reads the database: for each
`excerpt_does_not_name_brand`, `excerpt_does_not_name_section_brand` or `not_in_linked_article`
quote it prints the passage around the excerpt in the article's stored text and the nearest
mention of the brand (its own paragraph first; for a quote in a view-4 brand section, the section's
brand), the evidence for 6c. An `unmatched` quote has no excerpt and so no passage.

### 6b. Every other claim (a fresh reader)

Spawn one **fresh, read-only** subagent (no edits, no commands that write). Give it the working
copy and the input file from 6a, **not the whole pack**: the prompt's rule is "nothing from outside
the input", so a number the prompt never saw must not pass because the pack holds it. The input
file holds the request's `<system_prompt>` (the rules) and `<user_message>` (the data). Its prompt:

- Facts come from the `<user_message>` only; the `<system_prompt>` is the rules. Wording a rule
  requires (a caveat it dictates, a sentence it asks for) is not an untraced claim; a rule the draft
  breaks is a finding.
- Check every claim in the working copy against the input: every number and count, every
  attribution (who reported, who said), every qualifier, every sentiment and category label.
  Report as untraced anything the input does not state, including counts of list entries the draft
  made itself ("all four categories", "the only row"), dropped qualifiers, any quotation in
  straight single quotes ('like this') or opened with a curly apostrophe (6a checks neither;
  under v0.2.x only, a title in the form rule 9's fallback template asks for, matching the input's
  title verbatim, is not a finding of yours, though 6a reports it as `COPY` when it runs to 8 or
  more words, and the owner rewrites or drops it (D070 §6); from v0.3.0 on a title in quotation
  marks is), any figure whose
  sign or parentheses differ from the input,
  and quotes credited to a speaker the input does not name (the slip classes the back-issue checks
  found, D054 §6).
- View 4 (v0.3.0 onward, D065; v0.3.1's rules and known defects, D066): the draft states what happened in plain words from each article's
  title, `description`, `lede` and excerpts, cited by number; check each statement against the
  articles its citation names (the Sources list maps numbers to titles, the input maps titles to
  keys). Report a statement whose citation names an article not listed for that brand, any count or
  trend over time in the prose (the chart caption states those; the prose must not), and a title,
  description or lede in quotation marks. Under v0.3.1 also report: an article, report, account,
  transcript or "the coverage" as a sentence's subject; a place, date, organization name or link
  between stories the input does not give, including a day or month worked out from an article's
  `date`; a dropped qualifier, scope, venue (a remark placed at the wrong event) or a changed verb;
  a story group written as two stories; a quote that holds a quotation of its own or an excerpt's
  attribution; and a headline over 11 words or naming a brand, or a product or person that
  identifies one. A description's or lede's `names_brand: true` says some sentence of it names
  the brand, not the sentence a fact comes from (D066 §5, #369).
- Where the input marks excerpts (`"names_brand"`, view 3, D057; in view 4 the `description` and
  `lede` too, per brand), list separately, for text marked `names_brand: false` for the brand:
  (a) every sentence that credits the excerpt's content to the brand (makes the brand the one who
  acted or said it);
  (b) every sentence that reuses a phrase of three or more of the excerpt's words without quotation
  marks, apart from names, figures and the excerpt's own subject phrase (rule 2 tells the model to
  keep that subject, e.g. "the sportswear company").
  A sentence that keeps the excerpt's subject, reuses no other such phrase and names the brand only
  in the pipeline-label sentence is in neither list (D057 §2).
- Do not list unquoted runs of 8 or more words that a window article's title, description, lede
  or excerpt (or a positive item's title) holds verbatim: 6a's `COPY` reports them (#370). List
  (b) is for shorter reuse.
- **Verdict first:** a complete table of claims (traced / untraced / misstated, with the input line
  it traces to) before any discussion.
- Mark each statement REPRODUCED (read or compared in the material given) or INFERRED.

Show its findings to the owner, and put each sentence from lists (a) and (b) to the owner (the
check cannot see paraphrases; `check --context` shows a flagged quote's passage only, so for these
the owner decides from the source article):
- (a) a brand-credited sentence stays only after the owner confirms which company the passage is
  about (6c step 2, D056 §1); otherwise the owner rewrites it with the excerpt's own subject, or
  drops it;
- (b) a sentence reusing the excerpt's wording is rewritten in other words, kept, or dropped, as
  the owner rules; a sentence that also holds a 6a `COPY` run cannot be kept (`COPY`'s ruling
  governs it).
Record the owner's ruling on each in your report.

**Every edit to the working copy in step 6, from 6a to 6d, is one the owner accepted.** Never
apply a finding automatically: an edit the owner did not accept would contaminate the
raw-vs-shipped signal, and `claims_verified` is the owner's attestation. This covers 6a's link,
unparsed and Jekyll syntax findings too: put each to the owner (remove the link or text, fix its
form, rewrite the syntax, or replace a link with the pack article's URL), and edit only as ruled.

### 6c. The owner checks every quoted excerpt (AC: #313, #119)

Walk the owner through 6a's quote table, one quote at a time: is the excerpt about this brand, and
does it support this category? Excerpts are checked for provenance, never for category relevance
(#119), so a high rerank score is no evidence.

**An excerpt that does not name the brand is never quoted.** For each quote 6a reports as
`excerpt_does_not_name_brand`, `not_in_linked_article` or `unmatched`:

1. Remove the quotation (the marks and the quoted words) from the working copy.
2. A paraphrase without quotation marks, still linked and attributed to the source ("Reuters
   reported that …"), may replace it **only after the owner confirms which company the passage is
   about**. For an `excerpt_does_not_name_brand` or `not_in_linked_article` quote, show the owner
   6a's `--context` block (the article passage and where the brand is named); the owner decides
   from it, or from the source article. An `unmatched` quote has no excerpt and no block: a
   paraphrase of it needs the owner to read the source article. A brand named nearby is evidence,
   not proof: a CISO's general advice in an interview names the company and is still not the
   company's action. Record the owner's ruling per item in your report.
3. Otherwise drop the item's claim.

**Each `short_unchecked` span goes to the owner too**: a scare quote or a phrase may stay as it
is; anything presented as a quotation that matches no excerpt is removed.

A quote the owner rules off-category or about another brand is removed the same way, even if 6a
passed it. Re-run 6a's command **without `--write-input`** until it exits 0: the input file from
the first run stands (editing the working copy does not change the request), and `--write-input`
refuses a file that exists, which exits 2. **Exit 0 after a removal says nothing about the paraphrase
that replaced it**: the check cannot see paraphrases; the owner's confirmation is the check.

### 6d. Details from a full article (D081)

The owner may add or correct a detail (a figure, a date or another fact) from the full text of an article
a sentence cites, which the pack does not hold (D081 §1). No script checks such a detail, so each
is the owner's to check against the article, and it stays only within D081 §2's limits:

- in a brand section, the article is one the paragraph cites and is labeled for the section's
  brand; in the owner's note, one the sentence cites and labeled for the brand the sentence credits;
- it elaborates an item the pack holds, never a story or brand the pack does not label, and never
  makes the prose disagree with the tags or charts of the item it elaborates;
- the passage is about this company, confirmed by the owner (D056);
- a relative time phrase in the article ("this fall", "last year") is neither copied nor turned into
  a date (#439's dating rule).

Quotes still come only from pack excerpts (D081 §3). A correction never makes the prose disagree
with the item's tags or charts: a category or sentiment the owner finds wrong is a label question
for #441, and until #441 rules, the owner decides it and the PR records the ruling (D081 §6). Until
#439 gives the 6b reader the cited articles' full text, a 6b untraced finding the owner traces to
the cited article, and that meets the limits above, moves to the source-backed list; the rest are
fixed or dropped as the owner rules. Keep the **source-backed list**: each such sentence with its
citation key, with no article passage (D081 §5).

The agent may show the owner an article's passage, but adds, changes or removes a detail only as
the owner rules. After any 6d edit, re-run 6a's command (without `--write-input`) until it exits
0.

## Step 7: Stop, and print the post-PR checklist

Report: the pack path and `content_sha256`, the raw draft and working copy paths, the predecessor
(or none), each step's exit code, the claim-check outcome, the owner's per-quote rulings, the
owner's ruling on each `COPY` finding (rewritten, quoted or dropped), the owner's rulings on the
paraphrases 6b listed, and 6d's source-backed list. In
back-issue mode stop here.

For an issue, print this checklist for the post PR (#314 does the first; nothing here performs it).
A view-4 post PR waits for #314's blockers (see #314): production is not publishable until they
close (D067 §8).

1. A feature branch from `main`, named per CONTRIBUTING.md with the post's issue number.
2. Move the working copy into `posts/YYYY-MM-DD-<slug>.md` with the frontmatter in
   `posts/README.md`. From the **raw** draft's frontmatter copy exactly these five fields, and no
   other `digest_*` field (the post's field set is closed): `digest_prompt_version`,
   `digest_model`, `digest_trend_days`, `digest_pack_sha256`, `digest_previous_pack_sha256`.
3. Copy **this issue's** pack, `data/digest_packs/drafts/END.json`, to `data/digest_packs/END.json`
   (never a `main-*.json` file: that is the previous issue's pack).
4. OG card at `posts/images/<slug>/og-card.png`: generate its brief from this issue's pack, with
   the post's `digest_trend_days`, then render it and look at it (Inkscape on `PATH`):
   `uv run python scripts/digest_issue.py card --pack data/digest_packs/drafts/END.json --trend-days <digest_trend_days> --out posts/images/<slug>/og-card.toml`,
   then `uv run tooling/render-og-card.py posts/images/<slug>/og-card.toml`. Commit the brief and
   `og-card.png`. Regenerate the brief rather than editing it: every count in the panels is a figure the post states, or derives from one, from the pack.
5. Humanizer pass as its own commit; set `humanizer_pass`. On a view-4 post, tell it to leave
   every `<sup class="digest-ref">` token, `<h3 id="digest-brand-…">` heading, marker pair and the
   blocks between markers exactly as they are, and everything from `## Sources` to the end of the
   file (the methods footer included: `check` reports any change to it as `LAYOUT`). Then, on a view-4 post: draft, for the owner, the title from the
   `<!-- HEADLINE: … -->` comment and the owner's note from the `<!-- OWNER NOTE … -->` scaffold (a
   positive item's token pasted after the sentence that cites it); the owner chooses and edits both
   (D081 §7). A detail from a full article in the note, or added at any later edit, meets 6d's
   limits and goes on the source-backed list; the title states no detail from a full article that a
   cited sentence of the post does not also state. Delete both comments (`check`
   on a post reports either as `PLACEHOLDER`, exit 1, and the test suite fails on either). Then number the citations and write
   the Sources list and brand row: `uv run python scripts/digest_issue.py refs --pack data/digest_packs/END.json --post posts/<post>.md --write`.
6. **Charts, after the humanizer commit** (the humanizer may touch captions). A view-4 working copy
   already holds a marker pair for each chart; for an earlier version, place a marker pair
   on its own lines for each chart (grammar in `posts/README.md`): `<!-- digest-chart: funnel -->`
   after the opening note, `<!-- digest-chart: brand:<Brand> -->` after each brand's section, and
   `<!-- digest-chart: weekly -->` after Sources, each followed by `<!-- /digest-chart -->`, with a
   blank line before and after the pair. Then fill them from the pack and look at them in both themes and at phone width:
   `uv run python scripts/digest_issue.py charts --pack data/digest_packs/END.json --post posts/<post>.md --write --preview <scratch>/charts.html`.
   It reads the trend table and pack hash from the post's frontmatter and exits 1 while an
   expected chart (the funnel, the weekly totals, one per brand with items in the window) has no
   marker. Never edit a block by hand: `check` and the test suite compare every block with what
   the pack generates.
7. **Re-run the quote check on the post** after the humanizer commit and the charts, and get exit 0:
   `uv run python scripts/digest_issue.py check --draft posts/<post>.md --pack data/digest_packs/END.json`.
   The humanizer pass and later edits, the owner's note among them, can bring a failing quote
   back, or an article's wording without quotation marks. It refuses (exit 2) when
   the post's `digest_pack_sha256` is missing or is not that pack's hash, and reports `CHART` for a
   missing chart or one that differs from the pack, `REFS` for citations `refs --write` would
   change, `SECTION` for brand-section text after a paragraph's last citation or broken sections,
   `LAYOUT` for anything after `## Sources` that is not the code-written tail, `COPY` for article
   text copied without quotation marks (rewrite or drop it; there is no keep), `QUOTE` for a quote
   that dropped its excerpt's quotation marks, and `PLACEHOLDER` for a render-step comment left in.
   Then, until #438 lands, run #438's first-version full-text copy scan of the post: copy the
   script from #438's body to a scratch path (never committed; it reads `DATABASE_URL`) and run
   `PYTHONPATH=. uv run python <scratch>/fulltext_copy.py <scratch>/<post>.md data/digest_packs/END.json 8`
   (8 words, as `COPY` uses), since a detail from a full article can enter at any edit up to merge.
   It does not skip quotations and prints only the longest run per sentence, so a quotation can hide
   a shorter copied run: run it on a scratch copy of the post with every quotation deleted (marks and
   words), the Sources list kept, never on the post itself. For each paragraph it reads the `a<n>`
   items the paragraph cites and checks every sentence of the paragraph against them: a paragraph
   citing no `a<n>` item is not scanned, and no `p<n>` item's article is read, so the owner reads
   each source-backed detail cited only to a `p<n>` item against its article for copied wording.
   Put each run it reports to the owner as a `COPY` finding (a run joining words across a deleted
   quotation is not one). Run it again after any rewrite, and after any later edit to the post up to
   merge, until it reports none; CI re-runs `check` on every push. Record the last run's result in
   the PR (D081 §4).
8. The owner checks every claim against the pack, the card's figures included, and each
   source-backed detail against its cited article, and sets `claims_verified` to that date. The PR
   description lists each source-backed sentence, in the post's final wording, with its citation
   key, and no article passage
   (D081 §5; the repository is public). The charts' figures are checked by code; the owner still reads
   their captions.
9. `npm run format:check`, then open the PR.
10. Before merging, re-run `digest_issue.py predecessor --end END` against current `main`: two
    open post PRs would name the same predecessor, and the second to merge breaks the series check.
