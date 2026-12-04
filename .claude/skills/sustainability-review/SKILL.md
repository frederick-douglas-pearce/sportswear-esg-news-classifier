---
name: sustainability-review
description: Produce one issue of the Sportswear Sustainability Review end to end, stopping before the post PR - build the data pack, take the owner's go/no-go, draft with the production digest prompt, save raw and working copies, run the claim check, have the owner check every quoted excerpt, then print the post-PR checklist. Use when the owner asks for the next issue, a back-issue, or "run the sustainability review".
---

# Sustainability Review: one issue, end to end

This skill holds the **procedure** for one issue (#313, D056). The words are the digest prompt's,
in `prompts/digest/` under the registry's `production` version; never write prompt text here or
in the draft call. Every number in an issue comes from its data pack (D052), and every quote must
be verbatim from an excerpt that names the brand it is credited to.

**It stops before the post PR.** Moving the draft into `posts/`, the OG card, the humanizer pass and
`claims_verified` are the post PR's (step 7 prints its checklist). Nothing here commits or pushes.

## Inputs

Ask for, or take from the request:

- **Window end** (`END`, `YYYY-MM-DD`): default yesterday (UTC). Must be a complete UTC day.
- **Mode:** `issue` (default; the next published issue) or `back-issue` (a past window for
  iteration: no predecessor from `main`, always stops before the PR, every output named
  `backissue-<END>…` so it is never mistaken for a published issue's file). Earlier iterations
  left `backissue-*` files in `drafts/`; when a name below is taken, ask the owner for a suffix
  (e.g. `-skill`, `-2`) rather than overwriting.
- **`--max-cost`** for the draft call (default `0.5` USD; the draft's worst case is printed first).

## Step 1: Preconditions

```bash
docker compose ps postgres            # the pack reads the database: must be running
git status --porcelain -- src/digest scripts prompts/digest
```

The API key is checked by step 4's dry run, which refuses without one (do not read `.env`). The
`git status` command must print nothing: the draft's request hash depends on that code, so a tracked
change there makes the raw draft unregeneratable from what it records. Untracked files elsewhere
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
  `--min-n` and `--trend-days` to use. Use those unless the owner explicitly overrides them (say so
  in the report). `none` means this is the first issue: pass no `--previous-pack` in step 4.

In `back-issue` mode skip this step (no predecessor) unless the owner names one.

## Step 3: Build the pack, then the owner's go/no-go

Build **once**, and ask for the go/no-go on that file, so the pack the owner approves is the pack
that is drafted (a second build can differ if labeling ran in between).

```bash
# issue
uv run python scripts/build_digest_pack.py --end END --min-n N --trend-days T
# back-issue
uv run python scripts/build_digest_pack.py --end END -o data/digest_packs/drafts/backissue-END.json
```

The script refuses to overwrite an existing file. **Never pass `--force` without asking the
owner.** Show the owner the summary it printed (window, funnel, labeled after dedup, articles per
category with thin ones marked, trend tables with brands below min n, prompt versions, and the
`content_sha256`), then ask with AskUserQuestion: **go** (draft from this pack) or **no-go**. On
no-go, stop; ask whether to delete the pack file or leave it.

## Step 4: Draft with the production prompt

```bash
uv run python scripts/draft_digest.py --pack PACK [--previous-pack PREV] --trend-days T --dry-run
```

Show the worst-case cost and any refusal. Then the real call, with the same arguments plus
`--max-cost` (and, in back-issue mode, `-o social/drafts/backissue-END-<version>.raw.md`, the
version being the registry's `production`):

```bash
uv run python scripts/draft_digest.py --pack PACK [--previous-pack PREV] --trend-days T --max-cost 0.5 [-o OUT]
```

Never pass `--version`: the issue is drafted under the registry's `production`. Exit 2 (unusable
reply), 3 (API error) and 4 (write failed; the paid reply is on stderr) stop the skill; report them.

## Step 5: The working copy

Copy the raw draft to the working copy, and **never edit the raw draft**: raw-vs-shipped is the
digest prompt's evaluation signal.

- issue: `social/drafts/END-sustainability-review.md`
- back-issue: `social/drafts/backissue-END-<version>.md`

## Step 6: Claim check

### 6a. Links and quotes (deterministic)

```bash
uv run python scripts/digest_issue.py check --draft WORKING_COPY --context \
  --write-input "$SCRATCH/digest-input-END.txt"
```

Exit 0 means no finding; 1 means findings; 2 means refused (a pack that does not match the draft's
`digest_pack_sha256`, or a draft that no longer regenerates). It reports links not in the pack, and
quotes that are not verbatim in an excerpt of the article their paragraph links, that match only
another article, or whose excerpt does not name a brand the paragraph names. Then it lists **every
quote** with its brand, category, sentiment, excerpt and the matched brand text (the patterns can
be lenient: "Columbia" in "British Columbia", "Converse" the verb). It does not check numbers.
`--write-input` writes the prompt input the draft was made from, for 6b (`$SCRATCH` is the
session's scratchpad directory). `--context` reads the database: for each quote whose excerpt does
not name its brand it prints the passage around the excerpt in the article's stored text and the
nearest mention of the brand (its own paragraph first), the evidence for 6c.

### 6b. Every other claim (a fresh reader)

Spawn one **fresh, read-only** subagent (no edits, no commands that write). Give it the working
copy and the input file from 6a, **not the whole pack**: the prompt's rule is "nothing from outside
the input", so a number the prompt never saw must not pass because the pack holds it. Its prompt:

- Check every claim in the working copy against the input: every number and count, every
  attribution (who reported, who said), every qualifier, every sentiment and category label.
  Report as untraced anything the input does not state, including counts of list entries the draft
  made itself ("all four categories", "the only row"), dropped qualifiers, text copied without
  quotation marks, and quotes credited to a speaker the input does not name (the slip classes the
  back-issue checks found, D054 §6).
- **Verdict first:** a complete table of claims (traced / untraced / misstated, with the input line
  it traces to) before any discussion.
- Mark each statement REPRODUCED (read or compared in the material given) or INFERRED.

Show its findings to the owner. **Edit the working copy only for findings the owner accepts.**
Never apply them automatically: an edit the owner did not accept would contaminate the
raw-vs-shipped signal, and `claims_verified` is the owner's attestation.

### 6c. The owner checks every quoted excerpt (AC: #313, #119)

Walk the owner through 6a's quote table, one quote at a time: is the excerpt about this brand, and
does it support this category? Excerpts are checked for provenance, never for category relevance
(#119), so a high rerank score is no evidence.

**An excerpt that does not name the brand is never quoted.** For each quote 6a reports as
`excerpt_does_not_name_brand`, `not_in_linked_article` or `unmatched`:

1. Remove the quotation (the marks and the quoted words) from the working copy.
2. A paraphrase without quotation marks, still linked and attributed to the source ("Reuters
   reported that …"), may replace it **only after the owner confirms which company the passage is
   about**. Show the owner 6a's `--context` block for the quote (the article passage and where the
   brand is named); the owner decides from it, or from the source article. A brand named nearby is
   evidence, not proof: a CISO's general advice in an interview names the company and is still not
   the company's action. Record the owner's ruling per item in your report.
3. Otherwise drop the item's claim.

A quote the owner rules off-category or about another brand is removed the same way, even if 6a
passed it. Re-run 6a until it exits 0. **Exit 0 after a removal says nothing about the paraphrase
that replaced it**: the check cannot see paraphrases; the owner's confirmation is the check.

## Step 7: Stop, and print the post-PR checklist

Report: the pack path and `content_sha256`, the raw draft and working copy paths, the predecessor
(or none), each step's exit code, the claim-check outcome and the owner's per-quote rulings. In
back-issue mode stop here.

For an issue, print this checklist for the post PR (#314 does the first; nothing here performs it):

1. A feature branch from `main`, named per CONTRIBUTING.md with the post's issue number.
2. Move the working copy into `posts/YYYY-MM-DD-<slug>.md` with the frontmatter in
   `posts/README.md`; copy the `digest_*` fields from the **raw** draft's frontmatter.
3. Copy **this issue's** pack, `data/digest_packs/drafts/END.json`, to `data/digest_packs/END.json`
   (never a `main-*.json` file: that is the previous issue's pack).
4. OG card at `posts/images/<slug>/og-card.png` from its brief.
5. Humanizer pass as its own commit; set `humanizer_pass`.
6. **Re-run the quote check on the post** after the humanizer commit, and get exit 0:
   `uv run python scripts/digest_issue.py check --draft posts/<post>.md --pack data/digest_packs/END.json`.
   The humanizer pass and later edits can bring a failing quote back.
7. The owner checks every claim against the pack and sets `claims_verified` to that date.
8. `npm run format:check`, then open the PR.
9. Before merging, re-run `digest_issue.py predecessor --end END` against current `main`: two
   open post PRs would name the same predecessor, and the second to merge breaks the series check.
