# Decision Log

Decisions made during planning and execution of this project's epics. Each entry records the decision, alternatives considered, rationale, and date.

---

## D001: Value Hierarchy for AgentFluent Workflow Epic

**Date:** 2026-05-07
**Context:** Setting priorities for the agentfluent-workflow epic, which serves both engineering improvement and marketing goals.
**Decision:** Quality of improvement (1st) > marketing storytelling (2nd) > iteration velocity (3rd).
**Alternatives considered:**
- Speed-first: maximize sessions quickly to generate data. Rejected -- produces low-quality data and forced narratives.
- Marketing-first: optimize for publishable results. Rejected -- risks cherry-picking and artificial experiments.
**Rationale:** The user explicitly stated: "quality of improvement should be the most important goal to achieve" and "good stories to tell for marketing purposes should generally be prioritized over speed of delivery." Genuine improvements produce authentic stories; the reverse is not guaranteed.

---

## D002: Wait for AgentFluent v0.6 Before Baseline

**Date:** 2026-05-07
**Context:** AgentFluent v0.6 adds quality signals (`USER_CORRECTION`, `FILE_REWORK`, `REVIEWER_CAUGHT`) and date-range filtering (`--since`/`--until`). The baseline could be captured with v0.5 (current) or v0.6.
**Decision:** Wait for v0.6 to ship before locking the baseline so quality signals are available from the start.
**Alternatives considered:**
- Capture v0.5 baseline now, re-run after v0.6. Rejected -- creates two baselines, complicates the narrative, and the v0.5 baseline lacks the quality axis that makes the story compelling.
**Rationale:** v0.6 is expected to ship within days. The quality axis is the most interesting diagnostic dimension for the case study (architect agent usage shows up in quality signals, not just cost). A short wait produces a much stronger starting point.

---

## D003: Backlog Integration -- Existing Issues Stay Flat

**Date:** 2026-05-07
**Context:** The repo has 8 open issues (#1-#7, #12). The question is whether to retroactively label them under the new epic.
**Decision:** Option A + light C. Existing issues stay flat and unlabeled-by-epic. New epic creates only new issues. But Phase stories note which existing issues are natural candidates to tackle *during* a phase to produce two-for-one session data (e.g., implementing #5 LLM-as-judge during Phase 1 generates both engineering value and AgentFluent measurement data).
**Alternatives considered:**
- A (pure separation): New epic is fully independent. Simple but misses synergy.
- B (retroactive labeling): Relabel existing issues under the epic. Rejected -- changes their meaning and adds noise to the epic's scope.
- C (full integration): Make existing issues children of the epic. Rejected -- conflates two different scopes.
**Rationale:** The user agreed with "A + light C." This keeps the epic cleanly scoped while acknowledging that the best session data comes from real engineering work on existing issues.

---

## D004: Marketing Form Factor -- Case Study + Blog Posts in `social/`

**Date:** 2026-05-07
**Context:** Marketing artifacts need a home. Options ranged from README excerpts to standalone docs to blog posts.
**Decision:** Two parallel tracks starting from Phase 0:
- **Track B -- Case study:** `social/case-study-agentfluent.md`. Living document; each phase appends a section. Source of truth for marketing narrative.
- **Track C -- Blog posts:** `social/posts/YYYY-MM-DD-slug.md`. Each post drafted in this project, then transferred to the personal website's `_posts/` folder when ready to publish.
Both live in `social/` (gitignored). README excerpt (Track A) deferred -- derivable from case study later.
**Alternatives considered:**
- A only (README excerpt): Too limited for the depth of content.
- B only (case study): No publication path.
- C only (blog posts): No persistent narrative thread across phases.
- D (docs/ folder): Rejected by user -- `docs/` is git-tracked, marketing drafts should not be in version control.
**Rationale:** User specified: "doc file should be in a new folder named 'social' that is gitignored" and "the blog posts also go in the 'social' folder but the posts' ultimate purpose is being published on my personal website." The `social/` directory is already created and gitignored.

---

## D005: Revise `social/` Gitignore Policy -- Commit Case Study, Keep Baselines and Posts Local

**Date:** 2026-05-09
**Context:** D004 placed the case study, blog drafts, and baseline JSONs all in a fully gitignored `social/` directory. Architect reviews of #15-#18 (specifically the blocking concern raised on #16) flagged that the case study cannot be committed under that policy, which contradicts the dual-purpose theme: the case study is the canonical narrative artifact and should be version-controlled alongside the project. Independent security analysis on #15 confirmed that baseline JSONs should remain gitignored due to local file paths, tool arguments, and error messages in AgentFluent's output.
**Decision:** Replace the blanket `social/` gitignore with a negation-rule policy:
- `social/case-study-agentfluent.md` -> committed (canonical case study; tracked artifact)
- `social/posts/` -> gitignored (drafts published via the `github_pages` repo; no need for two committed copies)
- `social/baselines/` -> gitignored (security: JSON contains local file paths, tool args, error messages)

`.gitignore` updated to:
```
social/*
!social/case-study-agentfluent.md
```

**Alternatives considered:**
- Commit everything in `social/`. Rejected -- baseline JSONs leak local paths and tool args; the marginal credibility gain is not worth the security exposure.
- Keep blanket `social/` ignore. Rejected -- prevents the case study from being version-controlled, contradicts the dual-purpose theme of the epic, and creates a workflow problem for #16 (no diff to review).
- Selective explicit ignores (`social/posts/`, `social/baselines/`). Viable alternative; rejected for now in favor of the negation-rule allowlist (tighter by default). Can be revisited if more committable artifacts are added.

**Rationale:** The case study is the source-of-truth narrative artifact for the AgentFluent epic. Committing it makes the engineering and marketing tracks visibly connected in the repo, supporting the "every workflow improvement is also a data point" theme. Blog drafts are transient (their final home is the `github_pages` repo). Baseline JSONs have the highest information density per byte but also the highest local-path exposure -- the case study cites their numbers inline, making the JSONs reference data rather than canonical artifacts.

**Supersedes:** D004's "both live in `social/` (gitignored)" provision specifically. The rest of D004 (case study and blog post structure, voice, format, transfer path for posts) remains in effect.

---

## D006: `backup_db.sh` Failure Semantics -- `pipefail` Plus Reachable Failure Branches (#89)

**Date:** 2026-09-06
**Code references:** by symbol and quoted construct, per [D007](#d007-decision-records-cite-symbols-and-quoted-constructs-not-line-numbers). Where "before" is meant, it is the state at base commit `3bb8fbe`.

**Context:** PR 0 of the `silent-success` epic (#72). `scripts/backup_db.sh` opened with `set -e` and
no `pipefail`, so a `pg_dump` failure inside the `pg_dump ... | gzip > "$DAILY_PATH"` pipeline in
`create_backup()` was invisible -- a pipeline reports its last command's status, and `gzip` exits 0
on the partial stream, so a truncated archive was recorded as a good backup. The same shape in
`restore_backup()` (the pre-restore `pg_dump | gzip > "$PRE_RESTORE"` copy, and
`gunzip -c "$backup_file" | ... psql`) loaded a partial dump and reported
"Restore completed successfully!".

**The second half, and the mechanism stated correctly.** The `if [ $? -eq 0 ]` handlers in both
functions were unreachable -- but *not*, as three drafts of this entry claimed, because `set -e`
aborted first. That is only one of two routes, and it is not the one #89 is about:
- **`pg_dump` dies mid-stream** (the #89 case): the pipeline reports `gzip`'s 0, nothing aborts,
  `$?` **is** read, it **is** 0, and the *success* branch runs. Rotation runs. The truncated archive
  is reported by `list`/`status` as the latest backup.
- **`gzip` itself fails** (disk full): the pipeline is non-zero, and `set -e` aborts the *script*
  before `$?` can be read. (`create_backup` is called bare from the `case` dispatch, not in a
  tested context, so there is no enclosing construct for `set -e` to stop at.)

Either way the `else` -- including the `rm -f "$DAILY_PATH"` cleanup -- was dead code. Recording
both routes because stating only the abort teaches that `set -e` alone notices a mid-pipeline
death, which is the belief that produced #89 in the first place.

**Decision:**
1. `set -e` -> `set -eo pipefail` (AC1, all three pipelines).
2. Make the failure branches reachable by putting each pipeline in the `if` condition
   (`if <pipeline>; then ... else ... fi`), which exempts it from `set -e` while `pipefail` still
   reports the true status.
3. Wrap the pre-restore copy in `restore_backup()` the same way. **Rationale narrowed by the
   architect:** `pipefail` alone already aborts before the `DROP DATABASE`, so this does *not*
   protect against the destructive drop; its actual value is removing the partial
   `pre_restore_*.sql.gz` and emitting an operator-facing message.
4. Guard the `ls -lh ...*.sql.gz | awk` listing in `list_backups()` with `|| true` -- the only
   top-level pipeline `pipefail` would newly *abort*. Its enclosing guard tests `ls -A` (directory
   non-empty), not the `*.sql.gz` glob, so a directory of non-archive files would abort the listing.
5. Guard `BACKUP_SIZE=$(du -h "$DAILY_PATH" | cut -f1)` with `|| BACKUP_SIZE="unknown"`. See the
   audit below: of the sites `pipefail` changes, this is the dangerous one.
6. The AC3 restore test must assert the failure-guidance branch **ran**, not merely that the success
   line is absent -- otherwise it is satisfied by `pipefail` alone and the restructure is unguarded.

**Audit result (AC5) -- three sites change under `pipefail`, not one.**

`local var=$(cmd | cmd)` returns `local`'s own status, so the pipeline status never reaches
`set -e`. Every `local`-assigned command substitution -- the `ls | wc -l` sites in
`rotate_backups()`, and `ls | wc -l`, `du -sh | cut`, `ls -t | head -1`, `stat | cut`,
`psql | tr` in `show_status()` -- is unaffected. `list_backups()` holds no `local` assignment at
all: its `$(ls -A ...)` sits inside a `[ ... ]` test in an `if` condition, so it is safe by
`if`-exemption rather than by `local`, and its one pipeline is the `|| true` site above. (An
earlier draft of this entry listed `list_backups()` among the `local`-assigned functions. It is
not one.)

The three sites that **do** change (over and above the three pipelines this change deliberately
restructures):

0. **The `ls -lh ...*.sql.gz | awk` listing in `list_backups()`** -- the only *top-level* pipeline
   `pipefail` would newly abort. Guarded with `|| true` per decision 4 and covered by
   `tests/test_backup_db_script.py::test_list_backups_survives_a_failing_glob_under_pipefail`.
   Listed here for completeness: decision 4 already handles it, and an earlier draft of this
   heading counted only the two below.
1. **`BACKUP_SIZE=$(du -h "$DAILY_PATH" | cut -f1)` in `create_backup()`** -- the only plain
   (non-`local`) assignment whose right-hand side is a *pipeline*, so its status now propagates to
   `set -e`. (Other plain assignments exist, such as `TIMESTAMP=$(date ...)`; `pipefail` has
   nothing to reach in them.) An earlier draft called this
   "correct behaviour on a just-written file". It is not merely correct-and-boring: it aborts
   *inside* the success branch, after a good archive is on disk, so the result is the AC2 invariant
   inverted -- archive kept, non-zero exit, no success line, no rotation, and the `rm -f` in the
   `else` never reached. The *script* says nothing; `du`'s own stderr still reaches the operator,
   so "no error message at all" (an earlier draft) overstated it. Guarded per decision 5 and covered by
   `tests/test_backup_db_script.py::test_backup_survives_a_du_failure_after_the_archive_is_written`.
2. **`check_container()`'s `docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"`** --
   `pipefail` changes this pipeline's *status*, and there the status **is** the branch condition, so
   this is a change of *value*, not of abort behaviour. **Stated, not fixed here** -- see below.

**`check_container()` -- checked and stated, deferred to #93.** The first draft of this audit
recorded it as "exempt (`if !` condition)". `if !` exempts a command from a `set -e` *abort*; it
does not stop `pipefail` from changing the pipeline's status. Correct conclusion, wrong mechanism,
and the wrong mechanism is what kept it untested.

What the correction then found, and what it got wrong in turn, is recorded in #93 with the
measurements. In summary: the SIGPIPE inversion is **real but unreachable here**. The mechanism is a *race*,
not a size threshold: it fires whenever `docker ps` is still writing when `grep -q` matches and
stops reading. Exceeding the ~64 KiB pipe buffer is simply the reliable way to force that (measured:
running at 48,894 bytes, inverted at 108,894), but the acceptance-gate verifier inverted the same
construct with **two lines** of output by inserting a delay after the matching line. What makes it
unreachable here is not the byte count as such but that real `docker ps` emits its whole list --
measured at 30 bytes, two running containers -- in one buffered write and exits before `grep` can
close the pipe. 30/30 runs of the real construct reported RUNNING. A second draft claimed it "would have failed the
nightly cron backup on a healthy system"; it would not have. A third claimed that removing the pipe
was a *prerequisite* for reporting a Docker failure separately from an absent container; that is
false too -- `PIPESTATUS` exposes per-stage status and the `if !` condition keeps the function alive
to read it.

AC5 asks that the other pipelines be **checked and stated**. This one is checked, stated, measured
and filed. Rewriting it is a behaviour change no acceptance criterion here asks for, and the
attempt produced three successive wrong justifications and a new signal-collapse of its own -- so it
belongs in its own issue with its own tests, which is #93.

**Alternatives considered:**
- **`ERR` trap** for the failure branches -- rejected: needs `set -E` for function inheritance, and
  cannot scope the `rm -f` to the one file being written.
- **`PIPESTATUS` inspection** -- rejected *for `create_backup()`*, where the pipeline is bare and
  `set -e` aborts before it can be read. Note the scope of that rejection: it does **not** hold for
  a pipeline in an `if` condition, and applying it there was one of the errors above.
- **`|| { ...; }`** instead of `if ... then ... else ... fi` -- equivalent in effect, rejected on
  readability for a multi-statement success branch.
- **`pipefail` alone, leaving the `if [ $? -eq 0 ]` handlers in place** -- rejected, and this is the
  substantive alternative: it makes the failure *louder* without making the cleanup reachable, so a
  truncated archive still survives on disk and is still reported as the latest backup. It satisfies
  AC1 and leaves AC2 unmet.
- **Rewriting `check_container()` in this PR** -- rejected per the above; filed as #93.

**Rationale:** the two halves of the defect have different causes and need different fixes, and
fixing only the visible one is worse than it looks. `pipefail` addresses *detection* -- the script
can now see that `pg_dump` failed. Putting the pipeline in the `if` condition addresses
*reachability* -- the handler that cleans up after that failure can now run. Shipping only the first
converts "silently wrong" into "loudly wrong with the bad artifact still on disk", which still loses
data on the next restore.

**Conscious exclusions**, and they are excluded for different reasons -- an earlier draft gave both
the same one, which was false of the second:
- The `DROP DATABASE` / `CREATE DATABASE` / `CREATE EXTENSION` sequence in `restore_backup()` can
  leave the database dropped-but-not-recreated (#91). These are **not pipelines**, `pipefail` does
  not touch them, and `set -e` already aborts loudly -- genuinely outside AC1-AC5.
- `check_container()`'s signal collapse (#93). This one **is** a pipeline, and it **is** one of the
  three sites above whose behaviour `pipefail` changes. It is excluded not because AC5 fails to
  reach it but because AC5 asks that such sites be *checked and stated*, which is done above and in
  #93. Two things an earlier draft left unsaid: the hazard is one this change **introduces**, not
  one it inherits -- on `main` that pipeline runs under plain `set -e`, where its status cannot
  flip the branch -- and its *signal collapse* is **untested**. The happy path runs in every test
  in the file, via the fake `docker ps`; what has no test is the collapsed verdict, because a test
  asserting the correct verdict would fail against the code as it stands. That is exactly what #93 is for.

**Forward compatibility:** the `if <pipeline>; then ...` restructure gives #80 ("assert the output
is *good*") a home -- `gzip -t`, size and row-count checks compose into the `then` branch without
touching the failure path.

---

## D007: Decision Records Cite Symbols and Quoted Constructs, Not Line Numbers

**Date:** 2026-09-06
**Context:** D006 was written alongside the diff it describes, and its `file:line` citations were
stale before the entry landed -- they resolved against base `3bb8fbe` but not against the file
shipping in the same PR. Bare line numbers are the one citation form that rots *silently*: the
reference still points at a line, just the wrong one, so a reader is misdirected rather than
alerted. For a project whose current epic is about artifacts that lie about themselves, that failure
mode is the wrong one to keep.

**Decision:** in `.claude/specs/decisions.md` and `social/postmortems/`, cite code as follows.
1. **Symbol first** -- `check_container()`, "the `pg_dump | gzip` pipeline in `create_backup()`".
   Function names survive line moves and in-function edits.
2. **Quote the construct when precision matters** -- `set -e` without `pipefail`, `if [ $? -eq 0 ]`.
   A stale quote fails *loudly*: grep finds nothing and the reader knows it moved.
3. **Pin a line number to an immutable ref when one is genuinely needed** -- `path@<sha>:<line>` or a
   commit permalink, never a bare `:NN` that implicitly means "current".
4. **Label which side of a diff a reference describes.** A decision record straddles a change, so
   "before"/"after" is not inferable from the reference itself.

**Alternatives considered:**
- **Keep bare line numbers, refresh them on edit** -- rejected: nothing enforces the refresh, and
  the failure is silent, so this is exactly the unreachable-cleanup pattern in documentation form.
- **Drop code references entirely** -- rejected: the specificity is what makes these records usable.
- **SHA-permalink everything** -- rejected as the default: correct but heavy, and it makes an entry
  unreadable outside a browser. Reserved for point 3.

**Rationale:** prefer citation forms that fail loudly over forms that fail silently. This is the
same principle the code in D006 adopts -- a truncated backup should fail rather than be recorded as
good -- applied to the project's own documentation.

---

## D008: Drift Monitoring Reports an Indeterminate Verdict Instead of Health (#71)

**Date:** 2026-09-07
**Code references:** by symbol and quoted construct, per [D007](#d007-decision-records-cite-symbols-and-quoted-constructs-not-line-numbers). Where "before" is meant, it is the state at base commit `a9603ad`.

**Context:** Issue #71, order 1 of the `silent-success` epic (#72). The `drift_monitoring`
workflow failed on **223 of 232** scheduled runs since 2026-01-17 and on **219** of those
simultaneously logged `No action needed - all classifiers healthy` and exited 0 (re-counted from
`logs/agent/cron_drift_monitoring_*.log` on 2026-09-07; the issue's 221/230/217 were measured
2026-09-05). It produced a real verdict at least once, on 2026-01-19 (score 0.1315). The 2026-01-23 run
completed without a failure line but recorded `fp_drift_score: 0.0` -- the value both fabricating
paths emit -- and its stdout was never archived, so whether it measured anything is undetermined.

Four defects compound. **The current behaviour of each was reproduced at `a9603ad`; the
*historical* attribution was not, and one inherited claim was wrong** -- see the correction under
defect 1.

- `data/reference/fp_reference.parquet` (written 2026-01-17) carries 8 columns and no
  `novelty_score`, while `_evidently_drift_check` guards the novelty **stats** block on
  `current_data` alone and then reads `reference_data["novelty_score"]`. That asymmetry, not the
  staleness by itself, is the live raise site.

  **Correction (review round 1).** An earlier draft of this record, and of the changelog, said this
  raised "on every run from 2026-01-17". It cannot have: `novelty_score` was added to
  `classifier_predictions` on **2026-01-25** (commit `4c17395`). The earlier failures have other
  logged causes. The claim was inherited from #71's body and repeated as though verified -- which
  is the defect class this epic is about, committed in the record of fixing it.

  **Three** stats reads had the asymmetric shape, not one. `novelty_score` is merely the one that
  fired; a reference sharing only `brand_*` columns would have died on `reference_prob_mean` first.
  The first revision of this fix corrected `novelty_score` alone and asserted the other two were
  already symmetric.
- `monitor_drift.py` `main()` prints `Error running drift analysis: {e}` to **stdout** and returns
  1; `check_fp_drift` logs `result.stderr`, which is empty. Hence **220** log lines reading
  `FP drift check failed: ` with nothing after the colon; the 3 non-empty ones name causes
  (`Evidently not installed`, a missing `uv`) that never reached the analysis.
- `evaluate_drift_results` reads `context.get("fp_drift_detected", False)` and
  `generate_drift_report` reads `context.get("fp_healthy", not context.get("fp_drift_detected", False))`.
  With both keys absent -- a check that never ran -- the second is `not False`, i.e. **healthy**.
- `classifier_predictions` has never held an `ep` row, so the EP check finds nothing to compare.
  No comparison actually occurs: `check_drift` returns from its empty-frame branch *before*
  dispatching to either checker, so the `drift_detected=False` it reports is fabricated.

**The governing rule the architect named, adopted for the whole change:** *a fix for a
silent-success bug must not itself infer health from absence anywhere in its new code path.*
Every decision below is an application of it.

**Decision:**

1. **`DriftReport` gains a typed `indeterminate: bool` field**, set at `check_drift`'s empty-frame
   branch and `_evidently_drift_check`'s "No columns available" branch. **This overrides the plan's
   first draft**, which inferred indeterminacy from `"error" in report.details`. `details` is a
   free-form grab-bag also carrying `columns_checked`, `reference_size` and per-column p-values;
   deriving control flow from a key's presence in it is the same meaning-hidden-in-a-dict shape the
   epic removes, and #74/#76 **will** consume this signal programmatically across the run archive
   (778 YAMLs across the four scheduled workflows as of 2026-09-07; 1,234 files in total, the rest
   being test artifacts). Both issues are open and unimplemented at the time of writing.
   `drift_detected` is already a first-class field; "could the analysis produce a verdict" is
   equally load-bearing.
2. **A three-value exit-code contract** in a new `src/mlops/exit_codes.py`: `0` no drift, `1` drift
   detected, `2` indeterminate. Before, exit 1 meant *both* "drift detected" and "the analysis
   raised", and `ScriptResult.success` is `exit_code == 0`, so the workflow could not tell them
   apart and fell back to scraping stdout. The module exports its **own**
   `NON_RETRYABLE_EXIT_CODES`, rather than reusing `src/labeling/exit_codes.py`'s, so each contract
   stays self-describing. The two modules are not a DRY violation: they encode different domain
   contracts that merely share the integers 0/1/2.
3. **`HealthVerdict` (`healthy | degraded | unknown | skipped`) in a new `src/agent/health.py`, enum
   only.** Not a `WorkflowStatus` member -- #72 constraint 1 -- because a health verdict is not a
   lifecycle state and archives written with `status: unknown` would need migration. The
   exit-code-to-verdict mapping stays next to the drift workflow: #77/#78/#79 will have different
   exit-code semantics and must not be made to depend on drift's.
4. **A terminal step `fail_on_unknown_verdict`** raises when any verdict is not *explicitly*
   `healthy`/`degraded`/`skipped`, so `Workflow.run`'s existing `try/except` marks the workflow
   FAILED. Positioned last so `send_drift_alerts` and `generate_drift_report` run and
   `complete_step` first -- `_execute_step` calls `complete_step` only on the non-raising path, so a
   raise inside the report step would discard the report from the run archive that #75/#76 read.
   Testing `== "unknown"` alone was rejected: a handler returning a dict without its verdict key
   leaves the value `None` and would sail past, re-creating the bug at the last gate. Not
   `skip_on_dry_run`.
5. **EP is gated by config (`AGENT_EP_DRIFT_ENABLED`, default false), not by a data count.**
   EP-on-hold is a governance decision, not a data artifact: zero predictions is the symptom,
   "on hold per CLAUDE.md" is the cause, and the flag encodes the cause. A data check would
   re-enable monitoring the instant one stray `ep` row landed, then compare it against a
   nonexistent reference and emit low-value `unknown` alerts.
6. **A verdict with no evidence is not a verdict.** Exit 0 or 1 with no parseable, schema-valid
   JSON summary resolves to `unknown`, not `healthy`; required summary fields are read fail-loud
   rather than with `.get(default)`.

**Alternatives considered:**

- **Infer indeterminacy from `details["error"]`** -- rejected per (1); brittle, untyped, and
  invisible to the archive consumers in #74/#76. Matching on the error *string* was rejected as
  worse still.
- **Spell the health vocabulary locally in `drift_monitoring.py` and let #74 promote it** --
  rejected: "a term introduced in one workflow and not the others" is precisely the hazard this
  project's `ARCHITECT_TRIGGERS` names, and #71 exercises all four members, so the enum is not
  speculative.
- **Raise inside the check step, or inside `generate_drift_report`** -- rejected: the first
  starves AC2 of its alert and summary, the second discards the report from the archive.
- **Wait for #73 to supply the non-zero workflow status** -- rejected: #73 is ordered after #71,
  and a 231-day live incident should not wait on a foundation issue. The device is independent of
  `base.py`, survives #73, and is **a bridge for #74 to delete** once verdicts have a first-class
  escalation path. Recorded here so it does not linger as orphaned dead code.
- **Data-driven EP skip** -- rejected per (5). Note the rejection is not that "0 rows to skipped"
  is itself the epic's bug (the bug is 0 rows to *healthy*), but that it encodes the symptom
  instead of the cause and re-enables itself on noise.
- **Keep `_parse_drift_output` alongside the structured path** -- rejected: two sources for one
  metric, and its `elif "healthy" in line_lower` is a second home for the absence-is-benign
  defect.

**Amendment (review round 1): the guards had to land on BOTH code paths.** The decision as first
implemented set `indeterminate` only inside `_evidently_drift_check`. But `mlops_settings.
evidently_enabled` defaults to **false**, and `_setup_evidently` silently falls back to the legacy
path on `ImportError` -- and `_legacy_drift_check` ended with
`max(drift_scores) if drift_scores else 0.0`, so "nothing was comparable" became drift score 0.0,
then no drift, then exit 0, then healthy. That is #71's exact shape surviving on the path taken by
default, inside the change written to remove it. `_legacy_drift_check` now returns `indeterminate`
on an empty score set, and the Evidently path additionally guards the case where a snapshot yields
no readable `ValueDrift` metric at all.

**Amendment (review round 3, human-authorised after the round-2 cap).** Round 2 found the round-1
fix had itself introduced two defects, and left a third:
1. `print_summary_json` crashed on every successful run of the legacy path. `drift_detected =
   overall_drift > self.threshold` is a `numpy.bool_` when `overall_drift` came from scipy, and
   **`numpy.bool_` does not subclass `bool`** -- where `numpy.float64` does subclass `float`, which
   is why the score passed unnoticed -- so `json.dumps` refused it. `DriftReport.__post_init__` now
   coerces at construction, so no call site can reintroduce it.
2. The `jq` guard added for the CI summary used `.indeterminate // "missing"`, and `//` returns its
   RHS for `false` as well as `null`, making the "Healthy" branch unreachable. Now `has(...)`.
3. The Evidently guard keyed on `total_core == 0 and total_brand == 0`, so a reference sharing only
   `brand_*` columns reported HEALTHY with a fabricated `core_drift_score` of 0.0 while the legacy
   path called the same input indeterminate. It now keys on `total_core == 0`, and the two paths
   agree **on that input**. They are not equivalent in general: `_legacy_drift_check` scores only
   `probability` and `prediction`, so a reference whose sole shared core column is `novelty_score`
   is measurable on the Evidently path and indeterminate on the legacy one. The test covering the
   brand-only input had asserted only that it did not raise.

**Amendment (review round 4, human-authorised).** Round 3's re-check flagged one item it could not
settle by reading; settled by inspection, it was a live bug. Evidently returns `numpy.float64` for
a metric value, so `col_drift = p_value < p_value_threshold` is a `numpy.bool_` written raw into
`details` -- and `--output` dumps `details` into the JSON `.github/workflows/monitoring.yml` reads.
Reproduced: `TypeError` mid-write, exit 1 (read as "drift detected"), and a truncated 872-byte file
left behind, which is the #89 shape. `__post_init__` now coerces `details` recursively via
`_to_builtin`, so the guarantee its docstring states is the one the code delivers. Round 3 also
removed test coverage without saying so: widening the guard made the brand-only input early-return
above the stats block, leaving `reference_prob_mean` unguarded by any test. Restored with a
reference that keeps one comparable core column.

**Rationale:** the epic's thesis is that a missing signal must never collapse into "healthy". Every
decision above moves a signal from *inferred by absence* to *stated explicitly and typed*: the
indeterminate flag, the exit code, the verdict enum, the fail-loud field reads, and a terminal step
that treats an absent verdict exactly as it treats a failed one.

**Deferred, with rationale, rather than dropped -- each filed as its own issue so this record
resolves in both directions:**
- **[#94](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/issues/94)** --
  a minimum-sample-size floor. Exit 2 covers empty frames and absent columns, not "enough rows to
  compute, too few to mean anything".
- **[#95](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/issues/95)** --
  "all healthy" being vacuously true when every check is skipped. Note this is **implemented here**
  (`evaluate_drift_results` computes `bool(checked) and not drifted and not unknown`, pinned by
  `test_all_skipped_is_not_healthy`); what is deferred is generalising it beyond drift.
- **[#96](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/issues/96)** --
  a forgotten `AGENT_EP_DRIFT_ENABLED` leaving EP dark after it resumes.
- **[#97](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/issues/97)** --
  the reference window always contains the window it is compared against (7.6% overlap at 90 days),
  biasing every comparison toward "no drift".

**Amendment (review round 5, human-authorised — final round, architect-scoped).** Four rounds had
each found a new instance of the epic's own class inside the fix. Rather than open a fifth round on
the same footing, the architect was asked to rule on the remaining findings and to name the
*minimum* set that makes the change honest. Five landed, plus one the four earlier rounds had all
missed:

- **A missing reference dataset no longer answers itself.** `check_drift` used to split the current
  window in half on `FileNotFoundError` and compare the halves. Two halves of one window agree by
  construction, so the statistic always returned "no drift" -- `indeterminate=False`, a healthy
  verdict manufactured from the *absence* of a baseline, with nothing in `details` recording that
  there was no reference. Now indeterminate, with the expected path in `details`.
  `--create-reference` is the deliberate way to establish a baseline, which left the bootstrap
  nothing to justify it.

  **Correction (round-5 re-check).** The commit message for `7ec0850` and an earlier draft of this
  paragraph claimed this was verified live -- "`--classifier esg` exits 2 where it previously
  exited 0" -- and that it was reachable "on any fresh checkout". Both are false, and the
  re-checker established it by running the counterfactual I had not: with the split-half fallback
  restored, `esg` still exits 2, because it has **zero** predictions and stops at the pre-existing
  empty-frame guard. `classifier_predictions` holds 3,995 `fp` rows and nothing else, and
  `data/reference/fp_reference.parquet` is tracked, so a fresh checkout has an FP reference. The
  branch is **latent**: reachable for any classifier that has predictions and lacks a reference,
  which is none of them today and becomes EP the moment it resumes. The hole is real and worth
  closing; the evidence offered for it was not. Running the fixed code proves the outcome, never
  the attribution -- only the counterfactual does.
- **`drift_score` now matches the detection that reports it.** `drift_detected` reads
  `core_drifted > 0 or brand_drift_score > threshold`, but the report carried `core_drift_score`
  alone -- so brand-only drift emitted `drift_detected=True` with `drift_score=0.0` and the alert
  read "score 0.0 exceeds 0.15", contradicted by its own number. Now
  `max(core_drift_score, brand_drift_score)`, both components kept in `details`. The workflow's
  degraded log states the score rather than asserting it exceeds the threshold, because core drift
  is a *count* test and the two are only equivalent below `1/|core|`.
- **An unreadable Evidently metric is no longer counted as "no drift".** `p_value = value if
  isinstance(...) else 1.0` made an unreadable metric both non-drifting *and* a contributor to
  `total_core`, so the `total_core == 0` guard could not fire. Now skipped and recorded in
  `details["metrics_unreadable"]`. This is also what makes the comment above that guard true; the
  round-2 revision claimed the coverage while the coercion still defeated it.
- **`alerts_sent` now means delivered.** Both notification helpers return `dict[str, bool]` per
  channel; every channel could return False while the step recorded `alerts_sent: True`. The
  archive now carries `alerts_attempted` / `alerts_delivered` / `alerts_undelivered`. Not escalated
  to a workflow failure: an undelivered alert should not erase the finding it was about.
- **CI no longer calls exit 2 "drift".** `--verbose || echo "DRIFT_DETECTED=true"` reported every
  non-zero exit as drift and swallowed the status; replaced with a `case` on the real code.

**The finding four rounds missed, and why they missed it.** Every round audited how a *check*
collapses into healthy. None audited the **summary job**. In `.github/workflows/monitoring.yml`,
each `jq` returns an empty string on a truncated, empty or malformed report -- jq fails, stderr is
discarded, `$( )` captures nothing -- so every branch missed and control fell through the ladder to
the terminal `else`, printing "✅ Healthy" with a blank score. Round 2 had edited this exact block
(the `//`-vs-`has()` fix) and left the fallthrough. Reproduced with a truncated file before fixing,
and the fixed ladder re-run against six fixtures including a genuinely healthy one, so the guard
is not just "everything is unknown now". The agent side already refused this via `_validate_summary`;
the CI side never had the guard.

**Deferred from this round, each filed:**
[#99](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/issues/99) (the
unguarded `--output` write -- the *class* behind round 3's numpy *instance*),
[#100](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/issues/100)
(`_to_builtin` gaps and a test whose name overpromises),
[#101](https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier/issues/101)
(nothing consumes the new `CHECK_INDETERMINATE` output).

---

## D009: A Step Signals Failure With a Typed `StepFailure` Return, and One `_finalize()` Decides Workflow Status (#73)

**Date:** 2026-09-08
**Code references:** by symbol and quoted construct, per [D007](#d007-decision-records-cite-symbols-and-quoted-constructs-not-line-numbers).
Where "before" is meant, it is the state at base commit `2f30ab2`.

**Context:** `Workflow._execute_step()` marked a step FAILED only when its handler *raised*. A
handler that catches its own error and returns a dict is recorded COMPLETED, so `run()`'s
`all_completed` test passes and the run archives `status: completed, error: null`. The run archive
under `~/.esg-agent/history/` holds runs of that shape -- `status: completed`, `error: null`, a
`*_success: false` context key, and no step recorded FAILED -- concentrated in `drift_monitoring`,
with the remainder in `daily_labeling` and `website_export`.

**No counts are recorded here, and that is itself the decision.** Three successive drafts of this
entry quoted figures from that archive and all three were wrong -- once on arithmetic, once by
presenting instances `2f30ab2` had already closed as a live rate, and once by classifying test-written
archives as scheduled runs. The archive is not a stable corpus: the test suite writes into it, under
production workflow names as well as synthetic ones, so any figure is stale on the next test run.
The case for #73 is forward-looking rather than remedial in any event -- five stories are about to
bind to this contract, and the alternative is a fourth hand-rolled terminal raise -- so no decision
below rests on a count. **A claim that cannot be re-derived stably should not be written down**;
that generalises D007's preference for citation forms that fail loudly.

**Correction (made before merge).** This entry first read "Two workflows papered over this by
hand-rolling a terminal raising step; `drift_monitoring` and `model_training` did not." That is
false. There are **three** -- `website_export.send_error_notification`,
`daily_labeling.send_notification` (narrower: it fires only when every notification channel failed,
so it is silent about whether labeling worked), and `drift_monitoring.fail_on_unknown_verdict`,
added by #71 in `2f30ab2`, the commit this branch is based on. Only `model_training` has none. The
sentence was inherited verbatim from #73's issue body, written 2026-09-05 before #71 landed, and
repeated without being re-checked against the tree -- the same defect D008 already recorded a
correction for, one entry earlier, and the third consecutive instance of correct code shipped with
a false claim attached.

Epic #72 deferred the representation (its question 3) to this gate. #73 is the foundation five
stories bind to.

**Decision (architect-reviewed 2026-09-08, verdict "proceed with changes"):**

1. **A typed sentinel, not a reserved key.** A handler returns `StepFailure(error, context)` --
   a dataclass beside `StepDefinition` -- and `_execute_step()` inspects it with `isinstance`
   *before* the `complete_step()` path, returning early. `StepDefinition.handler`'s annotation is
   widened to admit it.
2. **`error` is always on the step; `context` is recorded in both places.** `fail_step()` grows an
   optional `result` parameter, and `_execute_step` passes `StepFailure.context` to it as well as
   merging it into the workflow context. *Amended after code review:* the entry first ruled that a
   failed step's `result` stays `None`. The reason for reversing that is per-step attribution --
   `WorkflowState.context` is a flat, clobbering namespace (`website_export` has three steps writing
   `"error"` alone), so under the original rule a migration from failure-dicts to `StepFailure` would
   have silently dropped detail that #76's archive audit reads. A step that fails by *raising* has no
   payload and keeps `result is None`. `StepFailure.context` still fully replaces the dict return and
   must carry every key downstream steps read.
3. **Continue, not halt.** A `StepFailure` does not stop the loop. A failure-dict return does not
   stop it today, and `website_export`'s `send_error_notification()` -- a terminal step -- aggregates
   prior-step context and requires the earlier steps to have run. Guarding on context flags is a
   requirement on downstream steps, not a property they already have: `model_training`'s
   `check_data_quality()` guards on `export_success`, but `promote_model()` and
   `trigger_deployment()` guard only on their own empty input lists, and `compare_models()` guards on
   nothing. A `halt` field is purely additive and is deferred until a step must suppress a
   *downstream side-effect* -- #79 does not need it, given point 6.
4. **One `_finalize()`, called from `run()`, `resume()` and both `except` branches.** `resume()` has
   no `else` after its `all_completed` test, so a resumed run carrying a failed step is left RUNNING
   and *never archived* -- `_archive_workflow()` fires only from
   `complete_workflow()`/`fail_workflow()`. Note the scope of that gap: `resume()` does have an
   `except` branch that fails and archives, so before `StepFailure` no reachable input produced a
   FAILED step without an exception routing through it. The defect was **latent, not live**, and the
   looser phrasing "no failure branch at all" -- which appeared in the first draft of the changelog,
   the docstring and a test -- was false. The obvious fix is to mirror `run()`'s finalization into
   `resume()`; that was rejected. **Two parallel implementations that drift is this epic's own
   defect class**, and this repository already has an instance of it: one workflow got a correct
   hand-rolled terminal raise, another got a narrower lookalike that only fires when every
   notification channel fails.
5. **`WorkflowState.error` echoes the real step errors**, bounded -- each failed step contributes
   its name plus a truncated prefix; the untruncated text stays in `step.error`. The prior
   `"Not all steps completed"` survives as the fallback. An exception with an empty `str()` is
   described by its type name rather than recorded as an empty string.
6. **A FAILED step beats a pause** (added after code review). `_finalize()` takes its PAUSED
   early-return only when no step has failed. Without this qualifier a `StepFailure` followed by any
   pausing step -- `model_training`'s `notify_and_pause()` pauses unconditionally, immediately after
   the step #79 migrates -- archived nowhere, reported `paused` with `error` None, and exited 0.
   That is this epic's defect class reintroduced by the fix for it. The cost is that such a run can
   no longer be resumed; that is intended, since a step marking itself FAILED asserts the run failed,
   and a step wanting the run to survive should return a normal dict with a warning flag. #79 owns
   the follow-on: `notify_and_pause()` needs a guard so it does not email "action required" for a
   run that has already failed.
7. **The finalizer must never be the thing that leaves a run unfinalized** (added after code
   review). `_finalize()`/`_failure_summary()` read step state with `.get()`, not indexing. `resume()`
   loads state persisted by an earlier process, so a step added to the class since that run started
   has no record; indexing raised `KeyError` from inside `_finalize()` -- including from the `except`
   handler that calls it -- so the exception escaped `run()`/`resume()` entirely and left the run
   RUNNING and unarchived. On `2f30ab2` the same input ended FAILED and archived, so the unification
   had made that case strictly worse.

**Alternatives considered:**
- **A reserved dict key** (`{"__step_failed__": True}`) -- rejected: silently absorbed by handlers
  that build their dict dynamically, and it leaks a meaningless key into the archived context.
- **Require every handler to return an explicit status** -- rejected: a breaking migration across
  roughly thirty handlers in four workflows, which blocks every story that depends on this one.
- **Keep exceptions as the only channel** -- rejected by the issue, and concretely incompatible with
  the aggregate-then-notify shape, which needs later steps to run.
- **Mirror the finalization into `resume()`** -- rejected per point 4.

**Explicitly not decided here:** no member is added to `WorkflowStatus`. #72's constraint 1 as
written binds #71 and #74; extending it to #73 is this entry's own reading, and nothing here needs
the member. `unknown`/`check_failed` is a *health verdict* and remains #74's.

The three hand-rolled terminal raises are not migrated in #73 -- AC4 asks only that they *can* be,
all three are terminal so re-expression is behaviourally identical, and migrating
`send_error_notification()` alone cascades into nine `pytest.raises(WorkflowError)` assertions across
`tests/test_agent_workflows.py` and `tests/test_integration_extended.py`. That is #74/#77/#78's work,
and #78 is to be sized for it. **What #73 therefore does not establish:** the AC4 tests exercise the
real base runner through *hand-written* handlers in the shape of those steps. They demonstrate that
the mechanism supports the shape; they do not observe the real functions, and nothing in #73 would
fail if one of them turned out to be unmigratable.

**Rationale:** the epic's thesis is that a missing or ignored signal must never read as success. The
same principle applied to the base runner means a step must be able to *say* it failed without
throwing, and exactly one piece of code may turn step outcomes into a workflow verdict -- because a
second copy of that logic is the next silent divergence.

## D010: The Health Verdict Becomes a Shared Contract With Its Escalation Gate in the Base Runner (#74)

**Date:** 2026-09-09
**Code references:** by symbol and quoted construct, per [D007](#d007-decision-records-cite-symbols-and-quoted-constructs-not-line-numbers). Where "before" is meant, it is the state at base commit `0c94ff9`.

**Context:** Issue #74, order 3 of the `silent-success` epic (#72). [D008](#d008-drift-monitoring-reports-an-indeterminate-verdict-instead-of-health-71) landed `HealthVerdict` in `src/agent/health.py` and wired it into `drift_monitoring` only; [D009](#d009-a-step-signals-failure-with-a-typed-stepfailure-return-and-one-_finalize-decides-workflow-status-73) landed the `StepFailure` return contract and one shared `_finalize()`.

The vocabulary is shared in name and drift-only in fact: `health.py` is imported by `drift_monitoring` and its test, and by nothing else. `drift_monitoring.fail_on_unknown_verdict` says so in its own docstring -- "This is a bridge. Once #74 gives verdicts a first-class escalation path in the base runner, it should be deleted rather than left as dead code (D008)." So #74's deliverable was specified by D008 and deliberately left undone; this record settles how it lands.

**Decision:**

1. **`health.py` gains three subject-agnostic operations and stays an import leaf.** `verdict_of` (context key -> verdict, coercing absent/`None`/unrecognised to `UNKNOWN`), `summarize` (the non-vacuous aggregation), and `unresolved` (the not-explicitly-good test). **This revises D008.3's "enum only" wording, and the revision is deliberate:** the invariant D008.3 protected was that the *exit-code-to-verdict mapping* stays per-workflow so #77/#78/#79 do not inherit drift's semantics. That is preserved -- `_VERDICT_BY_EXIT_CODE` stays in `drift_monitoring`. What moves is only what carries no subject identity. `summarize` must not bake in drift's output keys (`any_drift_detected`, `classifiers_with_drift`) or the `fp`/`ep` identity.

2. **The terminal escalation gate lives in `base.py`, not `health.py`.** `health.py` importing `workflows.base` creates a cycle **today** -- this was verified on the counterfactual tree rather than reasoned about, and an earlier draft of this record wrongly called it latent until #77. `workflows/__init__` eagerly imports every workflow module and `drift_monitoring` already imports `health`, so the existing adopter alone closes the loop: `import src.agent.health` fails with `ImportError: cannot import name 'HealthVerdict' from partially initialized module`. No second adopter is required. `base -> health` is acyclic in every import order because `health` has no outgoing edges into the package. `base.py` already owns `StepDefinition`/`StepFailure`, so the factory builds its return types locally and reaches sideways to a leaf for the vocabulary. An import-order regression test locks the direction.

3. **The gate returns `StepFailure` rather than raising, making it the first production adopter of D009's contract.** Both paths reach FAILED through `_finalize`; `StepFailure` additionally carries the payload into `step.result`, which is per-step attribution #75/#76 will want, and drops a traceback that describes nothing. `WorkflowState.error` does not structurally move -- `_failure_summary` wraps step errors as `"Step '<name>' failed: <error>"` on both paths. Two conditions: the `StepFailure.error` wording stays equivalent to the current `RuntimeError` message, and **the registered step name `fail_on_unknown_verdict` is kept even though the handler becomes the shared factory** -- renaming the step is the one change that would actually move an archive key #75/#76 may match on, and it must not be coupled to this refactor.

4. **A summary stored in `context` must be primitives -- a `TypedDict`, never a dataclass or `NamedTuple`.** This is the sharpest edge in the change and its failure mode is silent. `StateManager` writes with `yaml.dump` but reads with `yaml.safe_load`; a dataclass serializes on write and then fails to load, landing in the bare `except` in `StateManager._load` **that resets all workflow state to `{}`**. `HealthVerdict`'s own docstring already documents this hazard for enum members; the same asymmetry governs any richer object. A `TypedDict` is a real dict at runtime, so wave-3 still gets a typed contract to bind to. The test for this is a real `StateManager` save-then-load round trip. **A correction to an earlier draft of this record:** it justified that choice by claiming a `yaml.safe_dump` assertion would pass on the object that breaks. Measured, it does not -- `safe_dump` raises `RepresenterError` on a dataclass, a `NamedTuple` and an enum member, so it would have caught all three. The real argument for the round trip is narrower and is about fidelity, not detection: `safe_dump` is not the function production runs, so an assertion on it tests a path the agent never takes, and it does miss the one case that matters least here -- a bare `tuple`, which `safe_dump` accepts and `yaml.dump` writes as `!!python/tuple`.

5. **The gate threads per-check reasons rather than only naming which checks are unresolved.** The current drift gate builds its message from the `<subject>_error` context convention; a factory signature carrying only verdict keys would silently thin the detail the archive records. The factory therefore takes subjects plus key templates (`verdict_key`, `reason_key`), so drift reproduces its present message exactly and the reasons also ride in `StepFailure.context`.

6. **The contract is documented as a shared contract, enumerating the four canonical *string* values** (`healthy`/`degraded`/`unknown`/`skipped`), not only the Python enum, beside the existing Step Failure Contract in `docs/AGENT.md` -- and stating the mapping-stays-per-workflow rule. Publishing the strings is what keeps #93's shell-side "could not check" from becoming a fourth spelling of `unknown`.

7. **#95's non-vacuity invariant is implemented here; #95 is NOT closed.** `summarize` computes "at least one check ran and every check that ran passed", never "no failures found". This is refactor-preservation, not scope leakage: the invariant already ships in `evaluate_drift_results`, so a vacuous `all()` in the shared helper would **regress** it -- #74 shipping the defect it exists to prevent. #95 is narrowed to generalizing the rule into wave-3 run-level reporting, recorded here so the two do not double-implement.

**Correction and extension (code review, round 2).** Two review rounds found no defect in
behaviour and a cluster in what the change asserted about itself; the architect was consulted again
on the three with a design component. Three rulings, all applied:

8. **`summarize`/`unresolved` normalize their input; they no longer identity-compare it.** This was
   the blocking one, and it is a design defect rather than a prose defect. Verdicts are stored as
   `.value` strings by the rule in 4, so the natural call -- read verdicts out of a context, hand
   them to `summarize` -- passed strings, which matched no `is` branch: every subject counted as
   *checked* and `summarize({"fp": "healthy", "ep": "skipped"})` returned `all_checked_healthy:
   True` with the skipped check counted as a pass. The epic's own defect, reachable through the API
   written to prevent it, with four adopters about to bind to it. The fix is one shared normalizer,
   `as_verdict`, holding the coerce-unrecognised-to-`UNKNOWN` rule that `verdict_of` already owned;
   `verdict_of`, `summarize` and `unresolved` all route through it. **Equality was rejected** as the
   fix: `HealthVerdict` is a `str, Enum`, so `==` would classify recognised strings but leave an
   unrecognised one matching no branch, landing in `checked`, and reading healthy -- trading a known
   failure for a quieter one. **Raising was rejected** because `verdict_of` does not raise on the
   same input, and because an exception leaves a workflow by a path a reporting step's own error
   handling can swallow, bypassing the gate; `UNKNOWN` is the designed route for "we cannot tell".
9. **The gate's payload is a `TypedDict` (`UnresolvedVerdictReport`), not a prose promise.** Same
   reasoning as `HealthSummary` in 4, applied for consistency. An earlier docstring described its
   three fields as "a `str` or a `bool`", which two of them are not -- prose in a Returns block is
   the form that drifted, so the shape moves into a type. The runtime guarantee stays where it was,
   as `str()` coercion at the boundary; a per-call round-trip assertion was rejected as
   belt-and-suspenders over a payload built from parts already coerced. The bytes-like hole in the
   bare-`str` guard is closed in the same place.
10. **A load-bearing rationale gets one live home, chosen by who must act on it.** The justification
   for testing a real save-then-load round trip is a justification for a *test's shape*, so it lives
   in that test's docstring -- the only site where someone deciding to "simplify" the test needs the
   reason. `decisions.md` and the changelog are dated snapshots that carry the argument as of their
   date and are never edited to stay in sync; `docs/AGENT.md` carries the *rule*, not the test
   design. This is the rule that was missing when the same claim, restated in three places, was
   corrected in two of them.

**Round 4 (review), amending 8 and 9 above.** Round 3 confirmed the normalizer works and found
three claims stated more strongly than the code supported. Each was made true in code rather than
reworded.

- **`as_verdict` does not raise.** It was falsifiable at its own log line: `repr()` is not total.
  The `except` is now broad and the repr bounded and guarded, so a value that cannot be read comes
  back as `UNKNOWN`.
- **Both gate paths return the whole `UnresolvedVerdictReport`.** The success path returned one of
  three keys, so the type did not describe the path it annotated. The handler's declared return is
  `dict[str, Any] | StepFailure`, matching `StepDefinition.handler`; the `TypedDict` constructs and
  documents the shape. Annotating the callable as the `TypedDict` instead produced a new mypy error
  at the factory's only call site, because a `TypedDict` is not assignable to `dict[str, Any]`. With
  the current form the branch is mypy-neutral: 463 errors on `main`, 463 on the branch.
- **`result_key` is removed.** With a non-default value neither path could satisfy the type, and no
  caller passed one.
- **Subjects are validated as `str` rather than coerced**, narrowing 9's "coercion at the boundary"
  to reasons only. A subject comes from the workflow author, so a wrong one is refused at import; a
  reason is whatever was in the context at runtime, which the gate cannot refuse and so coerces.

**A note on this record's own reliability, which is the finding of the review.** Five consecutive
commits on this change each shipped a new false claim while correcting an earlier one. The last
round of fixes therefore deleted rationale prose rather than rewriting it, and kept only claims a
test pins. Read the docstrings in `health.py` and `base.py` as descriptions of
what the code does; read this record as a dated snapshot of why, not as a maintained document.

**Status:** implemented and shipped in the same commit as this record (#74 / PR #108). The decisions above were taken at the plan gate, before implementation; the corrections marked in 2 and 4 were made during code review, when the claims were measured rather than reasoned about.

---

## D011: `check_container()` Distinguishes "Could Not Check" From "Not Running", and Names It `unknown` (#93)

**Date:** 2026-09-11
**Code references:** by symbol and quoted construct, per D007. Where "before" is meant, it is
the state at base commit `a8ca32c`.
**Context:** order 4 of epic #72. `check_container()` in `scripts/backup_db.sh` reported
`"Container '$CONTAINER_NAME' is not running"` plus the remediation
`docker compose up -d postgres` for four distinct states — daemon down, caller not in the `docker`
group, `docker` absent from `PATH`, and the container genuinely stopped — and the remediation is
correct in only the last. D006 recorded this same construct, the
`docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"` pipeline, as **"Stated, not fixed
here … deferred to #93"**, noted that `pipefail` made its SIGPIPE status inversion reachable in
principle (a hazard #89 *introduced*, not inherited), and recorded the signal collapse as untested
"because a test asserting the correct verdict would fail against the code as it stands."

A plan-time falsifier run against the working tree narrowed the warrant and is recorded because it
contradicts this issue's own framing: the backup cron job is **not installed**,
`run_backup_status()` in `src/agent/runner.py` has **no caller**, `docker` resolves under cron's
default `PATH` on this host, and the invoking user **is** in the `docker` group. So the issue's
claim that "the agent's only backup health signal cannot distinguish could-not-check from
checked-and-down" is true of the code and **dormant in this deployment**. What is live: an operator
runs these subcommands by hand, D006's deferred hazard is still open, and the failure branch had no
test at all.

**Decisions** (taken at the plan gate, before implementation; architect consulted on four forks):

1. **Capture the query; do not pipe it.** `check_container()` becomes
   `listing=$(docker ps --format '{{.Names}}' 2>&1) || status=$?`. Only the non-pipeline form can
   surface docker's own stderr, which the first acceptance criterion requires — mid-pipeline stderr
   needs a temp file or process substitution. Removing the pipe also retires D006's deferred SIGPIPE
   inversion rather than carrying it forward. **Rejected:** keeping the pipeline and reading
   `PIPESTATUS`, which preserves the smaller diff and cannot satisfy that criterion.

2. **`$?` is captured with `|| status=$?`, never inside an `if ! …; then` body.** The plan's first
   draft read `$?` in the failure branch of `if ! listing=$(…); then`, where it is the status of the
   **negation** — always `0` — so the message would have reported `exit 0` for every genuine
   failure. Measured before implementation. This is the epic's own defect class appearing inside its
   repair, and it is invisible to a test that asserts only that the branch was taken, so a test
   asserts the **reported exit number** specifically. Note the asymmetry that makes this easy to get
   wrong in the other direction: `local status=$?` is *correct* (the right-hand side expands before
   `local` runs) while `local status; status=$?` is broken (`local` succeeds and resets `$?`) — the
   inverse of the `local var=$(cmd)` hazard #90 is about. The two cases need opposite shapes.

3. **Whole-line matching uses `[[ ]]` with the substring quoted**, as
   `[[ $'\n'"$listing"$'\n' != *$'\n'"$CONTAINER_NAME"$'\n'* ]]`. `CONTAINER_NAME` is
   operator-supplied, so three hazards were measured against a listing holding the real container
   plus one other: the **before** form `grep -q "^${CONTAINER_NAME}$"` matches `esgxnews_db` for
   `CONTAINER_NAME=esg.news_db` (regex); `grep -qxF --` is immune to that but **matches** when the
   pattern itself holds a newline, since `-F` reads it as alternative patterns; and an **unquoted**
   substring in either `[[ ]]` or `case` matches `*` as a glob. Quoted, `[[ ]]` and `case` are
   immune to the regex and glob hazards, and **narrower rather than immune** on the newline one:
   a name whose lines appear *adjacently* in the listing still matches, where `grep -F` matches on
   any single line. Unreachable through Docker, whose names cannot contain a newline.
   `[[ ]]` was taken over `case` for readability and over `grep -qxF` because
   it spawns no subprocess — which matters on an error path that may have lost `grep` along with
   `docker`. **Recorded because both the plan and the architect got the mechanism wrong in opposite
   directions and measurement settled it:** the plan held `case` immune without saying why, the
   architect held `case` unsafe because a `case` pattern is glob-interpreted, and the actual
   discriminator is **whether the substring is quoted**, not which construct is used.

4. **A fresh exit code for the absent container; `1` stays generic.** `EXIT_CANNOT_CHECK=2` and
   `EXIT_CONTAINER_ABSENT=3`, with the whole space and its retryability documented in the script
   header. The first draft numbered the absent container `1`, which this script already exits with
   from `restore_backup()` (no file given, file not found, restore failed), from `create_backup()`'s
   failure return, from the pre-restore abort, and from the unknown-command default. Mapping any of
   those onto "container absent" would be a **new** signal collapse created by the contract written
   to remove one. Free to change now because nothing reads this script's exit code.
   **Rejected:** a third code separating daemon-down from permission-denied — docker exits `1` for
   both, so distinguishing them would require the script to attribute a cause it has not
   established, which the second acceptance criterion forbids and which is what PR #92 was rejected
   for. Operator-facing distinguishability is served by printing docker's verbatim text.

5. **The state is `unknown`, not `degraded`.** The first draft wrote "`status` degrades". Per the
   Health Verdict Contract in `docs/AGENT.md` that #74 published, `degraded` means "the check ran
   and found a real problem" and does **not** fail a run, while `unknown` means "produced no
   verdict" and **does**. A failed Docker query is `unknown`. `degraded` here would not be a fourth
   spelling of `unknown` but a **collision with a different published term** — in the one iteration
   whose architect trigger is the vocabulary itself. This also resolves why a read-only command may
   report partial results and still exit non-zero: `unknown` fails the run by design, and
   `ScriptResult.success` is `exit_code == 0`, so exiting `0` would make "Docker unreachable"
   indistinguishable from a clean status to the only consumer that would ever read it.

6. **`status` reports what it could determine and covers *both* of its Docker calls.**
   Before this change, `show_status()` called `check_container` after every on-disk fact was
   printed, gating only the database-size line, and then made a second unguarded call:
   `local db_size=$(docker exec … psql … 2>/dev/null | tr -d ' ')`. That is the `local var=$(cmd)`
   hazard — `local`'s status is returned, `pipefail` cannot reach it — with psql's reason discarded,
   so a container that is up while Postgres refuses connections prints an empty size and **exits
   `0`**. Fixing only the `docker ps` path would satisfy the seventh acceptance criterion's letter
   and invert its point, so both are covered. `backup` and `restore` keep exiting through a fatal
   wrapper, since both mutate and neither can proceed without the container.

7. **The shell side ships alone, and the Python mapping is recorded as UNOWNED.** `src/agent/health.py`
   keeps each check's signals-to-verdict mapping beside that check (D008, D010), and there is no
   backup workflow to host one, so this change adds no Python and imports nothing;
   `docs/AGENT.md` already sanctions a non-Python consumer binding to the four published spellings.
   The plan asserted three times that #80 would give `run_backup_status()` a caller and inherit the
   exit-2-to-`unknown` mapping. **That is unsupported:** #80 is scoped to the `backup` subcommand's
   artifact and to `collect_news.py`, and mentions neither `status` nor `run_backup_status`; #75 and
   #76 read the run archive rather than this script's exit codes. So no open issue owns that
   mapping. It is recorded as unowned rather than attributed, and the sequencing argument for
   landing the contract early shrinks to one future retrofit site rather than three.

**Conscious exclusions**, each for its own reason:
- `show_status()`'s early `return` when the backup directory is absent — a
  reported-success-having-checked-nothing path in its own right, but about the *backup artifact*
  rather than the container check; left for #76/#80.
- The `DROP DATABASE` / `CREATE DATABASE` sequence in `restore_backup()` (#91) — adjacent to the
  edited code, not a pipeline, and already aborting loudly.
- `log_info`/`log_warn`/`log_error` emit ANSI colour unconditionally, tty or not, so this text will
  carry escape sequences verbatim into the first email or webhook that quotes it. Pre-existing.
- `2>&1` folds docker's stderr into the captured listing on the **success** path too, so a docker
  warning that previously reached the operator now goes into a variable unread. Whole-line matching
  means it cannot cause a false positive, so this is observability rather than correctness;
  separating the streams needs a temp file and a trap and was judged not worth it.

**Rationale:** the epic's thesis is that distinct signals must not collapse into one verdict, and
this entry records three separate ways that same collapse tried to reappear inside the fix for it —
a status number that always read `0`, an exit code shared with every unrelated failure, and a
verdict word that already meant something else. Each was caught by measuring or by reading the
published contract, not by reasoning about the code.

**Status:** decided at the plan gate; implementation follows in the same PR as this record.

### D011 amendment (2026-09-11) — what code review changed

Parallel finders over the implementation returned defects the plan did not anticipate, all of them
the same shape as the ones the plan record above already catalogues: a value the script had not
established, presented as a fact.

1. **The `2>&1` capture in `show_status()` corrupted the value it renders.** Folding stderr into the
   captured size means a server `NOTICE`, a psql startup warning, or a docker-shim banner on an
   otherwise **successful** query is welded onto the number and printed as the database size, on
   exit `0`. Two finders reproduced it independently. The non-emptiness guard could not catch it, so
   the size is now validated by **shape** — digits then a `pg_size_pretty` unit and nothing else.
   The accepted cost is stated in the code: a benign warning now costs the value rather than
   corrupting it, which is the safe direction.
2. **The stub wrote psql's error to stdout, so the `2>&1` it was supposed to exercise was
   unguarded** — reverting that redirection to `2>/dev/null` left the suite green. Real psql writes
   errors and notices to stderr and the stub now does too. This is why (1) survived authoring and
   the first mutation pass: the fixture disagreed with the thing it stood in for.
3. **`status` propagates `3` for a confirmed-absent container, and nothing pinned it.** Flattening
   that to `EXIT_CANNOT_CHECK` left the suite green, so the 2-vs-3 distinction — the point of the
   issue — was unpinned on the one path that reports rather than aborts. All three finders flagged
   it, and `docs/DATABASE.md` and the CHANGELOG had both documented `status` as always exiting `2`.

Two further corrections worth recording because they are the epic's rule turned back on this change:

- **The `3` branch discarded the listing it already held**, and offered an unhedged
  `docker compose up -d postgres`. "Not in the running list" is equally what a misconfigured
  `CONTAINER_NAME` or a different compose prefix looks like — states where starting the container
  changes nothing and the operator loops. It now prints the listing and hedges the hint.
- **AC2 was not actually enforced.** The test asserted the absence of one specific forbidden
  string, so inserting any *other* guess at the cause passed. The `backup` path reaches no
  `log_info` before the check, so the guard is now the absence of **any** `[INFO]` line — a
  property rather than a blocklist.

**On the prose, and this is the part worth carrying forward.** Behaviour findings were few; claim
findings were many, and the ratio matches #74 exactly. Corrected in the shipped surfaces: that
docker's message "went into the pipe and was discarded" (only its *stdout* did — the error text
reached stderr unredirected, so the real defect is the verdict, the remediation, and the message
being unlabelled and unattributable); that "all three" failure states exit `1` from docker (two do;
a missing binary is the shell's `127`); that every new test asserts the message (two assert only the
exit code, legitimately, because 2-vs-3 now distinguishes them); that `[[ ]]` is immune to all three
matching hazards (narrower, not immune, on the newline axis); that #80 would inherit the Python
mapping (it owns neither `status` nor `run_backup_status`); and `status` "degrades", the word
decision 5 above had already rejected, which survived in the CHANGELOG alone.

Rather than correct each a second time, the rationale prose in the script, the CHANGELOG entry and
the exit-code documentation were **cut back** to claims the code and its named tests carry. That is
the remedy #73 and #74 both arrived at, applied on the first round here instead of the fifth.

### D011 amendment 2 (2026-09-11) — round 3, human-authorised after the review cap

The fresh re-check of the fixes above came back dirty, which spends the code-review gate's two
rounds, so this round exists because the human directed it rather than because the loop chose it.
Its finding is the one worth keeping:

**The guard added to close the welded-warning hole was itself only half-guarded, and the reason is
the fixture, not the guard.** The stub emitted psql's stderr *before* its stdout — the only order
that hides a trailing weld — so dropping the shape check's `$` anchor, or relaxing its unit list,
left the suite green while `status` rendered `214MBWARNING:terminalisnotfullyfunctional` on exit 0.
Stream order is now a stub parameter, and a trailing-weld row pins the anchor. A second row with an
*unpunctuated* tail was needed to pin the unit list separately: punctuation is rejected by any shape
check at all, so a realistic warning containing a colon exercises the anchor and says nothing about
the units.

The unit list is now pinned positively as well, by a control parametrized over every value
`pg_size_pretty` emits — measured off a live PostgreSQL 16.11 rather than recalled, which is how the
omission of `PB` was found in the first place. Dropping any unit now reddens a row. That matters in
the opposite direction from everything else here: a unit missing from the list makes the guard
reject a legitimate size, so `status` would report "could not be determined" forever for a database
of that magnitude — a false negative manufactured by a guard written to prevent a false positive.

**The through-line of this iteration, and it is not the claim count.** Both of its genuinely
dangerous defects came from a **fixture that disagreed with the thing it stood in for**: first a
stub writing psql's error to stdout where real psql writes stderr, which left the `2>&1` capture
unexercised; then a stub fixing the order of those two streams, which left half the shape guard
unexercised. Neither is visible to a mutation pass — a mutant lives or dies by what the fixture
happens to exercise, so **fixture fidelity bounds the gate's reach**, and a clean mutation result
says nothing about the cases the fixture cannot express. That is a sharper and more general lesson
than the claim-authoring one #73 and #74 arrived at, and it is not the same lesson.

This round also corrected the exit-code table assertion, which a whole-file substring search
satisfied via an unrelated environment-variable row, and removed several sentences broader than the
code beneath them.

### D011 amendment 3 (2026-09-11) — the claim class is deleted, not corrected again

Human-authorised. The fresh check of amendment 2's round found **no blocking defect and no
behavioural defect** — it established the mechanical fixes counterfactually, and resolved the one
question flagged as potentially blocking by sweeping `pg_size_pretty` exhaustively over `0..200000`
plus twenty thousand random bigints against the shipped guard, with nothing non-conforming and the
unit set closed at `PB`. Every finding it returned was prose, in the commit whose stated purpose was
removing false prose. Two were of the exact class being removed: a docstring counting four items
over three, and *this record's own* list of deletions describing a deletion that never happened.

So the disposition here is the one `loop.config.md` §6 prescribes for a third occurrence:
**delete the class, do not correct it a fourth time.**

**What was deleted:** every comment and docstring clause that attributes a guard to the mutant it
kills — "this pins", "without this assertion that mutant survives", "reverting X reddens rows Y and
Z", "it is not redundant", and a parametrize field that carried a mutant name into an assertion
message. **What was kept:** the tests, their names, their assertion messages, and short factual
statements about what the code does. Nothing executable changed except the removal of that unused
parametrize field, so the verification recorded in amendment 2 still stands.

**Why this class in particular.** These claims are second-order — assertions about what the *test
suite* would do under a hypothetical edit. They cannot be checked by reading the line they sit on,
they are invalidated by any later edit to any other row, and they were wrong here about as often as
they were right. The tests themselves are first-order and were sound at every round. Deleting the
commentary costs nothing a reader needs and removes the only part of this change that kept being
wrong.

**The iteration's actual finding, for the ledger.** Across four commits, no behavioural defect
survived any round; every round past the first was driven by the change's prose about itself. That
reproduces #73's and #74's pattern. The new and more useful finding is amendment 2's: both genuinely
dangerous defects here came from a **fixture that disagreed with what it stood in for**, which no
mutation pass can detect, because a mutant lives or dies by what the fixture happens to exercise.

### D011 amendment 4 (2026-09-11) — what the Class B mutation pass found

The acceptance gate's mutation pass returned **exit 1: survivors**. Of 26 real mutations, 22 were
killed and both controls survived as declared, so the pipeline proved it could report a survivor.
Grouped by shape, the survivors are one real finding and one equivalent mutant.

**The finding: the match was pinned as fixed-string but never as whole-line.** Three mutations —
replacing the match with a plain substring test, and dropping either `$'\n'` anchor — all survived.
The tests covered the fixed-string half thoroughly (a regex metacharacter, three glob forms, an
embedded newline) and never covered the other half of the same criterion. The consequence is not
academic: Docker Compose derives container names by prefixing the project and suffixing an index,
so a substring match reports `esg_news_db` **present** when what is actually running is
`project_esg_news_db_1`, and the backup then proceeds against a container that is not there. That
is the same false-positive class as the regex defect this issue exists to remove, arriving through
the door the tests did not watch. Fixed by parametrizing the whole-line test over both near-miss
directions plus the embedded case.

**The equivalent mutant: dropping `(\.[0-9]+)?` from the size guard.** It cannot be killed, because
`pg_database_size` returns bigint and `pg_size_pretty(bigint)` never emits a decimal — confirmed
against the live server and independently by the round-3 checker. The optional group is defensive
against the `numeric` overload, which this call site does not use. Recorded as an acknowledged
unpinned branch rather than a finding.

**Why this pass was worth its cost, stated precisely.** Every mutant it killed had already been
killed by a mutation I ran myself before opening the PR, and by the round-3 checker. The one thing
it found is the one I could not have found that way: I chose my mutations from the same
understanding that wrote the tests, so I probed the property I was thinking about — fixed-string —
and not the one I had merely assumed. A spec written by someone who had not written the tests
probed both. That is the argument for the actor split, and it is now evidenced rather than asserted.

---

## D012: The Run-Archive Auditor Reports a Stalled Job as `degraded`, Not `unknown` (#76)

**Status:** decided at the design gate, before implementation. Recorded from the `architect` review
of `.claude/loop/silent-success/issue-76.plan.md`.

### Context

#76 adds a reader over the agent run archive with two consumers: a scheduled liveness check
(Class B — a workflow stopped emitting runs) and a one-shot sweep (Class A — runs that archived
`status: completed` while carrying an internal failure signal). It lands `run_succeeded()`, which
#75 imports.

### The decision, and the defect it avoids

**A workflow that is expected but has no run within its interval — including one that has never run
at all — is `degraded`, not `unknown`.** `unknown` is reserved for *the auditor could not read the
archive directory*.

The plan as written before the gate mapped "no archives at all" to `unknown`. Because the workflow
terminates on `fail_on_unresolved_verdicts`, that mapping fails the auditor's own run at exactly the
moment it **succeeds** at detecting a never-run job: a correct detection becomes indistinguishable
from the auditor malfunctioning, and the operator plausibly receives no alert — only a FAILED status
that nothing watches. That is this epic's own defect class recursing inside the instrument built to
detect it.

`HealthVerdict.DEGRADED` is defined as "the check ran and found a problem -- a real result, and
actionable", which is what a stalled job is. `UNKNOWN` is "the check did not produce a verdict".
A stalled job produces a verdict. The split follows the vocabulary already settled in D010.

**No new vocabulary term is introduced.** `ARCHITECT_TRIGGERS`' "a new health/status vocabulary
term" entry is therefore not fired by this change.

### Three supporting decisions taken at the same gate

**The alert routes through `src/agent/notifications.py`, not `src/mlops/alerts.py`.** The issue text
names "#75 / `alerts.py`", but `AlertSender` is webhook-only and returns false when disabled, while
this project's configured operator channel is email; `AlertType` carries no stalled or check-failed
member; and the reference workflow `drift_monitoring` does not use that module at all. It uses
`send_check_failure_notification`, built in #71 for a scheduled check that produced no verdict, with
`NotificationType.CHECK_FAILED` already defined — and it guards delivery with `_delivered()`, which
distinguishes real delivery from the console fallback that reaches nobody. Routing an
operator-facing liveness alert through the lower-level sender would have discarded that guard and
could have delivered the alert nowhere the operator reads.

**Signal extraction is separated from signal policy.** `failure_signals()` returns kinded signals;
`run_succeeded()` is a policy over the disqualifying kinds. The two consumers need different
breadth: the Class-A sweep is read by a human once and can afford to be broad, while
`run_succeeded()` drives #75's automatic alerting and must not treat legitimate non-failure context
written by the drift workflow — `alerts_sent: false`, `alerts_skipped: true`,
`reason: nothing_to_report` — as failure. `run_succeeded()` reads the post-D010 archive shape;
the Class-A sweep reads the historical `*_success` form as archaeology.

**Two guards convert silent drift into a red check.** A round-trip test builds real `WorkflowState`
objects, serializes them through `to_dict`, and asserts the reader's classification — so a later
field rename in `state.py` cannot silently degrade the reader to "sees no signal". And a test
asserts that every workflow `scripts/setup_cron.sh` schedules through `cron_agent.sh` is either in
the cadence config or in an explicit skip set — so a newly scheduled job cannot end up with no
detector, which is this epic's defect reintroduced inside the auditor's own configuration.

### What was reconsidered and left alone

**The same-host blind spot is documented, not engineered around.** An auditor sharing a host and a
cron with the jobs it audits cannot alert while that host is down; it reports the gap on recovery.
The story's headline value — one workflow dying while its siblings keep running — is fully delivered
by a same-host auditor, and an off-host watchdog is disproportionate here. The module docstring
states the limitation in shape only.

**No test-archive classifier is built.** The archive holds runs written by the test suite under a
production workflow name. For the Class-A sweep the problem dissolves: it reports a list of
instances and never a rate, and a rate is what would need a corpus defined. For Class B the residual
is stated rather than filtered — a heuristic classifier carries its own misclassification risk, which
is what the correction on #76's own 2026-09-08 comment is about. Making test isolation structural
with a session-scoped fixture is the root-cause fix and is filed separately rather than ridden in
here, because it touches every agent test file.


---

## D013: D012 Overstated the Cost of Structural Test Isolation (#76)

**Status:** decided at #76's step-8 scope rulings — the withdrawal below at the round-1 ruling,
the §6 disposition at the round-2 one. D012 is not withdrawn; one claim inside it is. This file is
append-only, so the correction is recorded here rather than edited into D012.

### The claim withdrawn

D012's closing paragraph says structural test isolation "touches every agent test file", and gives
that as the reason for deferring it. It does not: one session-scoped autouse fixture in
`tests/conftest.py` binding `AgentSettings.state_dir` covers every module at once. The deferral was
argued from a cost that is not there. Filed as #124, and it is a small change.

### What does not change

The decision D012 records still stands, for its stated reason: no test-archive classifier is built,
because a heuristic over record contents carries its own misclassification risk, while exclusion by
an allowlist of real workflow names is a fact about the name and cannot misfire.

What #124 changes is not the exposure but its guarantee. An allowlist cannot exclude a record
written under a real workflow name by something that is not that workflow; a session-scoped fixture
removes the possibility rather than filtering its result.

### A second claim corrected at the same time

D012 relies on `iter_runs` raising when the archive directory is absent. `AgentSettings.history_dir`
calls `mkdir(exist_ok=True)` on read, so a caller asking whether the directory exists has created
it, and the *absent-directory* branch cannot fire on the production path. A directory that exists
but cannot be listed does reach `unknown`, and is tested against a real unreadable directory rather
than a mocked one. What #125 leaves open is narrower than D012 assumed: a deleted directory reads as
an empty archive, so the auditor reports every workflow stalled rather than the archive unreadable.
Both alert; the cause named is wrong. Deliberately not fixed in #76, because `history_dir` is read
from `state.py`, the CLI and every workflow.

### Why this is a decision record

D008, D009, D010 and D012 each record correct code shipped with a false claim attached to it, and
#76 added more of them in the commit written to remove them. `loop.config.md` §6 governs this class,
and its two-correction cap is now spent for it: the next disposition is deletion of the claim, not a
third correction. Several of #76's explanatory sentences were deleted on that basis rather than
reworded, including from this entry.

---

## D014: The Consecutive-Failure Escalator Carries a High-Water Mark and Stays Out of the Verdict Vocabulary (#75)

**Status:** decided at the design gate, before implementation. Recorded from the `architect` review
of `.claude/loop/silent-success/issue-75.plan.md`.

### Context

#75 adds the forward detector this epic still lacks. #73 makes a failed step fail its run, #74
makes an unresolved check fail its run, and #76 detects a job that has **stopped running** —
nothing yet watches a job that **runs and fails every time**. `archive.run_succeeded` shipped in
#76 with no production caller; #75 is its first consumer.

### Decisions

**1. The escalator is two new steps inside `run_audit`, not a hook in `_finalize()` and not a new
workflow.** Liveness and failure-streak are two checks over one data source serving one purpose;
they stay in one workflow. A `_finalize()` hook would put an outbound network call inside the
single function that turns step outcomes into workflow status, where a notifier exception would
change the archived status. It would additionally see an archive that does not yet contain the run
it is counting, because `complete_workflow`/`fail_workflow` write the record from inside that path
(D009) — true, but the weakest of the three reasons and recorded as such. The same timing fact
works the other way for decision 2: a step reading `run_audit`'s own archive cleanly gets the
*previous* run.

**2. "Exactly once" is a carried-forward high-water mark, not a record of what this pass did.**
Each pass stores `{workflow}_escalated_run_id` in `run_audit`'s own archived context, escalates
only when the streak is at or above N **and** the newest run id differs from the stored one, and
**carries the stored value forward unchanged when it suppresses**. Omitting that carry-forward is
a defect whose signature is invisible to a two-pass test: pass 1 escalates and records, pass 2
suppresses and records nothing, pass 3 reads an empty ledger and re-escalates. The guard is
therefore a test spanning **three or more** passes over the same newest run.

This is reuse of the existing archive, not a new store: it rides a write that already happens, and
adds no file, table or persistence lifecycle. Reading `run_audit`'s own prior context is a
different operation from the liveness self-audit skip, which stands.

**3. When the escalator cannot tell, it escalates — it never suppresses.** A prior context that is
missing, corrupt or absent (the first-ever run) yields an escalation and a possibly-duplicate
alert. Suppressing on "I cannot tell whether I already alerted" is this epic's own defect
reproduced inside the escalator.

**4. The streak step contributes no `{name}_verdict` key.** `check_liveness` writes one per
subject and step results merge into a flat context, so a second writer would clobber the liveness
verdict by loop order (D009). The streak step uses a disjoint namespace and guards on
`context["archive_readable"]`, delegating its only genuine can't-tell case to the liveness path
that already converts it to `unknown` and already fails the run at the existing gate.

**5. A detection is never `unknown`.** "Failed N times" is real and actionable — the same shape
D012 ruled `degraded` for a stalled job — so it alerts and lets `run_audit` complete. Mapping a
successful detection to `unknown` would fail the auditor's own run at the moment it worked, which
is the trap D012 exists to name.

**6. `consecutive_failures()` belongs in `archive.py`.** It is the peer of
`latest_run_per_workflow` — the same group-by-workflow-and-reduce shape with a different
reduction — and stays pure, preserving the module's no-state property. The threshold comparison,
the dedupe and the alerting stay in `run_audit`; a threshold in `archive.py` would be the boundary
violation the module's "extraction is not policy" line guards.

**7. `N` is env-overridable with a fail-loud lower bound.** `AGENT_CONSECUTIVE_FAILURE_THRESHOLD`
defaults to 2 and `AgentSettings` raises on `N < 1`. N's dangerous direction is *too high → the
detector never fires*, a silent direction, and a config knob with a silent direction is pinned in
CI rather than trusted. Whether N should be an env var at all — its nearest sibling
`audit_grace_hours` is deliberately code-only — is put to the human at the plan gate.

### What this decision does not settle

Two readings of AC-1 remain, and the human chooses: one alert per new failed run while the streak
holds (a daily job failing daily nags daily), or one alert per streak episode. The plan proposes
the first.

### Claim discipline

Per `loop.config.md` §6 this entry asserts no quantity and no causal history over
`~/.esg-agent/history/`. One consequence is recorded as a shape rather than a measurement:
`KIND_SUCCESS_FLAG_FALSE` is not in `DISQUALIFYING_KINDS`, so a historical vacuous-success run
resets the streak, and a live firing requires two genuinely-failing post-contract runs. Acceptance
therefore rests on synthesized runs in CI, not on the live archive.

---

## D015: Four Corrections to D014, From #75's Code-Review Scope Ruling (#75)

**Status:** decided at the code-review scope ruling, after implementation and before the fixes were
applied. `.claude/specs/decisions.md` is append-only, so D014 is corrected here rather than edited —
the D012 → D013 precedent. **Read D014 with this entry.**

Round 1 of code review returned findings from four lenses. Four of them landed on D014 itself rather
than on the code: the decision either under-specified a path, gave a reason that does not hold, or
ruled something whose blast radius the finders measured and I had not.

### 1. D014.7 is REVERSED: the threshold is validated at the point of use, not in `__post_init__`

D014.7 asked for `AgentSettings` to raise on `N < 1`. `agent_settings` is constructed at module
scope, so the raise fired at **import**: one mistyped `AGENT_CONSECUTIVE_FAILURE_THRESHOLD` stopped
`daily_labeling`, `website_export`, `drift_monitoring` and `run_audit` alike. A knob read by one step
of one workflow disabled every liveness detector in the system, and the auditor cannot audit itself.
That is this epic's own defect class recursing through its configuration.

The setting now holds the **raw string**; `config.parse_failure_threshold` returns `(value, error)`
and `check_failure_streaks` turns an error into a `StepFailure`. `_cadence_config_error` is the
precedent this should have followed from the start: loud, and **scoped to the check it disables**.
Clamping stays rejected for D014.7's original reason — it would run the escalator at a threshold
nobody configured and report nothing wrong.

### 2. D014.3 over-states: the marks come from the newest READABLE run, not the newest run

D014.3 said "a prior context that is missing, corrupt or absent yields an escalation". False:
`iter_runs` logs and skips a record that does not parse, so a corrupt newest `run_audit` record falls
back to the one before it and returns **its** marks.

The **behaviour is right and is kept**. Those marks are at most one pass stale, and staleness here
resolves toward a duplicate alert for the one workflow the corrupt pass had just advanced — never
toward suppression. Reading only the single newest file would turn one corrupt record into an empty
ledger and re-escalate every current streak at once. Only the claim was wrong, and it was wrong in
the code docstring, in D014.3, and in the test docstring, where the test passed because its fixture
held exactly one prior record. The test now holds two, with the newest corrupt.

D014.3's rule stands where it is true: with **no readable record at all**, the escalator alerts.

### 3. D014's reason for the streak allowlist is a category error; the allowlist is unchanged

The plan and D014 justified reusing `audit_expected_interval_hours` with cadence arguments —
`model_training` has no cadence, `run_audit` cannot observe its own absence. **A failure streak needs
no cadence**, only a sequence of archived runs, and both of those workflows produce one. The reasons
did not support the conclusion.

The conclusion survives on different grounds, recorded now so the next reader does not re-derive the
wrong ones:

- **`model_training` stays out because it PAUSES for notebooks.** `run_succeeded` is false for any
  non-`completed` status, so a paused run counts as a failure and watching it would fire on every
  ordinary train-then-pause cycle.
- **`run_audit` watching its own failures is a real gap, deferred deliberately.** Unlike the liveness
  self-skip, past failure *is* observable from prior archived runs — `_prior_escalation_marks`
  already reads them. But an auditor escalating about its own failing runs, from inside a possibly
  failing run, is a feedback loop that deserves its own decision rather than a one-line allowlist
  change.

### 4. The "pinned in CI" claim is withdrawn, and the claim class is cut rather than reworded

D014.7 and the `config.py` comment both said a knob with a silent direction "is pinned in CI". The
only test pinned the **downward** direction — the loud one. The dangerous direction is UP: a large N
is a detector that never fires and says nothing about it, and nothing guards it.

Per `loop.config.md` §6 the disposition is deletion, not a third wording: the comment now says
plainly that the up direction is unguarded. The default value is pinned by a test instead of being
asserted in prose.

### What this entry does not change

D014.1 (placement), D014.2 (the carry-forward high-water mark), D014.4 (no `{name}_verdict` key from
the streak step), D014.5 (a detection is never `unknown`) and D014.6 (`consecutive_failures` belongs
in `archive.py`) all stand and were confirmed by the review.

### Resolved at the plan gate, recorded here because D014 still reads them as open

D014's "What this decision does not settle" left two questions to the human. Both were answered on
2026-09-15 before implementation, and `config.py` cites D014 as the record of that resolution:

- **AC-1 semantics: nag per new failed run** while the streak holds — a job failing daily alerts
  daily, rather than going quiet after the first alert.
- **N is an env var**, with the guard now at the point of use per correction 1 above.

### Deferrals from this round, to be filed

- Archive scan efficiency, retention, and the non-atomic pair of reads, as **one** issue: the scan
  cost grows with the archive, the concern is agent-wide rather than #75-local, and the single-scan
  refactor also closes the race where a streak read and a newest read straddle a run being archived.
- `archive.py` reader robustness to a **non-string key** in `failure_signals`/`sorted(items())`: a
  pre-existing #76 surface that #75 merely newly routes the unattended auditor through. The
  `_prior_escalation_marks` half is fixed here; the reader half is not.
- #125 is already filed. This change names it in code and adds no independent clean exit.

---

## D016: The Streak Watch List Keeps Its Membership and Loses Its Rationale (#75)

**Status:** decided at round 2 of code review, directed by the human. Corrects **D015 §3**, which
corrected D014 on the same point. `.claude/specs/decisions.md` is append-only, so this is an entry
rather than an edit. **Read D014 and D015 with it.**

### What happened

Which workflows the failure-streak check watches has now been justified **twice, wrongly**.

1. **At the plan gate**, by cadence: `model_training` has no cadence and `run_audit` cannot observe
   its own absence. False as a reason — a failure streak needs no cadence, only a sequence of
   archived runs, and both workflows produce one. D015 §3 recorded that.
2. **At the scope ruling**, by pause semantics: `model_training` pauses for notebooks and
   `run_succeeded` is false for any non-`completed` status, so watching it would fire on every
   train-then-pause cycle. Also false, and checkable: **a paused run is never archived at all.**
   `_archive_workflow` has exactly two callers, `complete_workflow` and `fail_workflow`;
   `pause_workflow` writes only `state.yaml`, and `Workflow._finalize` returns early without
   archiving when the run is PAUSED with no failed step. The counter reads archived records, so it
   cannot see a paused run. One record is written per run, at resume, and it counts as a success.

### The decision

`loop.config.md` §6 caps a class of claim at two corrections; the third disposition is **deletion of
the class, not a third correction**. So:

- **The membership stands unchanged.** The streak check watches
  `audit_expected_interval_hours`, and `test_the_escalator_passes_the_allowlist_to_both_archive_reads`
  pins the set that is actually read.
- **The rationale is deleted**, from the code comment in `check_failure_streaks` and from
  `docs/AGENT.md`. Neither now says *why* a workflow is or is not watched.
- **Which workflows SHOULD be watched is recorded as OPEN.** That is a real question — two of the
  three excluded workflows archive runs that could be counted — and it deserves to be settled
  deliberately rather than inherited from a list built for a different purpose. It is not settled
  here and nothing in #75 depends on settling it.

**Why deletion rather than a third attempt.** The two wrong reasons were not careless; each was
plausible, each survived a review gate, and the second was produced by the gate convened to correct
the first. A third reason written under the same conditions carries the same risk, and a wrong
*reason* attached to a correct *membership* is worse than no reason: it is the kind of claim a later
reader stops looking behind. The membership is a fact a test can pin. The rationale was not.

### One thing this does not license

Deleting a rationale is not deleting a constraint. **Never every name on disk** — the archive can
hold records written under names a test harness invented (#124), and excluding those is a fact about
the name rather than a judgement about a workflow. That clause stays in the code and keeps its
reason.

---

## D017: The Legacy Drift Path Assesses All Four Signal Groups, and Only Brand Changes the Instrument (#102)

**Status:** architect ruling recorded at the #102 plan gate, 2026-09-18. The plan is not yet
approved by the human and no code has been written.

### The question

`EVIDENTLY_ENABLED` defaults to false and `_setup_evidently` also falls back on `ImportError`, so
`_legacy_drift_check` is the path a deployment lands on by default or by accident. It assesses
`probability` and `prediction`
and nothing else — never `novelty_score`, never any `brand_*` column — while
`columns_missing_from_reference` stays `[]` because those columns *are* in the reference. A total
distributional shift in `novelty_score` reports as healthy.

#102 proposed either assessing the columns (option 1) or recording the assessed set in
`details["columns_assessed"]` (option 2), and stated option 2 was "cheaper and the one consistent
with this epic's thesis".

### The decision

**Option 1 is the substance; option 2's field is added alongside.**

The issue's stated preference is wrong on the facts, and the trace is the reason.
`print_summary_json` emits a fixed key set that excludes `details`, and `REQUIRED_SUMMARY_FIELDS`
is that same set — so a `columns_assessed` key in `details` is invisible to the workflow, the alert
and the run archive until #104 widens the summary contract, which is three iterations away. Option
2 alone changes the **record**, not the **verdict**: the cron would keep exiting 0 over a total
novelty shift, and nothing would hold the line in the meantime. Option 1 changes `drift_detected`,
hence the exit code, hence the verdict — the defect closes at merge.

**The two paths agree on `details` keys and on verdict STRUCTURE, never on the number.**

- **Core stays effect-size.** `novelty_score`'s KS statistic is the same kind of number as
  `probability`'s, so it folds into the existing `max(drift_scores)` with no arithmetic change and
  no comparability break. This is the load-bearing half of the fix and it is free.
- **Brand is the only part that forces the instrument question**, because a fraction of significant
  tests is a different unit from an effect size. It enters as its own component, OR'd into
  `drift_detected` mirroring the Evidently path's structure, and reaches the reported `drift_score`
  only as a labelled `max` term.

**Why not unify the arithmetic.** D008 already records the two paths as not equivalent in general,
and the existing cross-path test asserts agreement on `indeterminate` alone, never on
`drift_score` — so unifying would contradict the established position rather than fulfil it. And
`DRIFT_THRESHOLD` is tuned against the effect-size instrument while the archive holds history
computed that way; converting core to p-value counting would make stored and future scores
incomparable. Brand has no such problem, because brand was never in the legacy score at all.

### The trap this ruling exists to avoid

The brand branch is where fixing #102 can plant #103. A brand column that is constant or all-zero
in a window — a brand mentioned in no articles — yields a NaN p-value, and `NaN < 0.01` is `False`.
Written naively the column is counted as "not drifted" *while still incrementing* the denominator,
diluting the score: a NaN p-value treated as evidence of no drift, which is #103's shape arriving
inside #102's fix. A degenerate column is skipped, recorded, and does not count toward the total —
the discipline the Evidently path already applies via `details["metrics_unreadable"]` and its
`total_core == 0` guard.

### What this does not decide

- **`columns_assessed` is a plain record here and must not drive indeterminacy.** The general
  "assessed set ≠ offered set ⇒ no verdict" cross-check is **#105**. #102 introduces the substrate;
  it does not decide what the substrate means.
- **Carrying the field to the summary and the archive is #104.** #102 does not touch
  `print_summary_json` or `REQUIRED_SUMMARY_FIELDS`.
- **A finer residual stays open and is named rather than left silent.** A column present in both
  frames but unusable in a given window is skipped and recorded in `details` only, so within-window
  partial coverage remains invisible at the consumer until #104. That is this epic's own class at
  finer grain, deferred deliberately.

### Correction, found at VERIFY in the same iteration

**#102's premise about *this* deployment was wrong, and it was the basis for its order-1
placement.** The issue, and the loop's own queue row, asserted that `evidently_enabled` is false
here so the cron takes `_legacy_drift_check`. Running the real entry point and reading its output
shows the opposite: the report carries `columns_checked` and `core_metrics_drifted`, emitted only
by `_evidently_drift_check`, and none of the legacy-only keys, while the threshold in force is not
the code default — so the environment sets both.

The **default** in `config.py` is false, as the issue says. What does not follow is the claim about
what runs here. So the defect this entry fixes is **latent in this deployment rather than live**,
and #103 and #105 — which live on the Evidently path — are the ones currently in the line of fire.
The fix stands on its own merits: the legacy path is the default, and the `ImportError` fallback
reaches it without announcing the change of instrument.

**That silent switch is now its own issue (#136)**, filed outside this epic: nothing records which
path produced a verdict, so a `drift_score` cannot be interpreted without fingerprinting the keys
in `details` — which is how the correction above had to be established.

The ordering consequence is the human's to act on; this entry records it and amends no table.

### Round-2 amendment — what the code review changed, 2026-09-18

Round 1 returned findings that falsified two of this entry's own claims and found the fix
reproducing the defect it fixes. Recorded here rather than by editing the text above, so the
sequence stays legible.

**The fix reproduced #102's own demonstration.** `_comparable_series` was written to stop an
unmeasurable column counting as evidence of no drift, and was applied to `novelty_score` alone. A
NaN from the unguarded `probability` branch poisons `max` — NaN comparisons are False, so `max`
keeps whichever operand it started with — and `nan > threshold` is False, so a total novelty shift
reported healthy while `columns_assessed` named `probability` as measured. All three core columns
now go through the one guard.

**A `brand_*` column absent from the reference was dropped with no record** in any field;
`_missing_from_reference` covers core columns only by design. Reachable, not theoretical:
`_add_brand_columns` runs only in `load_predictions_from_database`, so a reference built from files
carries no brand column at all and every one of them took that branch.

**Chi-square counts were aligned positionally, not by label.** A bool-versus-int dtype mismatch
made `value_counts().get(...)` fall through to positional lookup, and `value_counts()` sorts by
count descending — so a total flip built a symmetric table and returned "no drift". Bool is now
normalized to int before counting, and a column whose labels cannot be ordered together is skipped
rather than raising.

**Two claims in this entry were false and are withdrawn.**

- *"no comparability break"* — folding `novelty_score` into the core max changes the score's value
  on the same input and can only raise it, so pre-change scores are not level-comparable with
  post-change ones, and the false-alarm rate at a fixed threshold rises. What is preserved is the
  unit and the instrument, not the numeric history. AC-5 was reworded accordingly.
- *"invisible to the workflow, the alert and the run archive"* — the summary and the archive, yes;
  **not the alert.** `run_drift_analysis` passes `details` to `send_drift_alert`, which renders
  every key into the webhook payload.

**`loop.config.md` §6 was applied at class granularity.** Six false claims were authored across
this iteration, so the disposition for the class — comparative, causal and mechanism claims about
the drift report that no test pins — is deletion rather than a seventh correction. The
comparability paragraph and the NaN-mechanism narrative were removed from the docstrings; the
named tests carry the behaviour instead.

**#94 was pulled forward into this change**, human-directed. A minimum sample size makes the
verdict `indeterminate` rather than healthy, on both frames independently and per column after the
NaN drop. #102 widened its reach: `novelty_score` is the one nullable core column, so a single
surviving row produced a KS statistic of 1.0 that this path would have used while never reading the
p-value saying it meant nothing.

**Still deferred:** carrying `columns_assessed`/`columns_skipped` to the summary and archive
(#104); the general assessed-versus-offered cross-check (#105); recording which of the two code
paths produced a verdict (#136).

#### D017 — Round-3 amendment (2026-09-19, human-directed)

**The claim "per column after the NaN drop" was false in five places when the Round-2 amendment
above was written**, including in that amendment. The #94 floor was threaded through
`_comparable_series`, which only the three core columns call; the brand loop called
`_categorical_p_value` with no sample-size argument at all. Round 2 of code review found it, and
the human chose to make the claim true rather than to narrow it.

**The row floor now reaches the brand columns.** `_categorical_p_value` takes `min_size` and drops
NaN before counting, so the floor applies per column after the NaN drop on every column, which is
what the five surfaces already said. In practice it is a defensive guard rather than a behaviour
change: the frame-level floor already requires 30 rows in both frames, and `_add_brand_columns`
writes no NaN, so a brand column reaches this branch only from a reference built some other way.

**The power floor that was going to accompany it was dropped, because measuring it falsified its
premise.** The finding, and the option this work was authorized under, described a rare brand
column as one that "cannot detect anything": `brand_li-ning` has 3 positives in the shipped 934-row
reference, returns p=1.0 against a quiet week with a smallest expected cell of 0.22, and was
counted as assessed. Skipping such a column below a minimum expected cell count was implemented,
tested and then checked against the counterfactual — and the column turns out to be
power-**asymmetric**, not powerless:

| `brand_li-ning` positives in a 73-row window | p | smallest expected cell |
|---|---|---|
| 0 | 1.0000 | 0.22 |
| 1 | 0.6849 | 0.29 |
| 2 | 0.0492 | 0.36 |
| 3 | 0.0011 | 0.43 |
| 5 | 0.0000 | 0.58 |

A rare brand cannot evidence a *decrease* — there is nothing to lose. It detects an *increase*
sharply, below the 0.01 brand threshold from three occurrences, and a rare brand suddenly
appearing in the news is the drift this project most wants to hear about. Every candidate floor
removes the dead reading and that detection together, so none is applied. A test pins the
asymmetry so the obvious-looking optimization is not reattempted.

(The familiar "every expected cell >= 5" was rejected earlier and separately: measured on the same
reference at the production window size it discards `brand_lululemon`, the one column that
actually drifted at p < 1e-4, and collapses the denominator from 15 to 3.)

**Each rejection now names its own cause.** `_categorical_p_value` returns `(p_value, reason)`
instead of `float | None`; four distinct failures used to reach `columns_skipped` as the single
string `"not comparable"`, which left the field unable to answer the only question it exists for.

**Two further claims are withdrawn rather than corrected.**

- *"on both paths"*, said of `columns_skipped` being populated with a reason — false for the
  Evidently path, which has one writer (an unreadable metric) and still drops a `brand_*` column
  absent from the reference silently, before `columns_to_check` is built. The docs now state the
  asymmetry instead of claiming symmetry. Closing the gap on the Evidently path is follow-up work,
  not folded in here.
- *"below it the verdict is `indeterminate`"*, said of the sample floor without qualification —
  true of a whole frame, false of a single column, where the column is skipped and the check still
  returns a verdict. All five surfaces now distinguish the two scopes.

**The enumerated list of skip reasons is deleted, not corrected a third time.** Prose that lists
which reasons can appear in `columns_skipped` has been wrong at every revision; the field carries
its own reason per entry and the docs now say only that.

**Process note.** The Round-2 amendment recorded that §6's class-deletion remedy had been applied.
It was — and the same commit authored a seventh instance of the class across five files. This
amendment nearly authored an eighth: "a column that cannot detect anything", carried from the
review finding into code comments, three docs and two tests before the counterfactual was run. The
rule that caught it is the one already in memory — running the fixed code proves the outcome, never
the attribution; restore the other arm and re-run. §6 tells you to delete a class of claim, and it
does not tell you to measure the claim you are about to replace it with. Code review escalated at
its two-round cap; this work exists because the human directed it after the escalation, and it has
therefore not itself been through a review round.

---

## D018: The Evidently Path Reuses the Legacy Path's Reason String and Nothing Else (#103)

**Date:** 2026-09-19
**Status:** Accepted — architect gate on the #103 plan, pre-implementation. Recorded before the
human's plan-gate decision; the plan itself is not yet approved.

**Context.** `_evidently_drift_check`'s unreadable-metric guard (`src/mlops/monitoring.py:539`)
does not reject `float('nan')`, so a column no statistic was computed for is counted as evidence of
no drift and inflates the brand denominator. The fix is one predicate. What needed deciding was how
far the "the two paths must agree" invariant at `:569-579` reaches, and which `details` key records
the skip.

**Decisions.**

1. **The must-agree invariant reaches the VERDICT, not the reason vocabulary.** The comment at
   `:569-579` is about indeterminacy, the only cross-path test asserts indeterminacy
   (`tests/test_mlops_monitoring.py:1112`), and D017 already settled it in as many words —
   *"The two paths agree on `details` keys and on verdict STRUCTURE, never on the number."* The
   Evidently path does **not** adopt the legacy path's full named-reason set.
2. **It reuses one string — `"p-value is not finite"` (`:149`) — verbatim.** That is the one cause
   the Evidently path can actually observe. The legacy path's other reasons
   (`"one category in both frames"`, `"below the sample floor"`) are properties of input frames
   *our* code computed; the Evidently path sees a returned scalar and cannot tell which produced the
   NaN. Writing one of them there would assert an unobserved cause — this epic's failure class at
   the reason level. A second spelling for the same cause was rejected for the opposite reason: it
   hands #104 a reconciliation cost for free.
3. **`columns_skipped` is the complete set; `metrics_unreadable` becomes a proper subset of it.**
   A value that could not be *read* and a value that was read and is *undefined* are different
   facts, and the legacy path already distinguishes them. A non-finite value therefore writes
   `columns_skipped` only. **#104 should transport `columns_skipped`, which subsumes
   `metrics_unreadable`** — one key, not two. Today the two sets coincide and nothing pins that, so
   the split is pinned by a negative assertion in the same change rather than left as prose.
4. **The guard is two sequential `if`/`continue` blocks, not one three-clause condition.** The
   short-circuit ordering a three-clause `or` depends on is correct but positional; this module has
   a recorded instance of a guard edited and silently defeated (`:584-586`). Two blocks make the
   ordering structural. `math.isfinite`, not `np.isfinite`: `np.float64` subclasses `float`, which
   is the type the issue measured.
5. **Two things this change deliberately does NOT do.** It does not make a skipped *core* column
   indeterminate — that is #105's call, reserved by D016/D017, and the existing `total_core == 0`
   guard already covers the all-core-skipped case. And it does not fix the new reachability it
   creates: `total_brand` can now reach 0 with brand columns offered, a fabricated `0.0` at `:608`
   of #105's class. That is named in a test and in the PR body as input for #105, not repaired here.

**Consequence, and it is the reason this entry exists rather than a comment.** The fix makes three
checked-in statements false — `docs/AGENT.md:376`, `docs/MLOPS.md:155-158`, and the comment at
`src/mlops/monitoring.py:728-729`, each asserting the Evidently path has *one* skip writer. Per
D017 the enumerated skip-reason list is **deleted, not corrected a third time**. This is the second
consecutive iteration in which a behaviour change falsified prose that enumerated the behaviour;
the rule is holding, and so is the pressure to reword instead of delete.

**On ordering, recorded as an open question and not as a decision.** #103 sits at order 2 on the
premise that this deployment runs the Evidently path, so #103 is live. The plan's falsifier was run:
the **path** is live, the NaN-producing **input** is not present in the live corpus today. The
architect's recommendation is to keep the order and change the justification — the distance from
latent to live here is one documented maintenance command (`--create-reference`), which is a
different kind of distance from #102's "this code never executes here." The human decides at the
plan gate; nothing has been re-ordered.

---

## D019: Five Corrections to D018, From #103's Code Review (#103)

**Date:** 2026-09-20
**Status:** Accepted — human-directed at the code-review design gate on PR #138, before any fix was
applied. D018 stands except where corrected below. Recorded as an amendment rather than an edit to
D018: the human's ruling on the append-only convention is that an entry is not rewritten once
committed, whether or not it has reached `main`.

**Code references: by symbol and quoted construct, per D007.** D018's own citations were bare
`:NN` line numbers, which D007 bans, and adding `import math` at the top of `monitoring.py` shifted
the file so that six of them now resolve to the wrong construct — one of them (`:569-579`, meant as
the must-agree comment) to a real but different construct, which is the "misdirected rather than
alerted" failure D007 exists to prevent. Read D018's citations as: the `isinstance(value, bool) or
not isinstance(value, (int, float))` guard in `_evidently_drift_check`; the `total_core == 0`
comment block beginning "No CORE metric was assessed"; `_categorical_p_value`'s `if not
np.isfinite(p_value): return None, "p-value is not finite"`; the `brand_drift_score = brand_drifted
/ total_brand` assignment; and the "that path has one writer" comment formerly in
`_legacy_drift_check` (deleted by this change). **Correction 1.**

**Correction 2 — D018 §2's premise is wrong, and the ruling survives anyway.** §2 says the
Evidently path should reuse "the legacy path's exact existing reason string `p-value is not
finite`" for this cause. The legacy path does not write that string for this input.
`_categorical_p_value` tests `table.shape[1] < 2` and returns `"one category in both frames"` for a
column constant at the same value in both frames; its finite check is reached only after
`chi2_contingency` has run on a table with at least two categories. §5 of the same entry had this
right while §2 had it wrong.

The string stays, on the corrected justification: it describes **what this path observes** — a
returned scalar that is not finite — and names no cause, because the scalar cannot identify one.
What is **withdrawn** is the framing that the change gives the two paths "one vocabulary, one cause,
one spelling." It does not. They write different reasons for the same input, and a reader of
`columns_skipped` still cannot tell which path produced an entry (#136).

**Correction 3 — `columns_skipped` is not "the complete set."** D018 §3 calls it the complete set
of columns the Evidently path could not use, and directs #104 to transport it alone, "one key, not
two." A `brand_*` column absent from the reference never reaches `columns_to_check` and so reaches
neither record — a fact the same change restates in `docs/AGENT.md` and `docs/MLOPS.md`. The
accurate statement: `columns_skipped` is the **wider of the two intra-loop records** (it contains
`metrics_unreadable`); a core column absent from the reference is in
`columns_missing_from_reference`; a `brand_*` column absent from the reference is recorded nowhere,
which is #105's subject.

**Consequence for #104:** it should transport `columns_skipped` **and**
`columns_missing_from_reference`, and record that the brand-absent-from-reference gap stays silent
until #105 closes it.

**Correction 4 — "the only cross-path test asserts indeterminacy" is false.** There are two.
`test_both_paths_agree_on_a_brand_only_reference` asserts `indeterminate` parity;
`test_both_paths_report_the_same_assessed_record` asserts `details`-key parity across
`columns_assessed`, `columns_skipped` and `brand_drift_score`, and predates D018. The stale premise
is inherited from D017. It does not overturn D018's conclusion — key parity is not reason-vocabulary
parity — but a reader would otherwise conclude the `details`-key contract has no test.

**Correction 5 — D016 does not reserve anything about #105.** D018 attributes the
"skipped core column ⇒ indeterminate" reservation to "D016/D017." D016 is *The Streak Watch List
Keeps Its Membership and Loses Its Rationale* (#75) and concerns the agent failure-streak list.
The reservation is **D017's**, verbatim: the general "assessed set ≠ offered set ⇒ no verdict"
cross-check is #105. D018's other D017 citation — that an enumerated skip-reason list is deleted
rather than corrected a third time — is correct.

**The must-agree invariant is still false after the fix, on the other half of the input, and #103
does not fix it.** `DRIFT_CONFIG` assigns `ks` to `probability` and `novelty_score`. For a column
constant at the same value in both frames, `ValueDrift(method="ks")` returns a **finite 1.0** — so
that column is still assessed, `total_core` is still non-zero, and the Evidently path still returns
a healthy verdict on frames `_comparable_series` rejects outright, making `_legacy_drift_check`
indeterminate. Widening the predicate does not reach it: 1.0 is finite and, from the returned scalar
alone, indistinguishable from genuine health. Catching it requires inspecting the input frames,
which is exactly the cross-check D017 reserves for **#105**, and it would change a scheduled job's
verdict on live data. **Ruled out of scope for #103; filed to #105.** Every re-invocation of "the
two paths must agree" that this change authored is withdrawn or qualified accordingly; the
pre-existing comment in `_evidently_drift_check` is left as it stands, as #105's to revise.

**One behaviour change adopted from the review.** The `total_core == 0` branch's operator-facing
string said core metrics "could not be **read**". Skipping a non-finite metric makes that branch
newly reachable on an input where every metric *was* read, so the string named a cause that did not
occur — and it is the only report-derived prose that escapes `details` to the operator email, the
run archive and the CI summary, since `columns_skipped` reaches none of them until #104. Reworded to
"were **usable**", with a test pinning it. Deriving the message from `columns_skipped` is #104's,
not this change's.

**Also pinned:** deleting the `columns_skipped` write from the *readability* guard left all 1681
tests green, so D018 §3's claim that "the split is pinned by a negative assertion in the same
change" was half true. The subset relation is now asserted from both sides.

---

## D020: The Test Suite Isolates Agent State Per Test, With a Session Floor Beneath It (#124)

**Date:** 2026-09-23
**Status:** Accepted. Approved at the plan gate, with the `architect` and `pm` reviews of
`.claude/loop/silent-success/issue-124.plan.md` applied.

### Context

D013 names #124 as the structural fix for test runs writing into the real run archive. It describes
that fix as "a session-scoped fixture". This entry records what shipped and where it departs from
that description.

### Decision

Two mechanisms in `tests/conftest.py`:

1. **`_isolate_agent_state`, an autouse fixture scoped per test.** It rebinds
   `agent_settings.state_dir`. Every archive write goes through `StateManager._archive_workflow`,
   which reads `agent_settings.history_dir` at call time, so rebinding the one shared instance
   redirects all of them. It also sets `AGENT_STATE_DIR` for any `AgentSettings()` built during
   the test, and points the `state.state_manager` singleton at an empty state file in the same dir.
2. **`pytest_configure` sets `AGENT_STATE_DIR` to a session temp dir before `src.agent` is
   imported.** The fixture cannot reach how the import-time singletons were built:
   `agent_settings`, whose `__post_init__` creates its state dir, and `state.state_manager`, which
   caches `state_file` at construction and loads it. `Workflow.__init__` falls back to
   `state.state_manager` when no manager is passed. Without the floor, the suite would create
   the real `~/.esg-agent` and load its `state.yaml` into memory.

**Per test, not per session (a departure from D013's wording).** A shared session dir keeps the
suite out of the real archive, but lets one test's archive make a workflow look alive to another
test that reads the archive. That is the defect this epic is about, reproduced inside the suite.
With per-test scope, a test that depends on another test's state fails immediately.

The per-file `history_dir` fixtures stay. In `test_agent_workflows.py`, `test_agent_archive.py`
and `test_agent_state.py` they are the dir each test asserts against. In `test_agent_health.py`
and `test_agent_drift_workflow.py` no test reads them, and their docstrings now say they are
redundant.

Pinned by `tests/test_agent_state_isolation.py`. The floor is pinned by
`test_import_time_singletons_were_built_outside_the_real_state_dir`, which undoes the per-test
patch and inspects the values the singletons were built with.

### What does not change

D012's allowlist of real workflow names in the archive reader stays. It no longer guards against
the test suite, but it still excludes anything else that writes into the directory. #125, the
production `history_dir` creating the directory on read, is untouched: this change only moves
where the suite points.

### Corrections from #139's code review

Recorded as an addendum rather than as edits to the text above, following D019's precedent that an
entry is not rewritten once committed.

1. **Status line.** The plan file it cites lives in the dev loop's local ledger, which is
   gitignored, so the path does not resolve from the repository. The `architect` and `pm` reviews
   are summarised on #124 and PR #139.
2. **Context.** Read "the structural fix for test runs writing into the real run archive" as "the
   structural fix for keeping test runs out of the real run archive".
3. **Decision, item 1.** The fixture does not create an empty state file. It sets the
   `state.state_manager` singleton's `state_file` to a path in the per-test dir and clears the
   singleton's in-memory state. It patches the singleton's attributes rather than rebinding the
   module name, because `workflows.base` imported the object itself and `Workflow.__init__` falls
   back to that reference.
4. **The per-file fixtures paragraph.** Replace it with: the per-file `history_dir` bindings stay
   as the dir their tests assert against. These are the `isolated_history` fixture on
   `TestStepFailureContract` in `test_agent_workflows.py`, the `history` fixture in
   `test_agent_archive.py` (also used by `test_agent_archive_escalator.py`), and an inline
   `patch.object` in `test_agent_state.py::TestStateManager::test_archive_workflow`. In
   `test_agent_health.py` and `test_agent_drift_workflow.py` no test reads them, and their
   docstrings say they are redundant.
5. **What does not change.** Withdrawn: "It no longer guards against the test suite." The
   allowlist excludes anything in the directory written under a name that is not a real workflow,
   and this change removes nothing already there.
6. **Pinning.** Also pinned: `test_each_test_starts_with_an_empty_state_manager_singleton` fails
   if the in-memory reset is removed, and
   `test_workflow_built_without_a_manager_writes_to_the_isolated_dir` fails if the fixture
   rebinds the module name instead of patching the shared object.
7. **Correction 1 is itself corrected.** Its second sentence, "The `architect` and `pm` reviews are
   summarised on #124 and PR #139", is withdrawn: neither carries such a summary. What remains is
   that the cited plan file does not resolve from the repository.

## D021: A Drift Reference Ends Where the Comparison Window Starts, and a Gated-Off EP Check Counts Before It Skips (#97, #96)

**Date:** 2026-09-25
**Status:** Accepted. Approved at the plan gate after `pm` and `architect` reviews.

### Context

#97: `create_reference_dataset()` took `days` only, so the reference always contained the window a
drift check would compare it against, and nothing recorded which window it came from. #96: with
`AGENT_EP_DRIFT_ENABLED=false` the EP check reported `skipped` whether or not EP was making
predictions, and `skipped` does not fail a run (D008 chose the flag over a data gate). #94, the
third issue planned alongside these, shipped with #102 (D017).

### Decision

1. **One window constant.** `DEFAULT_DRIFT_WINDOW_DAYS` in `src/mlops/config.py` is the default
   comparison window for `monitor_drift.py --days`, `DriftMonitor.check_drift`,
   `run_drift_analysis`, the agent runner's `run_monitor_drift`, and the drift workflow's
   `drift_days`. It is also the default number of
   recent days a reference excludes. The two defaults cannot come apart.
2. **The reference window is half-open, `[end - days, end)`,** and `end` defaults to
   `now - DEFAULT_DRIFT_WINDOW_DAYS`. The loaders are called with `days=None`, because either
   loader discards its dates whenever `days` is set. The window is then enforced on each row's
   timestamp. For the file-log source the loader's start is first floored to midnight, because
   it selects whole files by filename date. So the window is exactly `[start, end)` for both
   sources.
3. **The requested window lives in the parquet, as `df.attrs["reference_window"]`,** in JSON
   primitives. A sidecar file was rejected because it can come apart from the data. Explicit
   pyarrow metadata was rejected because it needs a signature change that `attrs` does not.
   `pandas>=2.1` is required because older pandas drops `attrs` on read. A reference with no
   recorded window reports `None` and is never given one inferred from its data.
4. **Overlap is recorded and does not change the verdict.** `reference_overlaps_current` compares
   observed timestamps, so it also answers for a legacy reference, and it is `None` when it could
   not be measured. An overlapping reference is a biased comparison, not a missing one: `degraded`
   would claim drift, and `unknown` would claim no verdict was produced. The drift workflow copies
   `reference_window`, `reference_observed` and `reference_overlaps_current` from the script's
   summary into its context, so they reach its report and run archive. The report prints a note
   when the reference overlaps.
5. **The EP skip counts before it skips.** The flag still decides whether the check runs.
   - Below `DRIFT_MIN_SAMPLE_SIZE` `ep` rows in the drift window, the check stays `skipped`, with
     a nonzero count named in the reason. The default skip reason makes no claim about data.
   - At or above the floor, the verdict is `unknown` and the existing terminal gate fails the run.
   - A count that raised is `unknown` too.

   The floor is reused deliberately. An enabled EP check applies the same floor to the frames it
   loads, so this fires at about the point where enabling the check would give a verdict. It is not
   a second sensitivity setting. The count reads `classifier_predictions` alone. The enabled
   check's loader also joins `articles`, so the two populations can differ where a prediction
   has no article row.
6. **`count_predictions()` raises on failure.** Its neighbour `load_predictions_from_database`
   swallows errors and returns an empty frame. A count that did the same would read as zero rows
   and a clean skip. It runs in-process in the agent, not in a subprocess with a timeout, so it
   uses a connect timeout and a statement timeout, and it does not pool its connection. A database
   that stops answering raises, and so reads as `unknown`.
7. **This adds no vocabulary.** `HealthVerdict.UNKNOWN`'s docstring gains a fourth cause: gated
   off while its subject is producing data. The context keys `ep_verdict`, `ep_error` and
   `ep_skip_reason` are unchanged, and no step was renamed.

### Consequences

- The documented `--create-reference` commands now build a different window than before. That
  change is the fix.
- If EP resumes with the flag left off, every drift run fails until the flag is set, and #75's
  consecutive-failure escalation will fire. That is intended.
- Generalizing this guard to other workflows is #156, and it is not built here.

## D022: Coverage Fields Reach the Summary and Archive as a Record, With None Meaning "Not Recorded or Not Applicable" (#104)

**Status:** architect ruling at the #104 plan gate, 2026-09-25, approved by the human and
implemented in PR #162. Items 3 to 6 were revised by the human on the code-review scope ruling
(see the end of this entry).

### The decision

1. **Record-only.** `columns_assessed`, `columns_skipped`, `columns_missing_from_reference` and
   `metrics_unreadable` travel from `DriftReport.details` into the machine-readable summary, the
   workflow context, the drift report and the run archive. They do not change the verdict. Turning
   partial coverage into a verdict belongs to #105 (D017).
2. **Optional in the summary contract.** They are not in `REQUIRED_SUMMARY_FIELDS` and are not
   type-validated. A rejected summary downgrades the verdict to UNKNOWN, and a record-only field
   must not gate the verdict. This follows D021.4: an absent key reads as `None`.
3. **`None` versus empty.** A field is an empty list or dict only on a path where that
   measurement ran and found nothing. It is `None` where the measurement did not run on that
   path, or was not recorded. So the no-reference, sample-floor and Evidently no-common-columns
   returns, which never reach per-column assessment, carry `None` for `columns_assessed` and
   `columns_skipped`. `metrics_unreadable` is `None` wherever no Evidently metric snapshot was
   produced: the legacy path and those three returns. `columns_missing_from_reference` is `None`
   when no reference exists.
4. **`columns_checked` (the offered set) is carried alongside**, as a separate `OFFERED_KEY`.
   #105's offered-versus-assessed cross-check cannot be computed from the archive without it. It
   is `None` on the legacy path and on the no-reference and sample-floor returns. On the Evidently
   no-common-columns return it is `[]`, because the offered set was computed and is empty.
5. **Values are set per return site. Presence is guaranteed at one choke point.** The values
   depend on the path, so no central default in `DriftReport` sets them. The `print_summary_json`
   emit over the shared constants yields each key whenever a summary is printed. A run that raises
   before printing one produces no summary at all. The workflow starts every classifier's context
   with these keys as `None`, so its archived context carries them on every path.
6. **The DEGRADED drift alert carries the non-empty coverage fields** in its details, so the
   operator who is paged sees when a verdict rests on partial coverage. The console summary notes
   partial coverage on any verdict, UNKNOWN included. A field of an unexpected type is left out of
   both rather than rendered. That is tolerance in rendering, not validation of the contract, and
   it is what keeps a record-only field from failing the run. *(First sentence superseded by D025,
   #140: there is no drift alert. The console-note and rendering-tolerance rules stand.)*

**Approval:** the human approved the plan on 2026-09-25 and ruled that `columns_checked` is included,
to prepare for #105.

**Revised at code review, 2026-09-25 (human decision on the architect's scope ruling).** Round 1
found that item 3 as first written let `columns_assessed=[]` and `columns_skipped={}` stand on
returns that measured nothing. The architect reversed its plan-gate call. The human ratified the
rule in item 3 and the changes to items 4 to 6.

---

## D023: Partial Core Coverage Is No Verdict, on Both Drift Paths (#105)

**Status:** architect review recorded 2026-09-26. **Approved by the human on 2026-09-26:** the
rule applies on both paths, the `min_size` floor on Evidently core columns is accepted, and a core
column missing from the reference stays record-only.

### Architect rulings on the plan

1. **The verdict predicate is a union, not a replacement.** `indeterminate = bool(offered_core -
   assessed_core) or not assessed_core`. "Any offered core column not assessed" alone is vacuously
   false for a brand-only reference, which offers no core column, and would regress
   `test_brand_only_reference_is_indeterminate`,
   `test_reference_with_only_brand_columns_is_indeterminate` and
   `test_both_paths_agree_on_a_brand_only_reference`.
2. **Both paths adopt the rule, and both share the core skip causes.** The paths can agree on
   indeterminacy only if their core skip causes are the same set. So the Evidently path adopts the
   constant-in-both predicate and the per-column `min_size` floor (#94) that `_comparable_series`
   applies on the legacy path. The floor on Evidently is a second live-path verdict change: a window
   whose `novelty_score` falls below the floor after the NaN drop becomes indeterminate.
3. **`brand_drift_score` stays `0.0` when no brand column is assessed.** `None` would raise at the
   `brand_drift_score > threshold` and `max(...)` sites on both paths when no core metric drifted.
   `brand_assessed_count == 0` is the signal that separates 0-of-0 from an honest zero.
4. **A core column missing from the reference stays record-only.** The principle: #105 targets
   *silent* coverage drops. Missing-from-reference is already loud: it is logged, it has its own
   field, and `--create-reference` fixes it. This departs from the issue's literal "if it touches a
   core column, indeterminate" and is put to the human.
5. **A recognised metric with no usable `config.column` is a skip, not an assessment.** It no longer
   enters `columns_assessed` as `"unknown"` or counts toward `total_core`.
6. **One iteration.** If scope had to be cut, the brand-score representation would go first.

**Forward note.** When EP drift resumes, its first windows are likely small and NaN-heavy. Under
this rule they read UNKNOWN rather than as a verdict.

### Code-review round 1 (2026-09-26, human decisions on the architect's scope ruling)

1. **D022 item 3 is amended for one return.** The Evidently path's no-common-columns return now
   carries `columns_skipped` as a measurement: each `brand_*` column the reference lacks is
   recorded as `not in reference`, and the value is `{}` when there is none. That is because the
   brand-against-reference check runs before that return. `columns_assessed` stays `None` there,
   since per-column assessment never ran. Without this, such a column reached no field on that
   return, while the legacy path records it.
2. **The Evidently coverage-incomplete return carries the brand aggregates**
   (`brand_drift_score`, `brand_drifted_count`, `brand_assessed_count`), matching the legacy path.
3. **Deferred to a follow-up issue:** a `brand_*` column constant in both frames is skipped on the
   legacy path ("one category in both frames") but sent to the metric on the Evidently path. So the
   brand denominators can differ between the paths. The path parity in item 2 above covers core
   skip causes only.

## D024: An FP Skip Reason States the Stored Risk Band and the Numbers, Nothing Else (#116)

**Date:** 2026-09-27 · **Context:** architect review of the #116 plan; approved at the plan gate with
the amendment below.

Every FP skip wrote a fixed "High-confidence false positive" reason, whatever the prediction's own
`confidence_level` (stored as `risk_level`) said. Scope is issue fix items 1 and 3 only. Item 2
(routing or queueing medium-band skips) is not taken here and is owned by #166. #142 is related but
different: a random sample of all would-be-skips for measurement, not band-keyed routing.

1. **Key the wording on the stored band, not on the margin to the threshold.** A margin rule needs a
   new "near" width — another cut point for #141 to re-tune. The band keeps the text and `risk_level`
   in agreement by construction. The pipeline does not import the API's band edges.
2. **The text asserts only the band; the printed numbers carry the distance.** Lead phrases from a
   fixed map: `low` → "Likely false positive (low risk)", `medium` → "Uncertain skip (medium risk)",
   `high` → "Below FP threshold (high risk)", anything else → "Below FP threshold (risk band unknown)",
   rendered as `<lead>: probability P < threshold T`. Rejected: "low confidence" (reads as low
   confidence in the skip, the inverse of the band's meaning) and "near threshold" (a distance claim
   the band cannot support). The raw API string is never interpolated. *(Amended by #210: P is
   printed to 3 decimals unless that makes the `<` false, then unrounded (`repr`); a non-finite pair
   is rendered `<lead>: probability P, threshold T`, with no comparison.)*
3. **`skip_reason` is human-readable text, never a filter key.** Consumers filter on `action_taken`,
   `risk_level`, `probability` and `threshold_used`. Historical rows keep the old wording; no backfill.
   This covers any value, including #142's planned `exploration_sample` tag: #142 identifies its
   cohort by `action_taken='continued_to_llm' AND probability < threshold_used`, not by `skip_reason`.
4. **The count of skips not in the `low` band (see the amendment) travels the existing stdout
   channel** into the `daily_labeling` report, as a subset of `Skipped LLM`. No new stored field: the
   eval-calibration stories in `.claude/specs/prd-eval-calibration.md` read `classifier_predictions`
   directly.

**Amendment (human, plan gate, same day):** the count in item 4 is of skips **not in the `low` band** —
medium, high, or band unknown — rather than medium only. A skip threshold above 0.6 is plausible after a
retrain, and a `high`-band or unbanded skip is at least as worth counting as a medium one.

## D025: A Drift-Only Verdict Is Report-Only — No Retrain Recommendation, No Notification (#140, L1a)

**Date:** 2026-09-27 · **Status:** accepted (architect-reviewed; plan approved by the human) · **Issue:** #140
(Story 4 increment L1a of epic #152)

**Context.** `evaluate_drift_results` recommended "Consider retraining affected classifiers" and
`send_drift_alerts` sent a notification saying "Retrain <C> classifier with recent data" whenever a
drift verdict was `degraded`. Drift is a distribution signal, not a performance measure (C5 in `.claude/specs/prd-eval-calibration-architect-review.md`),
and nothing yet measures realized performance (that is L1c, #144).

**Decision (architect review of the L1a plan).**
1. The drift `HealthVerdict` stays `degraded`. No new verdict member: `as_verdict` would recognise
   it, `unresolved` fails only on `unknown`, and `summarize` would count it as checked but in no
   bucket — so `all_checked_healthy` would read **true** on a drifted run, which is #71's class
   (a signal read as healthy). The four published strings (D010) are a second reason.
2. In the `drift_monitoring` workflow, a drift-only `degraded` recommends no retrain and sends
   **no notification** on any channel (email and webhook — "report-only"). The check-failure
   (`unknown`) notification is unchanged. **Out of scope and unchanged:** the opt-in
   `scripts/monitor_drift.py --alert` drift webhook (`src.mlops.alerts.send_drift_alert`), which
   `scripts/cron_monitor.sh` passes when `ALERT_WEBHOOK_URL` is set; the workflow keeps it out
   with `alert=False`. Whether that standalone path should exist is a follow-up.
3. Every non-dry-run return of the alert step carries `drift_not_alerted: [classifiers]` (`[]`
   when none) — the step's record of what it did not notify on. `reason: "drift_report_only"` is
   set only when drift was present and no alert was sent. Whether drift was found is
   `classifiers_with_drift`, written on every run by `evaluate_drift_results`; in L1a the two
   lists coincide, and they diverge once L1c alerts on measured degradation. No `drift_informational` tier field is written: in L1a it would duplicate
   `classifiers_with_drift`, and its meaning would narrow when L1c composes perf × drift. L1c adds
   its own composed outcome field and decides its performance email from
   `verdict_of(fp_performance_verdict)`, never from a derived list.
4. `send_drift_notification` is deleted (its only caller is gone), so the deleted helper cannot be
   re-wired. The guard against re-wiring drift to any `src.agent.notifications` helper is
   `TestSendDriftAlerts.test_drift_sends_no_notification`. `NotificationType.DRIFT_DETECTED` stays.
5. `scripts/monitor_drift.py`'s status line stops saying "consider retraining". Exit codes, the
   summary JSON and `monitoring.py` are unchanged (C5).
6. **Supersedes the first sentence of D022 item 6** (the DEGRADED drift alert carried the coverage
   fields): there is no drift alert to carry them. Its console-note and rendering-tolerance rules
   stand. Partial coverage still reaches the report, the console NOTE and the
   run archive, unchanged. Whether L1c's performance email carries drift coverage is L1c's call.

**Accepted consequence.** After this, no email from the workflow means either "no drift" or
"drift, report-only".
Silence is not "no drift"; `classifiers_with_drift` in the run archive says which. Until L1c, a real
performance regression is not emailed (issue #140 §Risk).

## D026: A Model Version Describes the Loaded Artifact, Not the Registry Pointer (#115)

**Date:** 2026-09-28 · **Status:** accepted (architect-reviewed; plan approved by the human) · **Issue:** #115
(prerequisite of #145, epic #152)

**Context.** `classifier_predictions.model_version` is always `unknown` because nothing produced a
version: artifact configs carry none, `get_model_info()` emitted no `version` key, and
`ModelInfoResponse` declared none (its `response_model` would have dropped one anyway). The
client's error fallback also returned `unknown`.
The issue proposes populating the version from `models/registry.json`. The registry pointer, the
committed artifact and the served model are not the same model: the pointer names v2.5.0, the
committed FP artifact's commit says it was not promoted, and the running API reports a threshold and
metrics matching v2.4.0 (inferred from those values; nothing recorded confirms it — which is this bug).

**Decision (architect review of the #115 plan).**
1. The reported version describes **the artifact the API loaded**. Every registry writer
   (`register_model.py --update-registry`, `retrain.py promote_version`, `promote_model.py`) stamps
   `version` and `pipeline_sha256` into the artifact's config through one helper in
   `src/deployment/versioning.py`, after the registry write, and refuse to write anything when the
   pipeline file is missing. The API reports the version only when `pipeline_sha256` is present and
   matches the joblib it loaded; otherwise `unversioned`. `/model/info` also returns
   `artifact_sha256`. A serve-time lookup of the pointer is rejected: it would replace an honest
   `unknown` with a false version. The hash binds the joblib only, not config fields such as
   `threshold` (#141).
2. Non-version values are constants in `src/deployment/versioning.py`, each with a distinct remedy:
   `unversioned` (register the artifact, then rebuild the image from a tree holding the stamped
   config — `deploy.yml` builds from the committed tree), `unreported` (the API image predates the
   field — rebuild), `unavailable` (the model-info fetch failed, or the FP batch step failed — the
   API call, result handling or the save; such a row's `error_message` says which), `disabled` (FP
   off), legacy `unknown` (never written now). `NON_VERSION_SENTINELS` is exported for #145's queries.
3. A missing version does not fail the pre-filter (that would route every article to the LLM while
   the skip decision does not depend on the version). When the API answered without a usable version
   the pipeline logs one WARNING for the batch; a failed batch is logged by its own warning, and
   `disabled` rows are not warned.
4. The registry pointer is intent, the stamped version is fact. #172 should make the build select the
   artifact the pointer names and fail when `/model/info.version` differs from the pointer. #141
   should take the served threshold from the same artifact whose version is reported, never from the
   pointer at serve time. *(The build half is D034's guard on registered bytes; failing when the
   served version differs from the pointer is #190.)*
5. `model_version` is not a drift column, so this change needs no drift-reference regeneration. The
   standing regeneration rule (`docs/MLOPS.md`, `CLAUDE.md`) is narrowed to the columns the drift
   check reads (human decision at review).

**Accepted consequence.** From merge, the labeling pipeline records `unreported` for the currently
deployed API image, and logs a WARNING on every batch until the API reports a verified version — an
artifact registered with this in place, in an image rebuilt from a tree holding its stamped config
(accepted by the human). A rebuild from the current tree still warns, as `unversioned`, and would
also swap the served model for the unpromoted artifact. Reconciling served vs pointer vs committed artifact, and making the
registry pointer decide what is built and deployed, is #172 — the human's direction is that the
registry must become the source of truth for the deployed model. Narrowing the batch `try` so a
DB-save failure is not recorded as an FP failure is #174.

## D027: The Registry Pointer Decides What Is Built — a Guard on Registered Bytes, Not a Selector (#172 split)

**Date:** 2026-09-29 · **Status:** accepted (architect-reviewed; split and decisions approved by the human) · **Issues:** #172, #175, #176, #177
(epic #152)

**Context.** #172 asked for the registry pointer to decide which FP model is built and deployed. #115
(D026) had shown that the pointer, the committed artifact and the served model are three different
models. #172 tripped the dev loop's size guard because it bundled a forensic investigation, a process
write-up, a build/deploy-path change, doc corrections and two unrelated side bugs. The build-path design
also depends on what the investigation finds.

**Decision (architect review of the scope agent's split).**
1. **Split four ways.**
   - #175 investigates: served/registered/committed for FP and EP, the divergence points, and doc
     corrections.
   - #176 reconciles the pointer with the committed artifact. A human runs it, before any guard lands.
   - #172 is re-scoped to the build/deploy-path guard. Its ACs are finalized and re-reviewed after #175.
     It stays the build-path issue because D026 §4 and the CHANGELOG already name it as that.
   - #177 excludes `failed` FP predictions from drift data, in the shared loader.
2. **A guard on registered bytes, not a per-version selector.**
   - Every registry version written from now on carries `pipeline_sha256`.
   - Registry writers refuse to overwrite an existing version with different bytes. *(Superseded by
     D033 §1: refusal keys on the name.)*
   - No supported build succeeds unless the packaged joblib's sha256 equals the pointer's registered hash
     and the config stamp names the pointer.

   Rejected alternatives:
   - A guard checked only against the config's own stamp makes divergence loud, but lets any bytes pass
     once they are re-registered under the pointer's version.
   - Per-version artifact storage is machinery ("Keep it lean"); git history already holds the bytes.

   This **narrows #172's AC3 wording**, recorded as an issue amendment.
3. **Where the guard lives.**
   - One standard-library function beside `file_sha256` in `src/deployment/versioning.py`.
   - It runs from a `RUN` step in the Dockerfile's builder stage, the one path `docker build`, compose
     and `deploy.yml` share.
   - `registry.json` is copied into the builder only, never the runtime image, because D026 §1 rejected
     a serve-time pointer lookup.
   - CI unit-tests the function and runs it against the committed tree.
   - A local bypass build argument exists for smoke-testing a candidate. It is off by default, and
     `deploy.yml` and compose never pass it.

   *(Built as written in D034, which shares the byte check with `registry.check_pointer_move` and
   has the bypass package the files as they are.)*
4. **One guard for both classifiers.** EP shares the Dockerfile and has the same divergence, so EP builds
   stay blocked until EP is reconciled: in #176 if its registered bytes are recoverable, otherwise in a
   follow-up. *(EP's pointer was retired instead (D029); D034's guard refuses a null pointer by
   name.)*
5. **#172 fixes the paths that move the pointer without changing what is served:**
   - `deploy.yml`'s patch-bump skip is removed for model changes;
   - `model_training.promote_model` passes `--set-production`;
   - `trigger_deployment` passes the pointer.

   #172 changes only these values. Failure handling of those steps stays with #79. *(§5's three
   changes moved to #191 in the 2026-10-08 split, D034; failure handling stays with #79.)*
6. **Post-deploy check.** One reusable script reads `/model/info` and compares it with the pointer.
   `deploy.yml` runs it, and it is documented for use after `docker compose up`. It is treated as an
   architect-triggered assertion change (`.claude/loop.config.md` §2), although `deploy.yml` is dispatched, not scheduled.
   *(Moved to #190 in the 2026-10-08 split, D034.)*
7. **Ordering.**
   - Deploy freeze until #175 closes, because the `deploy.yml` cleanup step deletes older GCR images,
     which are evidence.
   - #141's code lands after #176, preferably after #172, extending its guard.
   - #154 PR1 is independent. PR2's retrain waits for #176, and must not commit
     `models/fp_classifier_*` unless the same PR registers and promotes it.
8. #175's timeline and evidence go in an issue comment. Committed docs get only the invariant and the
   divergence-point list.

**Accepted consequence.** Once #172 merges, a tree whose packaged artifact is not the pointer's registered
bytes cannot build an FP or EP image. That includes EP until it is reconciled. The joblib hash binds the
model bytes, not the `src/fp1_nb` transformer code the pickled pipeline imports.

## D028: Reconcile to the Served Bytes, with a Compat Shim for Pickles That Predate a Transformer Flag (#176)

**Date:** 2026-09-30 · **Status:** accepted (architect-reviewed; approved by the human at the plan gate) · **Issues:** #176, #172, #154
(epic #152)

**Context.** #175 recommended that `fp.production` name v2.4.0, the bytes the local FP container
serves (`aa1e589`). A plan-time check found those bytes do not run under today's code: `FPFeatureTransformer`
gained an `include_negative_context` flag in `14f1e69`, and a pickle saved before it has no such
attribute, so `transform()` raises. Committing the bytes alone would leave `main` building an FP image
that starts, reports healthy, and fails every `/predict`.

**Decision.**
1. **Reconcile to v2.4.0**, not v2.5.0. Committing v2.5.0 would change the model the labeling
   pipeline receives on the next rebuild, which is a model decision rather than a reconciliation.
2. **Backward-compat `__setstate__`** on `FPFeatureTransformer` sets `include_negative_context = True`
   when a pickle lacks it. The value is hard-coded, not read from the `__init__` default, so a later
   default change cannot alter legacy pickles. It stays while any registered FP version that may be
   rolled back to predates `14f1e69`; the human keeps those as rollback targets. Rejected: per-use-site `getattr` (misses `get_params`/`clone`/`repr`) and a
   post-load patch in `src/deployment` (couples the deployment layer to `src/fp1_nb` internals).
3. **Re-stamp with the existing tooling**, then restore the v2.4.0 entry's original `created_at` by
   hand; the entry's diff is otherwise additive. The v2.4.0 registry entry carries no hash. Recording
   it is proposed to #172 (handoff comment), as a one-off backfill of an existing entry allowed only
   when it equals the config stamp's hash; #172's re-review decides. *(Settled by D033 §6: backfilled
   by hand in #189.)*
4. **A committed-tree test** checks the FP config stamp against the pointer and the joblib hash (EP
   `xfail(strict)` until #180 lands), and loads the committed artifact and compares its
   probabilities with golden values captured from the running container (evidence on #176).
   Replacing the first half with #172's guard is proposed to #172; the second half is not proposed
   for replacement, because the guard D027 describes binds bytes, not code. *(Done in D034: the stamp
   half is a guard call on the committed tree; the load-and-predict half stays, with probabilities
   keyed by version.)*

**Consequences.** This is the first demonstrated instance of D027's accepted consequence: the joblib
hash binds the model bytes, not the `src/fp1_nb` code the pickle imports. With the pointer at v2.4.0,
`retrain.py`'s default (`--minor`) next version is v2.5.0, an existing entry that `promote_version`
overwrites before dispatching a deploy. `retrain.py` cannot name a version, so until #172 an FP model
is not promoted through it (freeze extension on #176). *(The overwrite is fixed by D033 §3; the
freeze's remaining reasons are in docs/DEPLOYMENT.md.)*

## D029: Retire the EP Pointer While EP Is on Hold — Clear the Pointer, Keep the Record, Delete the Unfit Artifact (#180)

**Date:** 2026-10-01 · **Status:** accepted (architect-reviewed; approved by the human at the plan gate) · **Issues:** #180, #172, #175
(epic #152)

**Context.** #175 found that EP v1.0.0's bytes (LR_tuned) are not in git history or the local MLflow
artifacts. The committed `models/ep_*` is a different model: an SVM from `2a14794`, committed as "not
promoted", with test F2 0.46. Three routes could ship it: a `deploy.yml` dispatch with `classifier=ep`
or `all` (the default), `scripts/deploy_cloudrun.sh ep|all` (builds from the working tree), and
`docker compose up -d` (the service had no profile). The human chose option (b) on #180: register
nothing until EP is retrained.

**Decision.**
1. **Clear `ep.production` and nothing else.** The v1.0.0 record and its metrics stay as the reference
   for a retrained EP.
2. **Delete all nine `models/ep_*` files**, not only the deployable pair.
   `models/ep_training_config.json` is the SVM recipe, and `scripts/train.py --classifier ep` reads it
   from `models/` and writes the deployable pair back to the paths the Dockerfile copies.
3. **Put `ep-classifier-api` under a compose profile (`ep`)**, so the documented `docker compose up -d`
   neither builds the unfit model nor fails on the deleted files. The service definition is kept for
   a retrained EP. Rejected: commenting the service out, which leaves a block that goes stale.
4. **Pin the artifact check against what git tracks** (the index; HEAD in CI), not the working tree.
   The test compares the whole `registry["ep"]` dict, read from the working-tree
   `models/registry.json`, and checks that no tracked file under `models/` starts with `ep_`, in the
   same listing that must contain `models/registry.json`. A local notebook or `train.py` run writes
   `models/ep_*` but not the registry, so it must not turn the suite red, and the risk of building
   from the working tree is already #172's.
5. **Document, do not fix, the null-pointer comparison.** With no pointer, `retrain.py` fails open
   (`compare_versions(None)` returns an improvement) and `model_training` fails closed. So nothing
   compares a retrained EP with v1.0.0. Owner: #172, chosen by the human (handoff posted on #172).
   `retrain.py`'s training step exits before training today (#186); fixing #186 first would make its
   fail-open reachable. *(The rule moved to #191 in the 2026-10-08 split, D034.)*

**Consequences.** EP image builds fail at `COPY` until an EP artifact is in the tree; requiring that
artifact to be registered is #172's guard. *(Since D034, EP builds fail at the guard's null-pointer
refusal, whatever EP files are present.)* This is consistent with D027 §4. A dispatch with the default
`all` reports a failed `deploy-ep` job; FP still deploys, because `deploy-fp` does not depend on it. The
squash commit body names `2a14794` so the files can be recovered.

## D030: Label Provenance Is Derived in Its Own Module, from the Writer's Stored Evidence Where It Exists (#154 PR1)

**Date:** 2026-10-15 · **Status:** accepted (architect-reviewed; approved by the human at the plan gate) · **Issues:** #154, #192, #143, #144, #146
(epic #152)

**Context.** #154 PR1 makes the FP export exclude classifier-only negatives and, after #182, skips that
never judged whether a brand is sportswear. #154's design (D-9.1) put the provenance predicate in
`src/data_collection/database.py` and named four sources: `llm`, `pre_classifier`, `fp_classifier`,
`human`. Reading the writers found two more channels. `skipped` rows can carry a reason no pipeline
version writes: `fix_label.py` changes the status but never `labeling_error`, so a row moved by hand
keeps no reason or the old one. And `cleanup_false_positives.py` writes `false_positive` with an
`Auto-detected:` reason from a keyword sweep. Separately, `src/labeling/__init__.py` imports the whole
labeling stack (labeler, embedder, reranker), and `src/data_collection/` imports nothing from it.

**Decision.**
1. **The predicate and the latest-prediction query live in `src/data_collection/provenance.py`**, not in
   the `Database` CRUD class. `latest_prediction_subquery(classifier_type)` is a composable subquery,
   so #144 reuses it rather than writing its own.
2. **The skip-reason, FP `action_taken` and cleanup-script reason strings are constants in
   `src/data_collection/models.py`.** `pipeline.py` and `cleanup_false_positives.py` import them. Stored
   rows match only by text, so the stored strings are unchanged and a test pins them.
3. **Where the writer stores evidence, the source rests on it.** For `skipped` rows, `llm` is claimed
   only for the exact pipeline-written judged reason; any other reason is `unattributed` (kept, and
   counted separately), the unjudged reasons give `unjudged`, and the keyword sweep's
   `false_positive` rows give `rule`. `unjudged`, `rule` and `fp_classifier` form
   `EXCLUDED_BY_DEFAULT`, which the export reads, each with an `--include-*` flag. "No sportswear
   brand ESG content" is in the unjudged set: today's pipeline cannot write it (an empty
   `brand_analyses` and an all-non-sportswear reply both return first), and listing it keeps it from
   ever counting as a judged positive. *(Control flow amended by D032, #192: `dispose_reply` has no
   branch that writes it; the reason stays in the unjudged set.)*
4. **`fp_classifier` needs the skip to still be the label's writer.** A `false_positive` is
   classifier-only when its latest FP prediction is `skipped_llm` **and** its stored reason equals that
   prediction's `skip_reason`, which is what the pipeline stores on an FP skip. An LLM relabel with the
   pre-filter off and no novelty score writes no new prediction, so the skip stays latest while the
   reason changes; such a row is `llm`. (Amended after code review round 1, approved by the human.)
5. **Where the writer stores no evidence, the source is inferred, and says so.** For `false_positive`
   and `labeled` rows, `llm` (or `pre_classifier` with no FP prediction) is inferred from the FP
   prediction alone, so a status moved by hand reads as `llm`. `fix_label.py` changes the status and
   never the reason, so nothing distinguishes the two until #143's audit log records hand moves.
   `pre_classifier` means no FP prediction is recorded: before the FP classifier existed, or labeled
   with the pre-filter off and no novelty score. A `skipped` row whose latest FP action is
   `skipped_llm` goes through the reason rule rather than being called `human`: another path (the
   relabel in §4) leaves the same state.
6. **Human rulings with no audit log are an id → ruled-status mapping** (`HUMAN_RULINGS`, from #182's
   comments), honored only while the article still has the ruled status. #143 backfills it and deletes
   it. `human_verified_ids` takes `(article_id, status)` pairs; it takes a session when #143's and
   #146's sources, which need a query, join it (a deviation from the approved plan, accepted by the
   human). D-9.3's `review_session_sample.was_confirmed` carve-back moves to #146, since its table does
   not exist yet (issue amendment approved by the human).
7. **An FP `action_taken` the constants do not name fails the export**, naming the value and the
   article. A non-zero exit is what the `model_training` workflow's export step records as a failed
   export.
8. **The export's rows are ordered by article id.** The splits assign rows by position
   (`train_test_split(random_state=42)`), so an unordered query would split the same data
   differently from one export to the next.
9. **The owner-attested cutoff is a tier, not a source.** `--attested-before` keeps classifier-only
   negatives skipped before the date with `label_source: fp_classifier` and an `attested_cutoff` field.

**Rejected.** An allowlist of positives (drops the `skipped` rows most likely moved by a human);
treating `unattributed` as `llm` (for a row moved from `false_positive`, the LLM said the opposite) or
as `human` (overclaims); a data file for the rulings (`data/` holds run output).

**Consequences.** The FP export's positive class is now the labeled rows, the judged skips and the
unattributed skips, plus the human rulings whose ruled status is `skipped` or `labeled`; rulings of
`false_positive` are negatives. Whether #192's backfill must land before #154 PR2's retrain is read
from the export's by-source report. *(Superseded by D031: #154 PR2 waits for #192's backfill
unconditionally.)* The splits read `data/fp_training_data.jsonl`, so the exclusion
reaches them only when the export is written there. The registry's recorded production metrics were
measured before the exclusion, so the first retrain compares like-for-like in #154 PR2, and the
general rule for a promotion's baseline is #191's.

## D031: #154 PR2's Retrain Waits for #192's Backfill, Not for a Positive-Count Test (#154, #192)

**Date:** 2026-10-16 · **Status:** accepted (human decision, after a pm consult) · **Issues:** #154, #192, #152, #189, #172 · **Supersedes:** the sentence in D030's Consequences beginning "Whether #192's backfill must land before #154 PR2's retrain"

**Context.** D030 left the ordering of #192's backfill against #154 PR2's retrain to the export's
by-source report: if excluding unjudged skips left too few positives, the backfill would land first.
Unjudged skips are the "sportswear, no ESG" part of the positive class, so excluding them changes the
class's composition whether or not the remaining count looks adequate.

**Decision.** #154 PR2's retrain waits for #192's backfill unconditionally. PR2 promotes, so it also
waits for #189 and for #172 (D028). #192 is next in #152's build order (2026-10-16 amendment).

**Alternatives considered.** Keep a measured test, keyed on the unjudged share of would-be positives
with a human-set cut-off. Not taken: the slice's absence is the concern, and a cut-off would add a
number to maintain without changing the likely outcome.

**Consequences.** PR2 trains once, on re-judged data, and its like-for-like comparison is taken
once. The D028 freeze on FP promotion lifts no later than before: #189 can be built while #192's
backfill runs.

## D032: An Omitted Brand Is Unjudged; Reply Disposition Is Article-Level, Prompt-Independent and Needs No Schema Change (#192 PR1)

**Date:** 2026-10-16 · **Status:** accepted (architect-reviewed; approved by the human at #192's plan gate) · **Issues:** #192, #154, #182

**Context.** #192 AC1 asks that the stored record distinguish a sportswear brand judged to have
no ESG content from a brand nobody judged. The FP export trains per article: `is_sportswear`
comes from `articles.labeling_status`, and `brands` is the whole `brands_mentioned` list.

**Decision.**
- The distinction lives in the article's skip-reason literal. It needs no per-brand records and
  no migration.
- A negative needs every sent brand judged non-sportswear. A reply that is all non-sportswear and
  leaves out a sent brand is `skipped` with `SKIP_INCOMPLETE_JUDGMENT` ("Some brands not judged;
  the rest not sportswear"), which is in `UNJUDGED_SKIP_REASONS`.
- The disposition is one pure function, `dispose_reply` in `src/labeling/disposition.py`, shared
  with #192 PR2's eval.
- It applies under every prompt version, because v1.10.0 itself instructs the model to omit
  sportswear brands with no ESG content. A `judges_every_brand` gate on the prompt config was
  considered and not taken.
- Brand matching is strip plus casefold (`normalize_brand`), with no alias table: a name the reply
  spells differently counts as left out, which fails safe to unjudged. Returned brands that were
  never sent are logged and their verdicts still count.
- An analysis that sets no `is_sportswear_brand` and has no applicable category states no verdict
  (the reply model defaults the field to true), so it counts as left out. Changing the default to
  `None` was rejected: `save_brand_labels` and the migration eval read the field by truthiness.
  (Added after code review round 1, approved by the human.)

**Consequences.**
- Per-brand persistence of judged-no-ESG brands waits for the ESG multi-label work.
- Duplicate brand entries in a reply are not collapsed, as before this decision (#201).
- `src/migration_eval/compare.py` and `scripts/eval_model_migration.py` keep their two-way outcome;
  #192 PR2's eval calls `dispose_reply`. Storing the incomplete-reply count in `labeling_runs` is
  decided in #192 PR2.
- From merge, replies that are all non-sportswear and leave out a brand are stored as unjudged
  `skipped` instead of `false_positive`, before any prompt promotion. Rows already stored on that
  path keep their status until a relabel.
- #192 takes prompt version v1.11.0; the prompt changes planned under #122 move to v1.12.0.

## D033: Registry Versions Are Immutable by Name; the Pointer Moves Alone; Numbering From the Highest Version (#189)

**Date:** 2026-10-18 · **Status:** accepted (architect-reviewed 2026-10-17; approved by the human at #189's plan gate) · **Issues:** #189, #172, #176
(epic #152)

**Context.** D027 §2 asked that every registry version carry `pipeline_sha256` and that writers refuse
to overwrite a version with different bytes. Before #189 no entry recorded a hash, and every writer
could rewrite an existing entry: `register_model.py --update-registry` with no check, `promote_model.py`
behind an `Overwrite? [y/N]` prompt, and `retrain.py`, which numbered the next version from the
pointer. With the pointer at `v2.4.0`, `retrain.py`'s default next version was `v2.5.0`, which is
registered. Rewriting an entry loses the record of which bytes the version named, and with it the
rollback target. #172's build guard needs a recorded hash to compare against. #189 was split from
#172 to provide it.

**Decision.**
1. **A version name is immutable.** Every registry writer refuses a name already in the registry,
   whether or not its entry records a hash. This replaces D027 §2's "refuse to overwrite an existing
   version with different bytes": the bytes behind a hashless entry cannot be compared, so the rule
   keys on the name. A name that is not canonical `vMAJOR.MINOR.PATCH` (ASCII digits, no leading
   zeros, MAJOR at least 1) is refused too: one unparseable name would break numbering for every
   writer, and a second spelling such as `v02.4.0` would register another key for `v2.4.0`. `v0` is
   refused because nothing uses it (the human's call). The refusal comes before any side effect
   (before files are copied into `models/`, before training, and with `--update-registry` before
   MLflow registration) and names the next free version for the caller's own bump;
   `promote_model.py`, which has no bump flag, names the next minor.
2. **One writer.** `write_version` in `src/deployment/registry.py` is the only code that writes a
   registry entry. It hashes the joblib once and writes the hash into the entry as `pipeline_sha256`
   and into the config stamp, so the two cannot differ (D026). It checks the name again on the
   registry it loads, which narrows, and does not close, the window after a caller's check; saves the
   registry; and only then stamps the config (D026 §1). If the stamp fails after the save, the name is
   spent and, with `set_production` (always the case in `retrain.py`), the pointer has already moved
   to a version whose config is not stamped; recovering is a hand edit.
3. **Numbering starts from the highest registered version**, not the pointer, in one shared function
   (`next_version`). `retrain.py` and `register_model.py` number with it; `promote_model.py` takes
   the version from the caller and uses it only to name the next free version in a refusal.
4. **The pointer moves alone.** `promote_model.py --version <vX.Y.Z> --pointer-only` sets `production`
   to an existing version without rewriting its entry or re-stamping the config. It refuses an
   unknown version, an entry with no recorded hash, a joblib in `models/` whose hash differs from the
   entry's, and a config stamp that does not name the version with that hash. The hashless refusal
   and the stamp refusal both go beyond #189's AC5, and both were in the plan the human approved. The
   stamp refusal was put to the human by name and kept, because a move that left the stamp naming
   another version would fail the committed-tree test
   (`tests/test_committed_model_registry.py::test_committed_config_stamp_names_the_pointer_and_hashes_the_joblib`)
   and #172's build guard (D027 §2–3) once it exists. The check is one function, `check_pointer_move`.
   Whether #172's guard reuses it is #172's call: reusing it would amend D027 §3, which places the
   guard beside `file_sha256` in `src/deployment/versioning.py`, a module `registry.py` imports.
   *(D034: the check moved into `versioning.py` as `check_registered_bytes`, which
   `check_pointer_move` calls, so D027 §3 holds as written.)*
5. **A hashless version cannot be rolled back to, at two layers.** The tooling refuses the move now
   (§4). Any other route, such as a hand edit of `production`, is for #172's build guard (D027 §2–3)
   to block. A
   version's hash is recorded **through its own reconciliation**: a one-off hand edit of that one
   entry, with its own byte evidence and its own D-entry. No tool path writes a hash into an existing
   entry.
6. **FP `v2.4.0`'s hash is backfilled once, by hand**, settling what D028 §3 left to #172's
   re-review. The edit adds only `pipeline_sha256` to `fp.versions["v2.4.0"]`. It was allowed because
   the entry had no hash, the config stamp names `v2.4.0`, and the stamp's hash equals the committed
   joblib's, the joblib at `aa1e589` and the served container's (#176's evidence).

**Rejected.**
- Refusing only when the bytes differ (D027 §2's wording): a hashless entry's bytes cannot be checked.
- Allowing a pointer move to a hashless version and leaving it to #172's guard: the tooling would
  write a pointer the guard then refuses to build.
- A tool path for backfilling an existing entry's hash: it would be a way to rewrite a version.
- Switching `retrain.py`'s display-only `SemanticVersion` parser to the strict one: no registry write
  reads it.

**Consequences.**
- Until each is reconciled, the tooling refuses a pointer move to any version registered before #189
  other than FP `v2.4.0`.
- The tooling assumes one writer at a time; nothing locks the registry, and concurrent writers are
  unsupported. `write_version`'s second check narrows the window after a caller's check without
  closing it. `retrain.py`'s `promote_version` copies the artifact into `models/` before
  `write_version` runs, so a writer that takes the name in between leaves `models/` holding bytes the
  registry does not record under it. `move_pointer` saves the registry it loaded, so an entry added
  in between is lost. Locking was not taken.
- `register_model.py` without `--update-registry` still logs an MLflow run under an existing name.
  The registry is not written, and the message says the run's bytes may not be that version's: the
  registry, not MLflow, is the record.
- `retrain.py`'s deploy dispatch and the paths that move the pointer without changing what is served
  stay with #172. *(Corrected by D034: the dispatch is #190's, the pointer-moving paths #191's.)*

## D034: The Build Guard Refuses Anything but the Pointer's Registered, Stamped Bytes; It Does Not Bind Committed State (#172)

**Date:** 2026-10-18 · **Status:** accepted (architect-reviewed 2026-10-18; approved by the human at #172's plan gate) · **Issues:** #172, #189, #190, #191, #180
(epic #152)

**Context.** D027 §2–3 asked for one standard-library guard, run in the Dockerfile's builder stage, so
that no supported build packages anything but the registry pointer's registered bytes. #189 (D033)
made every new entry record `pipeline_sha256` and backfilled FP `v2.4.0`'s, so the guard has a hash to
compare against. #172 was split again on 2026-10-08: the post-deploy check went to #190 and the
promotion paths to #191.

**Decision.**
1. **The guard.** `check_build_artifact` in `src/deployment/versioning.py` refuses, by name: a
   classifier whose `production` is `null`, before it looks at any file (so EP artifacts in `models/`
   never make EP buildable by a supported build, D029); a pointer with no registry entry; an entry
   with no `pipeline_sha256`; a joblib whose sha256 differs from the entry's; a config not stamped with
   the pointer's `version`; a missing `production` key or a malformed registry; and a missing,
   unreadable or malformed file. Each refusal after the pointer is read names it and what was found.
2. **Beyond AC1, kept by the human:** the guard also requires the stamp's `pipeline_sha256` to equal
   the entry's. Without it an image could pass the guard and report `unversioned`
   (`BaseClassifier._verified_version`).
3. **D027 §3 holds as written.** The byte check for a named version (entry hash, joblib, config
   stamp) is one function, `check_registered_bytes`, in `versioning.py`. Both `check_build_artifact`
   and `registry.check_pointer_move` call it, so a pointer move is allowed exactly when the build guard
   would then pass on those files. The check moved down into the guard's module; the guard did not move up into
   `registry.py`. #189's reading, that reusing its check would amend D027 §3 (D033 §4), was considered
   and not taken. One exception, `ArtifactRefused` (a `ValueError`), serves both;
   `check_pointer_move` re-raises it as `PointerMoveRefused`.
4. **How it runs.** The builder runs the file by path under `python -I` (exit 0 build, 1 refuse, 2
   usage), so it imports nothing from `src` and none of `src/deployment/__init__.py`'s ML imports. It
   runs after `uv sync` and before the dependency-detection step that may download models, and
   detection reads the guarded config.
5. **What the builder copies.** `models/registry.json` and the classifier's two artifact files, named,
   with bracket globs so an absent file matches nothing and the build reaches the guard's refusal.
   Not the whole `models/`, so other files there do not invalidate the build cache. A change to any of
   the four guard inputs (`registry.json`, the two artifacts, `versioning.py`) re-runs the guard and
   every step after it, the price of the guard-before-detection order in §4 (kept by the human at
   review, 2026-10-19). The runtime
   stage copies the two checked files with `COPY --from=builder`; `registry.json` is never in the
   runtime image (D026 §1).
6. **The bypass packages the files as they are** (human ruling on an AC4 reinterpretation, recorded on
   #172). `SKIP_MODEL_GUARD=true`, exactly, skips the guard; any other value runs it. Such an image
   reports the version its config is stamped with only when the stamp's hash matches the packaged
   joblib (as a registered version's files are), and `unversioned` otherwise. AC4's "reports `unversioned`" is read as "claims no version it does not
   have". Smoke tests use another image name and port, never `docker compose build`, which would
   replace the image the labeling pipeline calls.
7. **`deploy.yml`'s "Verify model file exists" steps are deleted**, not kept beside the guard.
8. **Served probabilities are keyed by version.** In the promotion PR, build the guarded image from the
   promotion tree, send the four recorded articles to its `/predict/batch`, record the values under
   the new version in `tests/test_committed_model_registry.py`, and post the request and response on
   the issue (as on #176). A new version has no served container yet, so the guarded image is the
   source. Old versions' values are kept for rollback; a pointer with none recorded fails by name.
9. **Where #172's comment proposals went.** 2a (dispatch only when the built ref holds the pointer's
   bytes): unnecessary under #190's fail-on-mismatch; the gap stays open until #190 lands, latent while
   `retrain.py` exits before training (#186). 2b (`retrain.py`'s patch skip) and the no-production
   rule: #191. The post-deploy smoke prediction: #190. `promote_version`'s existence refusal: done in
   #189.

**Rejected.**
- **Binding committed state** (#172 comment of 2026-09-30, item 1). A git-cleanliness or committed-blob
  check would need `.git` in the build context or a second enforcement point outside the Dockerfile,
  contrary to D027 §3. A locally registered, uncommitted pointer and artifact agree with each other,
  so what remains is a reproducibility gap, not a wrong-model risk. `deploy.yml` builds the committed
  tree.
- Stripping the stamp under the bypass so it always reports `unversioned`: it would hide a registered
  version's true identity.
- Copying the whole `models/` into the builder: any notebook output written there would invalidate
  the guard's layer and every layer after it. (Naming the two files without bracket globs was also
  rejected: a missing file would fail at `COPY` instead of at the guard's refusal by name.)
- A test that the deleted `deploy.yml` step stays deleted: it pins an absence nothing reintroduces.

**Consequences.**
- No supported build packages unregistered bytes. EP builds fail at the guard's null-pointer refusal
  until a retrained EP is registered and promoted; that change also updates
  `tests/test_committed_model_registry.py`'s EP test and `RETIRED_EP_REGISTRY`.
- **Correction to D033's last Consequence:** `retrain.py`'s deploy dispatch is #190's, and the paths
  that move the pointer without changing what is served are #191's, not #172's.
- The guard binds the joblib's bytes and the config stamp, not the code the pickle imports (D028) or
  the config's `threshold` (#141). *(D035 adds the threshold.)*
- A main that agrees with itself passes the guard even when a local promotion was never pushed; #190
  is what fails that deploy.

## D035: The Registry Entry Binds the Served FP Threshold; the LLM-Skip Threshold Derives From the Served Model, With an Override on Purpose (#141)

**Date:** 2026-10-19 · **Status:** accepted (architect-reviewed 2026-10-19; approved by the human at #141's plan gate) · **Issues:** #141, #166, #142, #176
(epic #152)

**Context.** `pipeline_sha256` binds a version to its joblib only, so the threshold in the artifact
config, which decides the API's `is_sportswear`, could change without the build guard (D034) or any
test noticing (#176's acceptance gate, handed to #141). Separately, the labeling pipeline decides LLM
skips with `FP_SKIP_LLM_THRESHOLD` (`src/labeling/pipeline.py`), a value set by hand in the
deployment's environment and unrelated to the model being served. fp3
(`src/fp3_nb/threshold_optimization.py::find_optimal_threshold`) picks the highest threshold that
still reaches recall ≥ `TARGET_RECALL` and saves it as the config's `threshold`; that is the boundary
below which articles do not reach the LLM. #166 and #142 both need the relation between the two
thresholds stated.

**Decision.**
1. **The registry entry binds the model threshold.** `check_registered_bytes` (D034 §3) also
   refuses unless the config's `threshold` is a finite number (not a bool) and equals the entry's
   `threshold` exactly. The build guard and pointer moves both run it. The served threshold still
   comes from the loaded config at serve time (D026 §4).
2. **Writers record the config's threshold.** `write_version` reads the threshold from the config it
   stamps, refuses a config without a numeric one before anything is written, and records it in the
   entry at full precision, replacing any value the caller passed. `register_model.py`
   (`--update-registry`, before MLflow), `promote_model.py` and `retrain.py`'s `promote_version`
   (before the copy into `models/`) refuse such a config before their own side effects.
3. **FP `v2.4.0`'s entry threshold is reconciled to full precision** (a one-off hand edit, approved by
   the human at #141's review, like #189's hash backfill under D033 §5–6). `v2.4.0`'s entry read
   `0.4911`, its config's `0.4911488614341085` rounded to 4 places (the precision `register_model.py`
   and `promote_model.py` recorded before #141). Evidence: that config is stamped `v2.4.0` with
   the entry's `pipeline_sha256` (the build guard passed on it before the edit), and its threshold
   rounded to 4 places is the entry's value. The entry now records `0.4911488614341085`, and its
   `notes` say so. `v2.4.0` is the only entry that records a `pipeline_sha256`, so it was the only
   one the check could reach; any other version registered before #141 is reconciled, threshold
   included, by its own hand edit before it can be promoted (D033). With no rounded entry left in
   reach, the match is exact, with no tolerance.
4. **The LLM-skip threshold derives from the served model by default.** The pipeline applies the
   per-result `threshold` the FP API returns, read from the same loaded artifact as the probability
   (D026 §4), so a retrain carries its fp3-tuned value to production with no hand edit.
   `FP_SKIP_LLM_THRESHOLD` becomes an optional override for deliberate departures. `threshold_used`
   records the value applied. The code default 0.5 applies only where no served threshold exists (a
   failed batch, whose `threshold_used` is NOT NULL). #141 PR2 implements this paragraph; until it
   merges, the pipeline still applies the environment value.
5. **#166's medium-band routing is an override** (lowering the skip threshold), so `threshold_used`
   records it and #142's cohort predicate `probability < threshold_used` excludes such rows by
   construction. #142 should key or filter its realized-recall baseline on `threshold_used`.
6. **A pointer move does not move an override.** Whoever promotes a model re-checks any override set
   against the new model's threshold; #141 PR2 is to document that step in `docs/MLOPS.md`. No
   tool checks it.

**Rejected.**
- **An operating point independent of the model, as a committed literal** (the plan's first fork B).
  It is the hand-maintained value the issue describes, and fp3 already tunes the skip boundary.
- **A second operating point tuned by fp3 and versioned with the artifact.** Its objective is
  undefined (`TARGET_RECALL` is already the knob), and under D033 every change to it would need a new
  model version, which works against #166.
- **The pipeline reading the registry pointer at labeling time.** The pointer records intent, not the
  served artifact (D026 §1, §4).
- **fp3 writing the value into the environment file.** It keeps the value out of git.
- **A committed-tree test pinning the threshold value** (the human's 2026-09-30 decision on #176): the
  existing guard test on the committed tree checks the relation instead.

**Consequences.**
- A hand edit of both the entry and the config is caught only by review (D033's immutability is a
  rule, not a lock).
- Once #141 PR2 merges, `prediction` (`is_sportswear`) and the skip decision agree whenever no
  override is set; with one set they may disagree between the two thresholds, by design.
- Out of scope: the unused `default_threshold` constants in `src/deployment/config.py`, and
  `BaseClassifier`'s 0.5 fallback for a config without a threshold, which a supported build can no
  longer reach.
- After #141 PR2 merges, the owner removes the override from the production environment.

**Amendment (#141 PR2 code review, 2026-10-20, approved by the owner).** Recorded as an addendum,
per D019's precedent that a committed entry is not rewritten.
- **Where the override is checked.** A set `FP_SKIP_LLM_THRESHOLD` outside 0 to 1 is refused when a
  `LabelingPipeline` is built (`check_fp_skip_threshold`), not when the settings load. The plan put
  the check at load, which is import time: the agent imports `src.labeling` through `exit_codes`, so
  a bad value would have stopped every agent workflow, `run_audit` included. That is the import-time
  failure #75's scope ruling reversed (`run_audit.py`). A non-numeric value still fails at import, as
  every numeric labeling setting does; #211 is the follow-up for that coupling.
- **§4's failed-batch case is wider than "no served threshold exists".** The batch's exception
  handling also covers saving each prediction, so a batch that raises after the API answered records
  every article as `failed` with the override or 0.5, although a served threshold existed. #209 is the
  follow-up.
- **The served threshold is checked to be finite, not to be within 0 to 1** (§1's check). A
  registered threshold outside that range fails open, as a failed batch. #208 is the follow-up.

## D036: A Labeling Prompt Is Promoted Only After a Contrastive Evaluation Judged Against Criteria Fixed Beforehand (#192)

**Date:** 2026-10-20 · **Status:** accepted (architect-reviewed 2026-10-20; approved by the human at #192 PR2's plan gate) · **Issues:** #192, #4, #122
(epic #152)

**Context.** Prompt v1.11.0 (#192, D032) changes what a reply contains (every brand judged) and one
decision rule (product articles). The existing tool, `scripts/eval_model_migration.py`, compares a
fresh call with stored labels and reduces each article to labeled or `false_positive`
(`src/migration_eval/compare.py`), so it cannot see v1.11.0's main effect: replies that judged no
brand becoming judged. #122's v1.12.0 needs the same check.

**Decision.**
1. A labeling prompt version is promoted (`prompts/labeling/registry.json`'s `production`) only after
   `scripts/compare_prompts.py` labels the same articles fresh under the baseline and the candidate,
   with the same model, and each reply's outcome comes from `dispose_reply` (D032).
2. Criteria, fixed before any result exists: no parse failures; no reply at `max_tokens` (a truncation
   stops the promotion; raising `max_tokens` is a separate decision); candidate every-brand
   compliance at least 95%; each stability case consistent across its repeats or explained; each
   Product-article case on its expected side or the miss explained; a human reads every
   labeled→non-labeled and non-labeled→labeled transition and every per-brand sportswear flip; the
   unjudged rate is reported for both versions. *(Amended by D040 §4: case files may be repeated
   and may rule sentiments, and a candidate may add criteria of its own, fixed in its decision
   before its run.)*
3. Freeze: the system and user prompt hashes promoted are the hashes evaluated, and a text change
   after the run needs a new run. A candidate's text may be edited in place only while no
   `labeling_runs` or `brand_labels` row records its version. *(Amended by D037 §6: a version's
   reply schema hash is frozen with its prompt hashes.)*
4. The script refuses equal versions, a version that does not load, and a labeler that fell back to
   the hardcoded prompt, before any call: `ArticleLabeler` otherwise logs a warning, labels with the
   hardcoded fallback prompt and reports its version as `legacy`. It also refuses a run whose
   worst-case cost exceeds `--max-cost`, before any call.

**Amended 2026-10-21 (#212, PR #217; architect-reviewed).** The harness also compares two calls
(models, or one model at two efforts) under one prompt version; §1's "with the same model" holds
for a prompt contrast. §4 becomes: the script refuses two sides that are equal or that differ in
both prompt and call, and a model with no entry in `LABELING_MODELS`. §2 gains one criterion: no
refusals, or each one read and explained. A refused reply is `failed`, which leaves it out of
compliance and the newly-labeled rates, so without the criterion refusals would raise the
candidate's figures. The noise floor counts articles stored under the baseline's prompt version
and model.

**Rejected.**
- **Extending `eval_model_migration.py`.** Its stored-label baseline, single prompt version and
  two-way outcome would each need replacing. The new comparer reuses its pure category and
  sentiment comparison (`effective_decision_from_analysis`, `compare_article`).
- **Promoting in the same PR as the harness.** The harness is reviewed before its numbers are
  trusted; a report that sends the candidate back still lands the tool.

**Consequences.**
- A promotion costs one eval run and a human read of its transitions. The named cases
  (`prompts/labeling/eval_cases/`) are reusable for any candidate; their expected verdicts follow
  v1.11.0's Product-article rule and are re-read if that rule changes.
- `labeling_runs.incomplete_replies` (migration 008, NULL on earlier runs) gives a per-run
  compliance figure to read with `labeling_runs.prompt_version` after a flip.
- `tests/test_labeling_prompts.py` pins v1.11.0's hashes; changing the text fails it until the
  eval is rerun and the pin updated.
- Out of scope: routing `eval_model_migration.py` through `dispose_reply`; folding
  `src/migration_eval/` into `src/evaluation/`; exposing `stop_reason` on `LabelingResult`.

## D037: A Labeling Reply States a Per-Brand Content Type Under a Schema; `is_sportswear_brand` and the Category Gate Derive From It in Code (#114, #122)

**Date:** 2026-10-22 · **Status:** accepted 2026-10-23, when v1.12.0 passed its eval and was
promoted (#219, #221); proposed in the architect review of #215's results, 2026-10-22, where the
owner agreed to the enum, `financial`, the code gate and including #117; §4 amended by D038 ·
**Issues:** #114, #117, #122, #192, #212, #215, #219

**Context.** v1.11.0 asked the model to set `is_sportswear_brand` by a Product-article rule (D032).
In two contrastive evals (#215), 7 of 8 retail-only cases came back `true`, each with reasoning
that says "only retail details", and 5 product articles got Environmental, with reasoning that
says "not corporate ESG news". Governance still landed on three financial articles (#114). The
reply template emits the verdict before the reasoning, and every nearby signal reads the field as
brand identity. Prompt text was revised once in between and did not move it: #122's class, where
clearer instructions had already been tried. Both reply parse failures were malformed free-form
JSON.

**Decision.**
1. From v1.12.0, each brand analysis carries a `content_type`: `other_entity`, `mention_only`,
   `retail_only`, `product`, `financial` or `business` (`ContentType`, `src/labeling/models.py`).
   `financial` (#114's other half) is stock, earnings or analyst coverage with human-written
   analysis; template financial content stays `mention_only`. One mapping, `CONTENT_TYPE_RULES`,
   gives each type its `is_sportswear_brand` and whether categories are kept. Only `business`
   keeps them.
2. The derivation lives in the response model (`BrandAnalysis`), at parse time, and overrides any
   `is_sportswear_brand` the reply states. `dispose_reply` (D032), `save_brand_labels`, the
   comparator and the migration comparer read `is_sportswear_brand` as before; `dispose_reply`
   counts a content type as a verdict. A reply without `content_type` (v1.0–v1.11) parses as it
   does today.
3. The gate is reported, not silent: the analysis records the categories it dropped
   (`gated_categories`, not part of a dump), and the eval report lists them, with the categories
   kept on Product and financial cases, for a human read.
4. `not_sportswear_reason` is derived as `"<content_type>: <reasoning>"`. The stored columns are
   unchanged and no migration is needed.
5. A version whose `config.json` names a `reply_schema_file` is called with structured outputs
   (`output_config.format`, sent through `extra_body` beside `effort` while the SDK is 0.75.0,
   #216). The schema is hand-written, puts `reasoning` before `content_type`, closes every object
   and requires every property. Versions without a schema are called exactly as they were
   evaluated.
6. D036 §3 is amended: the reply schema's hash is frozen with the prompt hashes, and the eval
   report prints it beside them.

**Rejected.**
- **A third prompt-only revision of v1.11.0.** Two runs showed the field order and naming, not
  the rule's wording, decide the verdict.
- **Sale listings counted as `true` (a policy change).** The owner rejected it: retail listings
  would add noise to the labeled set and the FP data.
- **Deriving in `dispose_reply`.** D032 keeps it prompt-independent, and the other readers of
  `is_sportswear_brand` would diverge from it.
- **An `esg` content type.** Categories already decide whether ESG applies; a second source for
  the same fact invites contradictions.
- **Generating the schema from the Pydantic model.** Structured outputs reject numeric bounds and
  need `additionalProperties: false`; a hand-written file is also what gets hashed.

**Consequences.**
- Free-form JSON parse failures and invalid field values end for v1.12.0. Refusals and
  `max_tokens` stops remain, handled as in #217.
- Output tokens per brand rise slightly (every category object is required); immaterial at Haiku
  5.5's rates.
- A mistyped `business` article loses real ESG labels. The listing of gated categories is the
  mitigation.
- Under v1.11.0 and later, retail-only articles become `false_positive`. The reason prefix makes
  that group separable in the FP export (#154 PR2).

## D038: Each Brand's Content Type Is Stored in Its Own Table, Replaced per Reply; It Amends D037 §4 (#192)

**Date:** 2026-10-24 · **Status:** accepted (architect review, 2026-10-24; the owner agreed to
every point below) · **Issues:** #192, #219, #224

**Context.** v1.12.0 (D037, production since 2026-10-23) gives every brand sent a `content_type`,
but only sportswear brands with an ESG category reach `brand_labels` (`save_brand_labels`). The
type of a `product`, `financial` or non-sportswear brand was lost, even beside a label on a
`labeled` article, and on a `false_positive` survived only inside the article-level reason (cut
at 500 characters). Product and Finance views are planned (per-brand selection by type, likely on
a site apart from the ESG scorecard), and #192 PR3's backfill is to spend promotional credits on
a few thousand relabels before 2026-11-02, so the types had to be stored before it runs.

**Decision.**
1. A new table, `brand_judgments` (`BrandJudgment`, `src/data_collection/models.py`; migration
   009): one row per sent brand the reply judged with a content type, with `reasoning`,
   `confidence`, the names of the categories the type dropped (`gated_categories`), the prompt
   version, the model and the labeling run. `brand` is the sent spelling (`brands_mentioned`),
   not the reply's.
2. It is written on every outcome the LLM decides (`labeled`, each LLM skip, `false_positive`),
   in the same session as the status write, so both commit or roll back together. Paths the LLM
   does not decide (insufficient content, no brands, the FP pre-filter, title dedup, failed or
   transient calls) and dry runs write nothing.
3. A write replaces the article's rows: they describe its latest reply, and readers need no
   "latest" logic. A reply that states no content type (an empty reply, or a version before
   v1.12.0) writes none, and still removes the article's earlier rows.
4. Which analysis decides a sent brand comes from `dispose_reply` (`ReplyDisposition.judged`), by
   the rules that decide the status: matched by `normalize_brand`, sportswear wins a conflict,
   otherwise the first; left-out, unset and unsent brands have no entry.
5. Not stored: `is_sportswear_brand` and `not_sportswear_reason`, which derive from the type
   (`CONTENT_TYPE_RULES`); a CHECK constraint on `content_type`, which would be a third copy of
   the enum. A row needs a labeling run, so `_process_article` refuses to save an LLM outcome
   without one.
6. D037 §4 ("The stored columns are unchanged and no migration is needed") is amended by this.

**Rejected.**
- **A JSON column on `articles`.** No provenance per judgment, and every ORM read of `articles`
  fails until the column is added; a new table is created by the pipeline's `init_db()`.
  `provenance.py` already declines stored columns that a relabel must re-sync.
- **Widening `brand_labels` to every judged brand.** Its readers count rows as ESG labels: the
  scorecard's `article_count`, the feed's brand lists, the `esg-labels` export and
  `cleanup_false_positives.py` would all change.
- **Append-only history.** Every reader would need the latest reply per article; history would
  keep only what relabels overwrite, and prompt comparisons run outside the database (D036).

**Consequences.**
- v1.12.0 states no product or finance sentiment: sentiment is per ESG category, and the gate
  drops it. A Finance view's sentiment needs a later prompt version and its eval.
- Articles labeled before this table have no judgments, and nothing relabels them (#224).
  Non-labeled v1.12.0 articles from 2026-10-23 until this deploys are added to #192 PR3's cohort.
- A status changed by hand (`fix_label.py`, `review_labels.py`) leaves the judgments in place, as
  it leaves `brand_labels`; views can filter on `articles.labeling_status` (#143).
- A labeling run row can no longer be deleted while judgments name it; nothing deletes them.

## D039: #192's Backfill Relabels One Derived Cohort Through `dispose_reply`, With the Pre-filter, Novelty and Title Dedup Bypassed (#192)

**Date:** 2026-10-25 · **Status:** accepted (architect review, 2026-10-25; the owner approved the
plan and each point below on 2026-10-25, and points 3, 5 and 7 as revised after code review the
same day) · **Issues:** #192, #154, #143, #224

**Context.** #192's last criterion: after v1.12.0's promotion, the cohort #154 PR1 excludes as
unjudged is "re-run through the normal pipeline under the new version, so those rows get explicit
judgments. No status is set directly." The owner widened it to the `false_positive` rows the LLM
decided (decided under v1.10.0's contradictory product rule, and with no stored content type),
and D038 added the v1.12.0 skips written before `brand_judgments` existed. The owner's cutoff
("rows written before the first v1.12.0 run") cannot select by time: a `false_positive` write
records no timestamp (`update_article_labeling_status` sets `skipped_at` for `skipped` only), and
D038's addition is after that run.

**Decision.**
1. **One cohort, derived** (`select_backfill_cohort`, `src/data_collection/provenance.py`), from the
   FP export's own rows (`fp_export_query`, moved there from the export script) and sources
   (`derive_label_source`, with `human_verified_ids`). `backfill_arm` decides each row:
   - **U**: an `unjudged` skip at a reason a reply writes (`LLM_REACHABLE_UNJUDGED_REASONS`);
   - **F**: a `false_positive` sourced `llm` or `pre_classifier`;
   - **J**: a judged skip (`llm`/`pre_classifier`) with `skipped_at` at or after the production
     version's first untagged run.

   Every arm needs no `brand_judgments` row, at least one brand, and content the pipeline would
   send (`has_sufficient_content`). The arm table is the one place a later backfill adds an arm
   (#224).
2. **Never relabeled**: every `HUMAN_RULINGS` key whatever its current status, a row sourced
   `human`, and an article with a `brand_labels` row a human reviewed or wrote. Human labels are
   ground truth.
3. **Possible hand moves are left out of F, fail-closed.** `fix_label.py update` changes the
   status and keeps the reason, so a row moved by hand keeps a reason the LLM did not write, and
   relabeling it would erase the only trace of the human's correction. F therefore takes only a
   reason in the form a reply writes (`dispose_reply`, and every pipeline version since
   false-positive detection): `"<brand>: <reason>"` per brand, joined by `"; "`, whose first part
   names a brand the article mentions (`possible_hand_move`). Every other reason is a possible hand
   move: a move from `failed` (the labeler's error), from `skipped` or `deduplicated`, a reason a
   human wrote, none, and an FP classifier skip's reason on a row the classifier did not decide.
   This is a stand-in until #143's audit log records the move; the rows are reported, not
   selected, and the dry run lists their reasons.
4. **"Normal pipeline" means `dispose_reply` decides the status of every reply**, through
   `_process_article`; a reply the labeler could not use (a refusal, a parse failure, a
   `max_tokens` stop) is written `failed` by the pipeline. `label_articles(prefilter=False,
   dedupe_titles=False)` skips novelty scoring, the FP pre-filter and title deduplication, so no FP
   call is made, no `classifier_predictions` row is written (a relabeled row keeps its era's
   source), and no article becomes `deduplicated`. The script sets no status.
5. **One pass, ending without an id list.** The cohort is derived again on each invocation. Every
   outcome but a transient failure, a call that failed with no reply, or a raised exception leaves
   it: an LLM-decided outcome writes judgments (D038), a reply the labeler could not use is
   `failed`, and a skip still unjudged gets `skipped_at` past the bound. The bound for U and J is
   the one the first `192-backfill` run recorded (this invocation's start before there is one); a
   NULL `skipped_at` is before it, and F is not time-bounded. A transient failure, or an exception
   `label_articles` catches while processing the article (#222), keeps its status and is retried by
   the next invocation. A call that fails with no reply for a reason that is not transient (a
   revoked key, credit used up) keeps the status too
   (`label_articles(keep_status_without_reply=True)`), since writing `failed` would take the
   article out of the cohort and the FP export for good; that, or an exception that is not
   transient, stops the invocation after its batch. Each batch is decided again by `backfill_arm`
   just before it is labeled, with the same cutoff and bound, and a row whose arm, status or reason
   changed is dropped and logged, and recorded in the run config when the rest of its batch still
   runs, so a human's move during the run is not overwritten. The report lists every row still
   unjudged, split into those skipped again (not retried) and those not yet relabeled (retried).
6. **Runs are tagged** (`config["run_tag"] = "192-backfill"`), and `daily_labeling`'s run outcomes
   leave every tagged run out in their `WHERE` clause, finished or not. The caller's data is stored
   under `config["run_config"]`, where it cannot replace a key the pipeline writes; it records each
   article's status, reason and arm from before the relabel, the rows the batch's recheck dropped,
   the bound, and the batch's worst-case cost.
7. **Refusals before any call** (`scripts/backfill_relabel.py`): the labeler cannot be built (no
   API key), fell back to the hardcoded prompt or loaded another version; `LABELING_PROMPT_VERSION`
   names a version that is not production; the production entry has no `model_recommendations`
   model or `max_tokens`; the labeler's model, effort or `max_tokens` differ from them (the one
   source); a tagged run is unfinished and recorded no worst case, or the first recorded no bound;
   the recorded cost per call of finished untagged runs of that version on that model exceeds the
   mean worst case per call; `--batch-size` or `--limit` is below 1; and spend so far plus the
   first batch's worst case exceeds `--max-cost`. Spend is the recorded cost of finished tagged
   runs plus each unfinished one at its recorded batch worst case, read between batches, so the cap
   holds across invocations for every call that returned usage: a run's tokens include a call
   whose article then raised (counted from the labeler's totals). A labeler retry after a
   client-side timeout may be billed and is not recorded. The worst case is
   `worst_case_call_cost_usd`, shared with the contrastive eval, and covers the LLM call; a run's
   recorded cost also carries a small embedding estimate. Exit codes: 0 done, 2 refused, 3 stopped
   at the cap, 4 stopped after a batch left articles by an error that is not transient.
8. **Owner decision 7's cutoff is replaced** by no-judgment plus point 5's bound (owner approval,
   2026-10-25).

**Rejected.**
- **Excluding articles in an earlier tagged run's `article_ids`.** It would drop a transient
  failure, and every article of a batch that crashed, for good; point 5 ends the pass without it.
- **The status path with the pre-filter on.** The FP classifier would score its own training rows
  and its skips would replace LLM decisions in the cohort meant to correct them.
- **Setting statuses from a stored reply.** The criterion forbids it, and there is no stored reply.

**Consequences.**
- Readers keyed on `labeled_at` or `skipped_at` see a row relabeled `labeled` or `skipped` as
  recent, among them the labeled and skipped samples of the LLM analysis in `src/agent/llm.py`. A
  row relabeled `false_positive` keeps its old `skipped_at` (a `false_positive` write sets none),
  so the analysis's false-positive sample does not. `AGENT_LLM_ANALYSIS=false` while the backfill
  runs avoids the rest; leaving relabeled articles out of those samples is noted on #224. The
  scorecard's window is by `published_at`, so it does not see them as recent. Newly labeled
  historical articles appear in the website feed (owner-accepted).
- `brand_labels` rows on an article relabeled `labeled` are replaced; on one whose new outcome is
  not `labeled` they stay. The website feed and the training exports that read the table filter on
  `labeled`; `label_articles.py --stats`'s brand-label count and the ad-hoc queries in `queries/`
  count them.
- A row the possible-hand-move test leaves out, if the LLM in fact decided it, keeps its v1.10.0
  decision until #143 can tell the two apart. The test is fail-closed, so that includes an LLM
  negative whose reason is an FP classifier skip's.
- An F row whose relabel is a refusal, a parse failure or a `max_tokens` stop is written `failed`,
  which takes it out of the FP training negatives and the cohort; the report counts these by arm,
  and recovering them is #224's.
- Nothing locks the cohort: run one invocation at a time. A second one would pay again for the
  same articles; the cap still holds, since it counts the other's unfinished runs.

## D040: The Owner's Rulings From #192's Review Are Labeling Policy, Stated in Candidate v1.13.0 and Judged Against a Bar Fixed Before Its Eval (#230)

**Date:** 2026-10-29, revised 2026-10-31 · **Status:** accepted (architect reviews 2026-10-29 and
2026-10-31: approve with changes; the owner approved the plan on 2026-10-29, set point 3's
threshold, and approved the revision after #234 on 2026-10-31) · **Issues:** #230, #192, #154,
#227, #234

**Context.** The owner's review of #192's backfill (2026-10-27 to 28) made policy rulings that
production prompt v1.12.0 does not state, or states differently (#230). Each names the articles
it came from, and the human-reviewed `brand_labels` on them hold the owner's categories and
sentiments. `docs/LABELING.md` has no section for category policy, and D036's criteria judge
transitions and Product cases, not the categories and sentiments these rulings are about.

**Decision.**
1. **Rulings 1 to 8 are labeling policy**, stated in candidate prompt v1.13.0 (a copy of v1.12.0
   whose user prompt and reply schema are unchanged):
   - (1) job cuts the brand announces or carries out (a number of positions, a named layoff
     program, closures that cut jobs) are Social, usually -1, wherever the article reports them,
     an earnings summary included, and they make the content type `business`. Cuts made to
     automate or adopt AI are included and are not Digital Transformation. Cost-cutting language
     with no cuts reported is not job cuts;
   - (2) a data breach or cybersecurity incident is Digital Transformation -1, and Governance as
     well when the subject is the board's oversight of it;
   - (3) an activist shareholder, a stake that concentrates ownership or a board fight is
     Governance even when it is framed as stock news, and a CEO pick made during a board fight is
     Governance. Sentiment follows the Sentiment Guidelines (the brand's conduct, not the
     article's stance, #117);
   - (4) a sponsorship, an event the brand hosts (young participants and a yearly event included)
     or a celebrity piece that only mentions a program is not Social, and a quantified donation to
     a third-party charity is, even at a brand event;
   - (5) a single passing sentence carries no category, except a reported workforce reduction;
   - (6) a template stock page is `mention_only` even with an appended news summary;
   - (7) a company that left the sportswear category is another entity in stories about its new
     business (Allbirds' AI pivot), while an article whose subject includes the sale of its shoe
     brand, or the brand under its new owner, is sportswear news even when it also reports the
     pivot (#234's line: a passing mention of the sale does not count). The AI business gives
     the sportswear brand no category;
   - (8) a name that is another company's product line is `other_entity`, even in a review.

   Ruling 9 (an evergreen marketing explainer is not news) is borderline in the owner's own words
   and is a gray-zone case only. Each ruling is placed where it overrides the earlier rule it
   would otherwise lose to. In particular, ruling 6 is in the "ESG content decides first"
   paragraph and in the `financial` key test as well as in the template block, because those two
   decide first. Allbirds and Spyder are named, as Puma and Vans are: a model cannot infer the
   pivot from a general rule.
2. **The cases** are `prompts/labeling/eval_cases/owner_rulings_192.json`: one per source row,
   with the owner's ruling as the expected outcome. The Allbirds cases are the 30 rows #192's
   2026-10-28 record lists (26 ruled `false_positive`, 4 `skipped`). Splitting the 26 into pivot
   stories (`ruling_7`) and 4 rows naming Allbirds only as a reference point
   (`allbirds_reference`) is #230's reading of their titles, accepted at its plan gate. #234
   (2026-10-30) re-ruled 6 of the pivot rows as sale rows, so ruling 7 has 16 pivot rows and 10
   sale rows. `fbefe459` (Puma's job cuts inside an earnings-call summary, re-ruled Social -1 by
   #234) stays in `product_and_stability.json`, with the stratum `ruling_1` and its sentiment. No
   quoted example in the candidate prompt may match a case title, since a matching case leaves
   the accuracy count.
3. **The bar, fixed before the run.** v1.13.0 is promoted only if its contrastive eval against
   v1.12.0 (same model, Haiku 5.5 at effort medium; the 63 existing cases and these cases in one
   run) meets:
   - D036 §2's criteria;
   - each scored ruling case on its expected side, with its ruled categories and its ruled
     sentiments, or the miss read and explained;
   - no new miss on the existing cases compared with v1.12.0 in the same run;
   - the Lululemon copies' sentiments (ruling 3) and ruling 9 read by hand;
   - the dry run lists no ruling case as a prompt-example case.

   **Falsifier:** if v1.12.0 already meets the expected outcome on at least 85% of the scored
   ruling cases, the rulings are not needed in the prompt, and promotion is reconsidered rather
   than assumed (threshold set by the owner). The cases are the `ruling_1` to `ruling_8` cases
   with an expected outcome; `allbirds_reference` and the gray case are not among them. A case
   meets its outcome when every answered reply judges the expected brand on the expected side,
   with exactly the ruled categories and the ruled sentiments. A case whose replies all failed is
   unanswered, counted apart and outside the rate. The report prints the number, and the
   falsifier's verdict only for v1.13.0 against v1.12.0.

   #234 superseded two owner decisions taken at #230's code review: a length threshold for job
   cuts reported in an earnings summary (`fbefe459` was re-ruled Social -1 instead), and the gray
   zone for `666c3315` and `27c31c75` (#234 re-ruled `666c3315` a sale row; `27c31c75`, already a
   judged skip, is a sale row under #234's line).
4. **Amends D036: the case-file contract.**
   - `--case-file` may be repeated. An article in two files keeps one expectation: the two must
     be equal, or one file must have none. Any other difference, and an id listed twice in one
     file, is refused before the database is read.
   - An optional `expected.sentiments` (`{category: -1|0|1}`, each category also in
     `expected.categories`) is reported per side as matched, mismatched, not assessed (an answered
     reply exists and none kept the category, so the case is a miss under categories) or
     unanswered (every reply failed, as under categories).
   - The accuracy section is computed over every case file. It lists each miss's strata and
     counts by stratum, so D036's per-Product-case criterion still reads the `product_*` strata.
   - A candidate may add criteria of its own, fixed in its decision before its run (§3 does so for
     v1.13.0).
   - Before any call, the script reads the commit and whether tracked files differ from it, and
     each case file's sha256; the report records them with the case files. A paid run from a tree
     with tracked changes is refused.
   - The run is made from the PR head, before the merge (the owner, 2026-10-31, so it runs before
     the promotional credits expire on 2026-11-02). The hashes evaluated are the hashes promoted
     (D036 §3), so the promotion PR checks that v1.13.0's hashes on main equal the report's. A
     change to v1.13.0's hashed files after the run means a new run. So does a change to the case
     data or the scoring code that moves a reported number, since the harness does not re-score
     saved replies.
5. **Promotion is a second PR** on #230, made only on a run that meets point 3 and with the
   owner's approval. It pins v1.13.0's hashes. No backfill relabel.
6. **The run (2026-11-01).** The evidence is run 2, from commit `10405fc` (candidate hashes
   `dc8d18caea25` / `f9e786d07439` / schema `96064689a1f3`, Haiku 5.5 at effort medium, both case
   files, sample 100, most-brands 10, human rulings). Run 1, from `fe0f3a0`, led to one change:
   ruling 7 now says the AI business gives the sportswear brand no category.
   - D036 §2's mechanical criteria hold: no parse failures, refusals or truncated replies, full
     compliance, and every stability case consistent on both sides.
   - Falsifier: v1.12.0 passes 16 of the 48 scored ruling cases, below 85%, so the rulings are
     needed. v1.13.0 passes 42 of 48.
   - The six ruling-case misses (owner, 2026-11-01); five are read and explained:
     - four pivot stories judged sportswear (`8e5eafab`, `ab9b199b`, `c4f1b564`, `e64d0acb`). The
       line between a pivot story that reports the sale and a sale story is a judgment about the
       article body, and a stated line that separates them would contradict #234's rulings, so the
       prompt keeps #234's wording;
     - `159cd128`, Social kept on the Overtime Elite sponsorship because the article offers its
       athletes professional development, as under v1.12.0.
   - Two Product sale listings (`94a563b7`, `2d4ff51c`) were misses under v1.13.0 only. Five
     repeats of the 24 Product cases on each side (same commit) put 117 of 120 v1.12.0 replies and
     115 of 120 v1.13.0 replies on the expected side, with the unstable cases unstable under both.
     The owner ruled the two misses sampling noise on the sale-listing boundary; the check cannot
     rule out a small effect.
   - Still owed before PR2: the owner's read of run 2's transitions and per-brand flips (D036),
     ruling 3's sentiments and ruling 9, and an explanation of the sixth miss, `d2873bbb`: a sale
     row on the right side with Governance kept.
7. **The owner's reads and the promotion (2026-11-02, #230 PR2).** All four reads were accepted,
   and v1.13.0 is production:
   - **Transitions (D036).** Each of the 25 status transitions follows a ruling:
     - 7 newly labeled, from ruling 1's job cuts and ruling 3's stakes;
     - 18 no longer labeled: 14 Allbirds pivot stories (ruling 7), the Lululemon 13F template
       (ruling 6), and the Brooks results and celebrity pieces (ruling 4).

     Two per-brand flips go the other way: `7f3d37d8` (a Nike stock-move wrap) and `45e8c505` (a
     Columbia 8-K exhibit list) move from `mention_only` to `financial`, with no category. They
     were accepted, with a follow-up before #154 PR2's retrain (#248). The sale-listing flips are
     the noise already ruled in §6.
   - **Ruling 3's sentiments.** Accepted. All four Lululemon copies get Governance. Sentiment
     matches the owner's labels on two of four, and those labels split 0 and -1 themselves.
   - **Ruling 9.** Accepted as gray. Both versions label `a4fd8d33` Environmental +1 for the
     sustainability facts it reports, and the prompt states no rule for evergreen explainers.
   - **The sixth miss, `d2873bbb`.** Accepted as explained. Governance 0 is kept for the
     shareholder vote that approved the sale of the shoe business, which is arguably Governance.
     The row is a human ruling, so no relabel touches it.

**Rejected.**
- **A second eval run per case file.** It splits the report and draws two samples.
- **Merging the new cases into `product_and_stability.json`.** That file is about the Product
  rule.
- **A general former-brand rule without names.** A model cannot infer the pivot.
- **More than one expected brand per case** (7de2362b names Nike and Converse). The case scores
  Converse, whose label the LLM left out, and Nike's labels are read by hand.

**Consequences.**
- With no backfill, stored labels mix v1.12.0 and v1.13.0 policy. Rulings 6 and 7 move positives
  to negatives, which is a note for #154 PR2's training data.
- Once layoffs score Social -1, the scorecard steps down for brands cutting jobs. The 14-day
  window carries the change in within two weeks.
- Allbirds stays in the tracked brands, so coverage of its AI business keeps arriving and costing
  LLM calls. A collection-side or FP-side filter is a possible follow-up, not part of #230.
- #227 (stored text that never names the brand) is a scraping fix and stays out of scope.

## D041: Rows Stored Under an Earlier Prompt Are Relabeled With v1.13.0; It Overrides D040 §5 (#245)

**Date:** 2026-11-02 · **Status:** accepted (the owner decided the override on 2026-11-02; architect
review 2026-11-02: approve with changes, all applied) · **Issues:** #245, #230, #154, #192

**Context.** D040 §5 promoted v1.13.0 with no backfill, which leaves stored labels mixing v1.12.0
(and earlier) and v1.13.0 policy. D040's own Consequences flag that mix for #154 PR2's training
data. The owner's promotional Anthropic credits expire 2026-11-02, and a relabel of the
LLM-decided rows costs about $8 at #192's observed $0.002 per call.

**Decision.**
1. **The override.** Once v1.13.0 is production, `scripts/backfill_relabel.py --mode
   245-relabel` relabels the LLM-decided rows that have no judgment under the production
   version. D040 §5 no longer holds for these rows.
2. **The cohort** (`relabel_arm` in `src/data_collection/provenance.py`, in three arms run in this
   order):
   - `labeled` rows (L), judged under an earlier version or before D038 wrote judgments;
   - `skipped` rows judged under an earlier version (S), whose source is the LLM or a reply's
     unjudged reason;
   - `false_positive` rows judged under an earlier version (N), LLM-decided.

   A negative with no judgment is #192's cohort (D039), not this one. On the 2026-11-02 data the
   cohort is 875 L, 1,823 S and 1,339 N rows (4,037).
3. **Left out:**
   - human rulings and human-sourced labels;
   - human-reviewed labels;
   - deterministic skips;
   - negatives the LLM did not decide;
   - no brands, or insufficient content;
   - possible hand moves, fail-closed:
     - a `labeled` row with a stored reason, or with no `brand_labels` row (a pipeline `labeled`
       write clears the reason and stores a label; `fix_label.py update` does neither);
     - a skip at a reason no pipeline writes;
     - a negative whose reason is not a reply's form (as D039).

   A hand move that cleared the reason onto a row that still had older LLM labels is
   indistinguishable from a pipeline write until #143's audit log.
4. **The pass ends on the judgment, with no time bound.** A reply replaces every judgment row
   (D038), and the new rows carry the production version, so a relabeled row leaves the cohort.
   The cohort is derived again on each invocation and re-decided before each batch, as in D039.
   - A reply that judges no brand writes a skip with no judgment, which is not a candidate.
   - A reply the labeler cannot use is written `failed`. A `labeled` row that ends `failed` leaves
     the feed and scorecard, and `192-backfill`'s failed arm can retry it.
5. **Its own tag.** Runs record `run_tag: 245-relabel`. `--max-cost`, the spend so far and
   `--report` count only that tag, so the two modes' spend and reports stay separate.
   `daily_labeling` leaves out every tagged run.
6. **Amends D039's consequence that labels stay.** A reply that is not `labeled` now deletes the
   article's brand labels that no human wrote or reviewed (`delete_llm_brand_labels`), in the
   status write's session. Their evidence goes with them (`label_evidence.brand_label_id` cascades;
   checked on the live database 2026-11-02). Before this change, a `labeled` row relabeled to a
   negative kept its old labels, which `--stats`, `fix_label.py show`, the evidence queries and the
   eval's label reads would have shown. A pending article has none, so the cron is unchanged.

**Rejected.**
- **A new arm inside `backfill_arm`.** That function excludes every judged row and never reads
  `labeled`. An arm there would also enter every `192-backfill` invocation, mixing the two tags'
  spend.
- **Relabeling skips and negatives with no judgment.** They are #192's cohort, and its exclusions
  (classifier-only, deterministic skips, hand moves) were decided there.

**Consequences.**
- The stored labels, the scorecard and #154 PR2's training rows follow v1.13.0. Rulings 6 and 7
  move some positives to negatives, and ruling 1 moves some judged skips to `labeled`.
- **The scorecard shifts.** It moves within the 14-day window at the next `website_export`, not
  over two weeks as D040 expected.
- **An interrupted run is safe.** It leaves a mix that the next invocation continues.

## D042: The Daily LLM Analysis Judges Labels Against the Rendered Production Labeling Prompt, on Haiku 5.5 (#252)

**Date:** 2026-11-04 · **Status:** accepted (architect plan review 2026-11-04: approve with changes,
its blocking and important changes applied; the owner approved the plan and AC 2's rewording on
2026-11-04; amended the same day after #255's code review, the architect's scope ruling and the
owner's decisions: §2 and §6 and the Consequences) · **Issues:** #252, #211, #256, #257

**Context.** `src/agent/llm.py`'s analysis prompt predated D037, D038 and D040: stale status
definitions, a 14-brand list, no content types or rulings, and samples with neither each brand's
judgment nor a labeled article's categories. #252 reports that on 2026-11-03 it called a healthy day of product
skips a "critical ESG categorization failure" and recommended tagging financial results and
leadership changes as Governance. #252 asked for the policy from `docs/LABELING.md`'s sections.

**Decision.**
1. **The yardstick is the labeling prompt itself.** The analyst receives the labeling system prompt
   the labeler is given, rendered by `PromptManager.get_formatted_system_prompt` for the version
   the labeler resolves (`LABELING_PROMPT_VERSION`, else the registry's production version), with
   the brand list from `BRANDS`, wrapped in `<labeling_instructions>` as reference material.
   `docs/LABELING.md`'s D037 and D040 sections do not carry the prompt's Governance, Social and
   Environmental "is NOT" rules or its Sentiment Guidelines, the rules the 2026-11-03 report
   contradicted, and parsing doc headings at run time would tie the cron to them. There is no
   fallback to the labeler's hardcoded prompt: a version that does not load fails the analysis.
2. **Who decided a sample comes from provenance; what a human decided is not sampled.** Each
   sample's decider is `provenance.derive_label_source`, as the FP export reads it (labeler, FP
   classifier, unjudged, unattributed, keyword rule), shown with the stored reason. Rows a human
   decided are left out of the samples: a `HUMAN_RULINGS` id at its ruled status, a human marker
   as the reason, or an article with a human brand label (`provenance.human_label_criterion`).
   Human rulings are ground truth, not output to audit. The analyst's prompt lists what each
   status means by decider, matching `dispose_reply`, and says it sees a 300-character snippet and
   no evidence while the labeler read the full article. (Amended: the plan derived status meaning
   from the stored reason alone, a partial copy of `derive_label_source`, and sampled human
   rulings as the labeler's output.)
3. **Samples carry the judgment.** One line per brand, sent brands first: its `brand_judgments`
   content type, reasoning and dropped categories (marked when judged under another prompt
   version), or "not judged"; and for a labeled article its `brand_labels` categories and
   sentiments. Labels and judgments are matched by `normalize_brand`, as the pipeline matches
   them. A failed sample query fails the analysis (`SampleQueryError`), since samples with no
   judgments read as if no brand had been judged.
4. **Haiku 5.5, request from the model's spec.** `AGENT_LLM_MODEL` defaults to `claude-haiku-5-5`.
   Temperature is sent only where `accepts_sampling`, effort (`ANALYSIS_EFFORT = "medium"`, a
   constant independent of `LABELING_EFFORT`) only where `accepts_effort`, and `max_tokens` is the
   larger of 8000 and the model's default. A model with no spec is refused before any call. Replies
   are read by text block; an empty, thinking-only or refused reply is a failure.
5. **Import hygiene.** `src/agent/llm.py` imports nothing from `src.labeling` or
   `src.data_collection` at module level, pinned by
   `tests/test_agent_llm_current_policy.py::test_llm_module_imports_nothing_from_labeling_or_data_collection_at_module_level`.
   The runner's own path to the labeling package is #211's.
6. **`AGENT_LLM_MODEL` is the daily analysis's only.** `model_training`'s experiment reflection
   used the same setting; it now keeps `ExperimentReflector`'s own default (Haiku 4.5), whose
   request is built for that model, until #257 ports it to Haiku 5.5. (Amended: the plan treated
   the setting as the analyzer's own without listing its other users.)

**Consequences.**
- A prompt promotion changes the analyst's yardstick with no edit to the agent.
- The analysis prompt grows by the rendered labeling prompt, a small input cost on Haiku 5.5.
- The analysis still samples rows a tagged relabel run wrote in the last day (D039's note stands).
- The false_positive sample selects by `skipped_at`, which a false positive does not write: only a
  row skipped in the window and later relabeled `false_positive` is sampled, ordered by its skip
  time (#256, which takes the decision time from judgment and prediction rows).

## D043: The Required `test` Check Runs the Database Tier, and `ScorecardSnapshot`'s Period Columns Are `Date` as Migration 006 Says (#258)

**Status:** accepted 2026-11-09 (architect review; at the plan gate the owner chose to change the
model to `Date` here and convert production in a separate migration, #267, over doing the migration
in this change or loosening the scorecard tests). #258's second criterion amended by the owner the
same day, after PR #268's code review.

**Context.** CI ran `uv run pytest` without `RUN_DB_TESTS=1`, so every `RUN_DB_TESTS`-gated test
was skipped on every PR. `ScorecardSnapshot.period_start` / `period_end` were `DateTime` in the
model but `DATE` in `migrations/006_scorecard_history.sql`, which creates the table only if it does
not exist, as `create_all` does; a database got the type of whichever created the table. The tests
build their schema with `create_all`.

**Decision.**
1. The required `test` job runs one pytest invocation with `RUN_DB_TESTS=1` against a
   `pgvector/pgvector:pg16` service (the `docker-compose.yml` image) on port 5432 with no `esg_news`
   database; the database tests reach it through `TEST_DATABASE_URL`. The workflow sets no
   `DATABASE_URL`, and the code's defaults for it name `localhost:5434/esg_news`, which the runner
   does not serve. Unit tests that set `DATABASE_URL` in-process to a fake URL, with the engine
   mocked, are outside this (#258's amended criterion).
2. The pytest step fails if `DATABASE_URL` is set in its environment. A step after it fails the job
   if `junit.xml` is missing or empty, or contains `Set RUN_DB_TESTS=1 to run`, which every
   `RUN_DB_TESTS` gate's skip reason contains, so it catches `RUN_DB_TESTS` being unset. It does not catch
   database tests that are deselected or ignored, or skipped with other wording; that is #269.
3. The model's two period columns become `Date`, matching migration 006. Production's `timestamp`
   columns are converted by a separate, owner-applied migration (#267), which checks
   first that every row is at midnight.
4. No separate test pins the column types. In CI, where `create_all` builds the schema fresh,
   `test_get_latest_snapshot`'s assertions on `period_end` and `period_start` fail if either column
   reverts to `DateTime`.

**Not decided here.** The scorecard tables' other model/migration drift goes to the same follow-up,
#267. The tier checks the schema `create_all` builds, not the migrations.

## D044: A Scrape Whose Text Names None of Its Brands Is Skipped, and Stored Rows Like It Move to `unlabelable` (#227)

**Status:** accepted 2026-11-09 (architect review; at the plan gate the owner chose a bulk move over
per-row review, and no labeling-pipeline gate). Amended 2026-11-10 by the owner's adoption of the
architect's scope ruling on PR #271's code review. Amended by D047 (#273): the brand test leaves
out a site's cookie notice. Amended by D073 (#397): On Running with "On" in any casing but "On" or
"ON" is not a mention, so §2's never-narrower invariant exempts it.

**Context.** An article's `brands_mentioned` is extracted at collection from its title (and, for
NewsData, also its description and content field). When the scraped `full_content` named none of
them, the scraper logged a warning and stored the scrape as `success`, and the article was labeled
with content that does not name the brand. Such content is usually boilerplate, an ad, a login wall
or a different article; some is the article itself, naming the brand only in its title.

**Decision.**
1. A scrape whose content names none of the article's brands is stored with
   `scrape_status='skipped'`, `scrape_error = SCRAPE_NO_BRAND_ERROR`, `labeling_status='unlabelable'`
   and its content. `skipped`, as for paywalls and non-English pages: the page was fetched and its
   content refused. It is not re-scraped. The content is kept so the row could be re-checked without
   a re-fetch if the brand patterns widen; no tool does that yet.
2. The brand test is `brand_match.brands_in_text`. Its patterns are never narrower than
   collection-time extraction; `tests/test_brand_match.py` checks every brand in `BRANDS` against
   `NewsDataClient._extract_brands` and `GDELTClient._extract_brands`.
3. Stored rows scraped as `success` whose content fails the same test move to the state in 1, through
   `scripts/triage_no_brand_content.py`, in bulk. The cohort is derived on every run
   (`provenance.select_no_brand_content`). Left out, fail-closed: a `HUMAN_RULINGS` row; a human
   marker as the reason, whatever the status; a row with a brand label a human wrote or reviewed; a
   possible hand move (as the backfill cohorts decide one, plus a `pending` row with a reason or a
   label and a `failed` row with a label); an article in an eval case file, whose expected verdict
   is the owner's; and a status the triage does not move (`deduplicated` and the other statuses
   outside `NO_BRAND_STATUSES`), which stays `scrape_status='success'`, so a query on the
   `scrape_error` does not find it. A `false_positive` row the keyword sweep wrote (`rule`) is moved:
   a script decided it, not a human, and the FP export already leaves it out by default.
4. A moved row's non-human brand labels are deleted. Before the transaction commits, a manifest
   records each moved row's prior status, reason and scrape fields and the number of labels deleted,
   not the labels: those are restored from the backup taken before the run. Each write is guarded
   on the row's status and reason at selection and on no human label; the labeling pipeline's status
   write is unconditional, so a labeling run that selected a row before the triage commits can still
   label it afterwards.
5. No gate in the labeling pipeline. Content is decided at the scrape, through
   `Database.update_article_content`; `scripts/repair_text_encoding.py` rewrites stored text in
   place only to repair its encoding. The triage covers the rows already stored and can be run again.
6. A moved row's `brand_judgments`, `article_chunks` and `classifier_predictions` are kept as
   records of what was decided. A reader of `brand_judgments` filters on `labeling_status`, or it
   reads content types decided without the brand in the text.

**Consequences.** The FP export loses the moved rows of both classes: `false_positive` negatives,
correct title-only ones among them, and `labeled` and judged `skipped` positives. Their text never
names the brand, so it carries no brand context to learn from; read the export's by-source breakdown
after the run. Title duplicates of a moved article stay `deduplicated` and are not re-queued (#272).
An article with several brands passes when its text names any one of them (#270). Run the triage
before regenerating #155's review queue with `fp_census.py --queue --force`.

## D045: An Eval Case Declares Whether It Is the Owner's Ruling, and the Case Files Must Agree With `HUMAN_RULINGS` (#275)

**Status:** accepted 2026-11-20 (architect review; at the plan gate the owner chose to add the
case-noted owner rulings to `HUMAN_RULINGS` in the same change, and a paid-run refusal over a
test-only check).

**Context.** The test that compared eval cases with `HUMAN_RULINGS` read one case file, only ids
already in `HUMAN_RULINGS`, and only in one direction (a case expected sportswear rules out
`false_positive`; ruled categories need `labeled`). Rulings are per article and expectations per
brand, so the converse is unsound for a multi-brand article, and the case files carry no brand list.
A case the owner ruled whose ruling never reached `HUMAN_RULINGS` passed unnoticed: notes in
`product_and_stability.json` recorded owner rulings from #118 and #215 that were not in the list.

**Decision.**
1. A case carries an optional boolean `owner_ruled`. `true`: the expectation is the owner's ruling
   on the article. `false`: the article is ruled, but this brand's expectation is not its ruling (a
   multi-brand article). Absent: not an owner ruling, which is refused for an article in
   `HUMAN_RULINGS`. Every ruled article in a case file therefore says which it is, whatever its brand
   count; no brand lists are copied from the database.
2. A `true` case must be in `HUMAN_RULINGS` at the status its expectation maps to: not sportswear is
   `false_positive`; ruled categories are `labeled`; ruled no category (`categories: []`, or a stratum
   in `NO_CATEGORY_STRATA`) is `skipped`; categories not ruled, outside those strata, only rule out
   `false_positive`; a case with no expectation (gray) must be ruled, and not `labeled` in a
   no-category stratum. A `false` case must be ruled and keeps the per-brand checks.
3. `parse_case_file` refuses a non-boolean; `merge_case_specs` reads an absent field as no opinion
   and refuses `true` against `false`.
4. One function, `case_ruling_disagreements` (`scripts/compare_prompts.py`), decides it. The test
   suite runs it over every file in `prompts/labeling/eval_cases/`; `compare_prompts.py` runs it
   after reading the case files and refuses a paid run on any disagreement (a dry run warns), because
   D040 §4 runs paid evals from a branch head, before CI has to pass there.
5. The cases whose notes recorded an owner ruling are added to `HUMAN_RULINGS` at their stored
   status, which is the status their expectation maps to. Two of them recorded a no-category
   correction but no sportswear ruling, and one a sportswear ruling but no category ruling; the
   owner ruled all three on #275's review: `22a41460` (Nike, financial
   commentary), `3c8017cb` (Columbia Sportswear, its own marketing campaign) and `cfe9e317` (adidas;
   one interview sentence on its Business Track program is not enough for a category), each
   sportswear with no ESG category; their cases now carry that expectation.
6. A case declaring `owner_ruled` false on an article with fewer than two brands is refused when
   `compare_prompts.py` builds the article, since the article's brands come from the database.
7. The added `skipped` rulings' non-human brand labels, which carry ESG categories a ruling of no
   category contradicts, are deleted with `delete_llm_brand_labels` when the owner writes the
   human markers, as #238 did.

**Rejected.** A file-level flag (`product_and_stability.json` mixes ruled and unruled cases); each
case's brand list in the case file (copied from the database, with nothing in CI to keep it in step);
a test-only check (a paid eval from a branch can run before the test does).

**Consequences.** Adding a case on a ruled article, or a ruling on a case's article, needs the other
side in the same change. `owner_ruled: false` does not mean "not ruled"; each file's description and
`docs/LABELING.md` say so.

## D046: The Owner's Rulings From #232's Spot-Check Are Stated in Candidate v1.14.0, Which Tightens `financial`, Judged Against a Bar Fixed Before Its Eval (#248)

**Date:** 2026-11-20 · **Status:** accepted (architect review 2026-11-20: approve with changes, all
applied; the owner approved the plan on 2026-11-20, and the code-review scope ruling's fix set,
with the R3 edge below, on 2026-11-20; the owner later withdrew the R1 threshold it approved,
see R1; v1.14.0 promoted 2026-11-21 in #248 PR2 on the owner's acceptance in §6, with §5's mode
as amended there after architect review) · **Issues:** #248, #232, #238, #249, #154, #280,
#281, #283

**Context.** #232's spot-check of the #245 relabel found the `false_positive` rows the FP export
reads wrong in two classes v1.13.0 decides: sale pieces that describe the product, stored
`retail_only`, and the brand's own marketing, sponsorship or demand data, stored `mention_only`.
The owner ruled six policy points from the review (#248, 2026-11-18) and pulled the next prompt
version ahead of #154 PR2's retrain. #248 itself found template stock and filing pages that
v1.13.0 types `financial` while its own reasoning calls them templates or empty (owner,
2026-11-03).

**Decision.**
1. **Candidate v1.14.0** is a copy of v1.13.0 whose user prompt and reply schema are unchanged.
   Its system prompt states, each where it beats the rule it would otherwise lose to:
   - (R1) a sale or deal piece that describes the product is `product` even when its genre is a
     deal listing. That is the only R1 edit: otherwise v1.13.0's Product-article wording stands,
     its one-sentence rule ("how the product is built and what that does") included. Code review
     reworded the threshold twice (fit and comfort, then effect against listing attributes), and
     each wording contradicted a ruled case. Owner-ruled `product` case `94a563b7` (Converse at
     DSW) and boundary row `aa37cad0` (a Lions hoodie, ruled `retail_only`) describe the product in
     sentences of the same shape (an attribute, then what it gives), so no sentence-level wording
     separates them, and this is the boundary D040 §6 measured as noisy under both versions. The
     owner withdrew the reworded threshold at code review (2026-11-20);
   - (R2) the brand's own marketing campaign, a story about its own sponsorship or an athlete's
     deal with it (a story whose subject is the deal, by either party; a sentence reporting the
     deal in a story about something else, such as a match report, does not count; the example
     matches no case), or sourced consumer-demand data about it is
     `business` with no category, not `mention_only`. The "ESG content decides first" paragraph's
     sentence on marketing activations now only limits that paragraph's trigger, since read
     literally it beat R2. The Social section's endorsement question names no content type, so a
     signature product's release stays `product`;
   - (R3) `financial` needs a judgment or analysis about the brand, however brief and even in a
     list of companies or a market wrap; a price move or results against consensus alone is
     `mention_only`; a teaser of human-written analysis counts. This replaces v1.13.0's
     market-wrap bullet ("even when that line gives a reason") and its "a place in a list of
     companies is `mention_only` however financial the line is", which contradicted it, and the
     `financial` heading no longer requires the brand to be the article's subject. A rating or
     price-target change with no reason given is data, not a judgment: `mention_only` (the owner
     approved this edge at code review). #238's re-rulings of `a7eeaa13` and `b8891fbc` are R3
     cases; the owner also re-ruled `a7eeaa13`'s Adidas (UBS's downgrade with its stated reason)
     `financial` on 2026-11-20, which leaves the article's status unchanged;
   - (#248) a filing notice, a short summary restating reported figures, and an earnings preview
     or options page that only fills in data are `mention_only`;
   - (R6) a line of employee severance costs in reported results is cost-cutting language, not a
     reported workforce reduction. **Amends D040 §1 ruling 1** by narrowing what counts as cuts.

   R4 (a partner's story is `mention_only` for the brands it carries) and R5 (a template
   insider-trading page stays `mention_only`) are guarded by cases and not restated: v1.13.0
   already decides them, and #232 confirmed its rows (R4: `457e531a`, `27640210`; R5:
   `113483ca`). R6's brand-hosted events are not restated either; D040's `ruling_4` cases in
   `owner_rulings_192.json` (`af3a3548`, Brooks' own youth meet, among them) guard them.
2. **The cases** are `prompts/labeling/eval_cases/owner_rulings_232.json`, one per source row,
   every one `owner_ruled: true` (D045), in two groups:
   - **corrections** (`v114_correction_*`): rows v1.13.0 got wrong. #232's corrections (R1, R2)
     and #248's template rows are rows it stored and the owner corrected. The two R3 wraps, which
     keep their single case in `product_and_stability.json`, were never stored under v1.13.0; it
     answered them wrong in D040's run 2;
   - **guards** (`v114_guard_*`): #232 confirmations, R3 to R6.

   `aa37cad0` (R1's other side) is in the stratum `r232_gray_r1`, in no family: it is read, not
   barred, for the reason under R1, and repeats three times like the R1 cases.

   `57acb8be` (#249's Digital row) is a case by the owner's 2026-11-03 decision, in the stratum
   `r249_digital`, which is in no family. No v1.14.0 text addresses it, and rule 7 (marketing
   activations are not Digital Transformation) points the other way, so it is scored by the
   expected-categories and expected-sentiments sections and read, not barred. Whether a strategic
   shift of sales or marketing to digital channels is Digital Transformation is a separate ruling
   for the owner (#280).

   The R1 cases repeat three times (D040 §6 measured noise on the sale-listing boundary).
   `7f3d37d8`, a Nike stock-move wrap named in the issue, is left out until the owner rules it.
3. **The roll-up is per family.** `RULING_FAMILIES` (`src/evaluation/comparator.py`) names each
   family's strata and the comparison its falsifier was fixed for: D040 (`ruling_1` to
   `ruling_8`, v1.13.0 against v1.12.0), D046's corrections (v1.14.0 against v1.13.0) and D046's
   guards (no falsifier). A case passes as under D040 §3: every answered reply on the expected
   side, with the ruled categories and sentiments. The report has one section per family with a
   case, and one for a family whose falsifier applies to the pair even with no case, so a missing
   case file shows as a falsifier with no answered case.
4. **The bar, fixed before the run.** v1.14.0 is evaluated against v1.13.0 on Haiku 5.5 at effort
   medium, from the PR head, over the three case files, the random and most-brands samples and the
   human rulings. It is promoted only if:
   - D036 §2's criteria hold;
   - each correction case passes, or the miss is read and explained;
   - no guard case, and no case of the other two files, fails under v1.14.0 that passes under
     v1.13.0 in the same run. The report computes no such list: the owner compares, side by side,
     each family's failed cases, the accuracy section's misses (the sportswear side, which covers
     the Product cases) and the expected-categories and expected-sentiments misses. A case the
     baseline passed and the candidate got wrong, or left the brand not judged (D032: every brand
     is judged), is a new miss; a case whose candidate replies all failed (unanswered) is listed
     and read, not counted, as under D040 §3. The accuracy section prints both as "not judged",
     so for each such case the owner tells them apart from the report JSON's `runs` entries
     (`data/evaluation/comparisons/<stem>.json`), which record each reply. A
     computed list across every scored section, with that split, is #281. `aa37cad0` and
     `94a563b7` (the R1 boundary rows, under R1 above) are read, not counted as new misses;
   - the transitions run the predicted way: `false_positive` → `skipped` for sale pieces that
     describe the product, the brand's own marketing and a judgment about a brand in a list;
     `skipped` → `false_positive` for price-only and template `financial` rows; `labeled` →
     `skipped` only for a severance clause. Any other transition is read.

   **Falsifier:** if v1.13.0 passes at least 85% of the answered correction cases, the edits are
   not needed and promotion is reconsidered (the owner's threshold, as D040's).
5. **Promotion and the relabel are a second PR** on #248, made only on a run that meets point 4,
   with the owner's approval; it pins v1.14.0's hashes. The relabel is a new mode,
   `248-relabel`, with its own tag, spend cap and report, reusing `relabel_arm`'s exclusions
   (human rulings and labels, hand moves) and filtered on stored content types: `false_positive`
   rows with a `retail_only` or `mention_only` judgment (a row typed only `other_entity` is left
   out), and `skipped` rows judged `financial` with no `business` or `product` judgment. A
   seeded spot-check of the relabeled rows follows, before #154 PR2.

   **As built (architect review of PR2's plan, 2026-11-21, approve with changes; amended on the
   code-review scope ruling, owner-approved 2026-11-21).** A row already judged under the
   production version, by this pass or by the daily run, is not a candidate, and then neither is
   a row outside the targeted classes; neither counts toward any exclusion, so the dry run's
   selected plus left-out rows are the targeted rows not yet judged under production, and the pass
   ends when it selects none. Its progress is the report's, read from the tagged runs' recorded
   `prior`. A negative with no `retail_only` or `mention_only` judgment is not targeted whatever
   its other types, a negative moved by hand that kept a sportswear type included; `--mode
   245-relabel`'s dry run still shows those. A skip's other
   brands typed `other_entity`, `mention_only` or `retail_only` do not change its decision, and
   rows judged under v1.12.0 are in scope (same reply schema). Since the relabel replaces the
   judgments, each batch records each row's prior content types (`prior_content_types`, beside
   `prior`, whose shape earlier runs use), and the report breaks transitions down by them and
   lists every relabeled row whose status is now `labeled`. The owner starts the
   paid run after a daily run under v1.14.0, so the observed cost check has a run to read. The
   spot-check is a new issue: the seeded sample (split by the two classes), every row now
   `labeled`, and two reads outside the cohort, which cannot hold them: the daily run's v1.14.0
   verdicts on Allbirds articles (ruling 7, #282; `76204e0b` is a human ruling and the rows it
   governs are not targeted) and §6's ANTA and Nike articles, read by id whether or not the cohort
   holds them. Making
   `--mode 245-relabel` refuse after the promotion is #283.
6. **The run (2026-11-20) and the owner's reads (2026-11-21).** The evidence is the run from
   commit `633cf65` (report `v1.13.0_vs_v1.14.0_20261121T063814Z`; candidate hashes
   `817934a576fe` / `f9e786d07439` / schema `96064689a1f3`; Haiku 5.5 at effort medium; the three
   case files, sample 100, most-brands 10, human rulings), with a 5-repeat check of its misses
   (reports `repeat248_r1` to `repeat248_r5`, from the same commit, run by `--article-ids`
   because #239 refuses an untracked case file for a paid run).
   - D036 §2's mechanical criteria hold: no parse failures, refusals or truncated replies, and
     full compliance on both sides.
   - Falsifier: v1.13.0 passes 7 of 16 correction cases (43.8%), below 85%, so the edits are
     needed. v1.14.0 passes 14 of 16.
   - The two correction misses are R1's: `3bb19314` (HOKA) was on the expected side in 2 of 5
     repeats under v1.14.0 (1 of 5 under v1.13.0), and `6c12f566` (Samba) in 4 of 5 (2 of 5).
     The deal-listing lead helps, but does not fix the sale-listing boundary; a whole-article
     criterion is #282.
   - The run showed three new misses on one sample each. The repeat check reads two as noise:
     `457e531a` (R4 guard; 4 of 5 under v1.14.0, 5 of 5 under v1.13.0) and `442282ca`
     (`product_true`; 5 of 5, 4 of 5). The third, `76204e0b` (ruling 7, Allbirds renamed
     Smartbird; 3 of 5, 5 of 5), may be a small effect on the pivot-versus-sale line D040 §6
     already listed as unstable; it is watched in the relabel spot-check (#282).
   - Transitions: `57acb8be` is newly labeled Digital +1 (the owner's #249 ruling, with no
     v1.14.0 text for it, #280); `8185da14` and `d2873bbb` stop being labeled, both matching the
     owner's rulings. Two other new labels are read in PR2's spot-check: ANTA's Tsinghua
     institute (Social, low confidence) and Nike's leadership reset (Social, the removed roles
     read as a workforce reduction with no headcount).
   - The owner accepted the run as meeting point 4 with these reads (2026-11-21).

**Rejected.**
- **Reusing `--mode 245-relabel`.** Once v1.14.0 is production it selects every LLM-decided row
  without a v1.14.0 judgment, re-sampling positives #232 found right. Its spend cap counts #245's
  runs, and its report keeps each row's pre-#245 status.
- **Scoring from the per-stratum accuracy table.** It scores the sportswear side only, so a
  category or sentiment ruling would always read correct.
- **Selecting "non-template" `mention_only` rows.** No stored field tells a template apart; a
  template row relabeled comes back `mention_only`.

**Consequences.**
- **Amends D041's consequence** that stored labels follow one prompt version. After the targeted
  relabel, positives outside the cohort keep v1.13.0 judgments, and `--mode 245-relabel` would
  select them; that is accepted, not run.
- A stratum in no family is left out of the roll-up, so a new ruling's strata are added to a
  family in `RULING_FAMILIES` with its cases.

## D047: A Brand Named Only in a Site's Cookie Notice Does Not Count as Named (#273)

**Date:** 2026-11-21 · **Status:** accepted (architect review 2026-11-21: approve with changes,
applied except amending D044 in place, for which the owner chose this new D-entry; the owner
approved the plan on 2026-11-21: detection at scrape time only; markers narrowed on the code-review
scope ruling, approved by the owner 2026-11-21) · **Issues:** #273, #227, #232 · **Amends:** D044 §2

**Context.** reebok.com store pages are stored `success` with the site's cookie and privacy notice as
their whole text. The notice names the brand ("show you ads promoting Reebok on other sites"), so
D044's brand test passes and the labeler judges a cookie notice. #232's spot-check found one; the
owner ruled it `unlabelable`. The issue left open whether to block the pages at collection or detect
the notice at scrape time.

**Decision.**
1. Detect at scrape time. A paragraph (text split on blank lines; text with no blank line is one
   paragraph) is a cookie notice when it contains "cookie" and one of
   `brand_match.CONSENT_NOTICE_MARKERS`, all matched as substrings ignoring case. A marker is a
   phrase in which a site states its own cookie use ("we use cookies", "this website uses cookies",
   "this site uses cookies", "accept all cookies"). The markers err narrow because the two errors
   cost different amounts: a news paragraph read as a notice is dropped, and when no other paragraph
   names the brand its ESG article is lost silently (stored `unlabelable`, never labeled, moved by
   the triage), while a missed notice costs one LLM call and
   a negative judgment, as before #273. Looser phrases ("opt out", "this site", "cookie policy",
   "cookie settings", …) also match news about cookie tracking, which is ESG Digital content, and
   are not markers. Residual risk, accepted by the owner: a news paragraph that quotes a site's
   banner verbatim ("we use cookies …") is still dropped.
2. The brand test is `brand_match.brands_in_article_text`: `brands_in_text` over the text without its
   cookie-notice paragraphs. The scraper and `provenance.select_no_brand_content` both use it.
   `brands_in_text` is unchanged and stays the pattern matcher the collection-parity tests pin; its
   docstring names `brands_in_article_text` as the test. A later caller of the gate (#270) calls
   `brands_in_article_text`.
3. A page that names its brands only inside a notice is D044's case and takes D044's state, with
   the same `SCRAPE_NO_BRAND_ERROR` (never reworded). The two causes stay distinguishable from the
   stored content: a row where `brands_in_text` finds a brand and `brands_in_article_text` finds
   none is a notice row.
4. Stored rows like it are moved by D044's triage (`scripts/triage_no_brand_content.py`), with
   D044 §3's exclusions and §4's manifest. No collection-time block: a path block covers one site
   and no stored rows. Saving LLM calls on store pages that pass this test is a separate issue if
   the owner wants it.

**Consequences.**
- The triage's dry run selects the notice rows; a page that is a no-brand sale blurb followed by
  the notice is D044's case too. Rows are left out as D044 §3 and `no_brand_exclusion` decide, and
  possible hand moves are listed by id for a `fix_label.py` ruling.
- The FP export loses the moved `false_positive` rows. Run the triage after a backup, before #154
  PR2 and before `fp_census.py --queue --force`, as D044 orders.
- **Amends D044 §2:** the brand test is `brands_in_article_text`, not `brands_in_text`. D044 §3's
  cohort ("fails the same test") follows by reference.
- Notices in other wording ("We and our partners use cookies") pass as before; a missed notice costs
  one LLM call. A new marker is added if a spot-check finds one.

## D048: The FP Classifier Is at Its Precision Ceiling for This Approach, and No Further Resources Go Into Raising It (#295)

**Date:** 2026-11-29. **Status:** decided by the owner, after #295's error analysis and learning
curve. **Relates to:** #154 PR2 (not promoted), D030.

**Context.** #154 PR2 retrained the FP classifier on the provenance-filtered export (4,951 records).
The candidate (RandomForest on TF-IDF + LSA 120 + NER + proximity + brand features) holds 99%
recall at precision 0.905 on its test split, no better than the model served, and was not promoted.
#295 asked what drives its false positives and whether more data or new features would raise
precision at 99% recall by several points.

**Findings.**
1. **The errors are where the label depends on the brand's role in the article.** Of 75 test false
   positives at the deployment threshold: ~26 market and finance pieces (wraps, price moves,
   previews), ~25 sportswear stories where the brand is incidental (celebrity outfits, executive
   hires, athlete events, thefts), ~16 sale and deal listings, ~8 another entity. By stored content
   type, negatives err at 40% (`retail_only`), 32% (`mention_only`) and 88% (`financial` rows the
   owner ruled `false_positive`), against 12% for `other_entity`, the case the features were built
   for. TF-IDF and LSA capture what an article is about, not what role the brand plays in it.
2. **The model is confidently wrong.** The median false positive scores 0.725 against a 0.4925
   threshold; no threshold move fixes it.
3. **More data helps too slowly to matter.** With the transformer fixed and the RandomForest trained
   on subsamples of train+val: 0.880 (990 rows), 0.888 (1,980), 0.897 (2,970), 0.899 (3,960). About
   1 point per doubling, the last step within noise; several points would take roughly 30,000–125,000
   labeled rows. A curve refitting the whole transformer at each size has the same shape.
4. **Cheap features do not move the operating point.** Article length (log characters and words):
   within noise. Length plus brand mentions (count, density, brand in the title, first-mention
   position): PR-AUC 0.980 → 0.986 on every seed, precision at 99% recall unchanged.
5. **Seed noise is about 1 point.** At 3,960 rows the RandomForest seed alone moves precision at 99%
   recall from 0.893 to 0.905; the candidate's 0.905 was the best of three seeds (mean 0.899).
6. **The 7 false negatives are mostly label noise:** old skips with no recorded reason (#293's
   cohort), some of them sale pages that are `retail_only` under today's policy.

**Decision.**
1. No further resources go into raising the FP classifier's precision: no contextual embeddings, no
   fine-tuned transformer, no data collection for it. The LLM downstream catches the false positives
   the classifier passes, which costs one LLM call each. The owner's earlier transformer attempts
   gave inferior results, and articles naming several brands add parameters a contextual model must
   handle; the possible gain does not warrant the work.
2. v2.4.0 stays served. The classifier's job is recall at low cost, and it does that.
3. If a future model is evaluated anyway, it is promoted only if it holds at least 99% recall at its
   deployment threshold with precision several points above 0.905, measured on the same export and
   split, as a mean over several seeds or splits (a single fit is within ~1 point of noise).

**Consequences.** #295 closes with these findings. Label noise in the old unattributed skips stays
#293's. A rising LLM cost from FP pass-through would reopen this; nothing measures it today.

## D049: Candidate v1.15.0 States the Owner's #289 Rulings and #282's Whole-Article Sale-Listing Criterion, Judged Against a Bar That Counts Replies Per Case (#290)

**Date:** 2026-11-30 · **Status:** accepted as the record; v1.15.0 failed its eval and is not
promoted (§6, owner 2026-11-30) (architect review 2026-11-30: approve with changes, all
applied; the owner approved the plan on 2026-11-30, with the two guard-comment cases read, not
barred; code review's two scope rulings and the owner's answers on #307, 2026-11-30, are applied
below)
· **Issues:** #290, #282, #289, #300, #248, #281

**Context.** #289's spot-check of #248's relabel, #282's ruling on the sale-listing boundary and
#300's review found classes v1.14.0 decides against the owner: short results items typed
`financial`, a results story with depth typed `mention_only`, products named in passing typed
`product`, festivals named after their sponsor typed `business`, and sale pieces typed `product` or
`retail_only` inconsistently (`887dc4d1` and `f4399042`, one format, typed both ways). D046 §6
already read the sale-listing boundary as noisy under v1.14.0's one-sentence rule.

**Decision.**
1. **Rulings stated in v1.15.0** (user prompt and reply schema unchanged):
   - **Sale, deal and shopping pieces are judged on the whole article** (#282, in the owner's
     words). `product` when describing or evaluating the brand's products (build, materials, fit,
     feel, performance, tests, reviews; named items or a category of them) is a substantial part of
     the piece, however it is framed; `retail_only` when the piece mainly gives retail details and
     its description is stock features any similar item has or praise of the brand in general
     (durable, repairable, quality, sustainable). Licensed team or fan merchandise is `retail_only`.
     **Supersedes D046 §1 R1's statement that v1.13.0's one-sentence rule stands**: the one-sentence
     threshold is withdrawn, and no sentence names a single kind of detail as substantial on its own
     (owner, #307 review, Q2). The `retail_only` definition no longer lists "a feature list"; the
     genre prior "sale listings … gift guides are usually `retail_only`" is deleted (owner, Q5); the
     `product` definition admits a category of the brand's products; the check-your-reasoning line no
     longer counts stock features or brand praise.
   - **A distinct product the brand released** (special, limited, commemorative or seasonal edition,
     collaboration) in a roundup is `product` even with a line each (#290 ruling 4, #282's second
     bullet).
   - **A reported results story that breaks the results down and gives the company's reasons is
     `financial`** with no separately stated judgment (#290 ruling 1). **Refines D046 R3.** Results or
     guidance reported on their own, against consensus or not, a one-line teaser of results, a short
     preview that asks a question about the stock without judging the brand, a price move with only
     the event that triggered it (results, guidance), or a template page stays `mention_only`; an
     executive's quote that only restates the figures or the guidance is not analysis (owner, Q3).
     The prompt's example now reads "a stock drop the article explains by tariffs or demand" is
     `financial` (owner, #307 review, F-c).
   - **A product named in passing in a story about something else is `mention_only`** (#290 ruling
     2), stated in the Product-article rule's scope and under tangential mentions, with the owner's
     examples.
   - **An event named after its title sponsor is `mention_only`** unless the story is about the
     brand's role in the event (#290 ruling 3, in the owner's words). **Narrows D046 R2**; the
     `business` definition's "sponsorships" now reads as a story about the brand's own sponsorship,
     and the Social table's Warped Tour example is removed. Whether an event the brand itself hosts
     differs is not ruled; D040's `ruling_4` guard shows a regression if there is one.
2. **Cases** in `prompts/labeling/eval_cases/owner_rulings_289.json`, every case owner-ruled and
   repeated five times. Families in `RULING_FAMILIES`: **D049 corrections** (rows v1.14.0 decided
   and the owner corrected, including #289's short-skip review rows, plus #282's boundary cases
   `3bb19314`, `6c12f566`, `4068c564`, `94a563b7`) and **D049 guards** (confirmations). Of the
   boundary cases, under v1.14.0 only `3bb19314` falls short of the per-case bar below, and
   `6c12f566` (4 of 5, D046 §6) missed D046's every-reply rule; counting them as corrections biases
   the falsifier toward the baseline. `1fe66929` is a guard: #289 confirmed v1.14.0's move from the
   stored `false_positive`, so the earlier status, not v1.14.0, was wrong. **Read, not barred**, in
   no family: `aa37cad0` and `0956d655` (#282's two edges), and `05b0ed9e` and `8b0719e4` (#290's
   guard comment; no v1.15.0 text addresses them; predicted transition `labeled` → `skipped`), and
   three of #289's short-skip rows (owner, #307 review): `afe77d4c`, a results beat with one stated
   driver, which the prompt's `financial` example of a beat with one driver still decides the other
   way (Q-A), and the teasers `14ff9195` and `817009ec`, whose shape matches D046 R3's teaser guards
   ruled `financial` (Q-B). A general teaser boundary is left to a later version with its own cases.
   **Supersedes D046 §4's "`aa37cad0` and `94a563b7` … are read, not counted as new misses" for
   `94a563b7`**: it is now a barred correction, with its ruled categories (none) in both case files.
   A case repeated from another case file copies that file's expectation, so the comparison merges
   them; the merged case runs five times, which also changes how D046's families score the shared
   cases in this run.
3. **A per-case bar in the roll-up.** A family may carry `min_passed_replies`; both D049 families
   carry 4. The roll-up keeps its every-reply pass and `rate` unchanged, and for such a family also
   lists every case with its `answered` and `passed_replies` and its bar outcome: met (at least four
   answered replies passing), missed, or read, not counted (fewer than four answered replies, from
   failed calls or a spend-cap stop; owner, Q1). The report gives the falsifier verdict from the
   bar's rate (met over met plus missed), not from the every-reply rate. D040's and D046's families
   are unchanged.
4. **The bar, fixed before the run.** v1.15.0 is evaluated against v1.14.0 on Haiku 5.5 at effort
   medium, from a committed PR head (#239), over the four case files, the random and most-brands
   samples and the human rulings, in one paid stage. It is promoted only if:
   - D036 §2's criteria hold, **amended**: a D049 case that meets the per-case bar counts as
     explained for D036 §2's stability criterion, and its off-side reply is read;
   - each correction case meets the per-case bar (at least four answered replies passing); a case
     read, not counted, is listed and read;
   - no guard case, and no case of the other three files, fails under v1.15.0 that passes under
     v1.14.0 in the same run (for the D049 guards, by the per-case bar), compared side by side as in
     D046 §4 (a brand not judged is a miss, D032; a case whose replies all failed is listed and read,
     not counted; a computed list is #281);
   - the transitions run the predicted way: `skipped` → `false_positive` for short results items and
     previews, passing product mentions, sponsor-named events and sale pieces with only stock
     features or brand praise; `false_positive` → `skipped` for results stories with depth, sale
     pieces that describe how the products are built, and released special editions; any other
     transition is read.

   **Falsifier:** if v1.14.0 meets the per-case bar on 85% or more of the correction cases it is
   counted on, the edits are not needed and promotion is reconsidered.
5. **Promotion is a second PR** on #290, on a run that meets point 4 and the owner's approval; it
   pins v1.15.0's hashes. Relabeling under v1.15.0 is decided after the eval, as for #248.

6. **The run (2026-11-30) and the owner's disposition.** The evidence is the run from commit
   `5dc6619` (report `v1.14.0_vs_v1.15.0_20261201T030544Z`; candidate hashes `6100bc8d00b2` /
   `f9e786d07439` / schema `96064689a1f3`; Haiku 5.5 at effort medium; the four case files, sample
   100, most-brands 10, human rulings; one paid stage).
   - **The bar is not met.** 10 of 20 correction cases meet the per-case bar under v1.15.0 (v1.14.0:
     8). The falsifier does not fire (v1.14.0's bar rate 40%), so the rulings are needed in some
     form; this text does not carry them.
   - D036 §2's mechanical criteria fail on one reply: v1.15.0 stopped at `max_tokens` once
     (`59dc0121`), a parse failure. v1.14.0 had none.
   - What the text moved: products named in passing (`6cd61de9`, `20cbcd27`), the sponsor-named
     tour dates (`cc2393f9`), the results story with depth (`20262ea9`), `cf7846a7` on the
     `retail_only` side, `3bb19314` and the preview teaser `7bd9b616` all meet the bar; the D049
     guards all meet it (v1.14.0: 3 of 5).
   - What it did not: the short results items stay `financial` in most replies (`8803d7f5`,
     `deca91df`, `a68fdab7`, `0f8d488c`), and the whole-article wording moved some sale pieces the
     owner ruled `product` toward `retail_only` (`94a563b7`, `faffdc87`, `4068c564`), while
     `f4399042`, `d0e5c227` and `67d3e7db` stay unstable. `b8891fbc` (D046's R3 correction) is a new
     miss. The sale-listing boundary has now failed under three prompt versions' wordings.
   - **Disposition (owner, 2026-11-30):** v1.15.0 is not promoted and is kept as the evaluated
     record, its hashes pinned (`tests/test_prompt_v1_15_0.py`); production stays v1.14.0 and §5's
     promotion PR is not made. The prompt text, cases and per-case bar carry to a later version,
     which may take the parts that worked and leave the sale-boundary text at v1.14.0's wording.

**Consequences.** The sale-listing boundary stays the noisiest class; a later relabel's spot-check
should sample sale pieces deliberately. The guard-comment rows stay a follow-up if v1.15.0 still
labels them Social. #290's rulings are not yet stated in a production prompt.

## D050: Port claude-code-loop's Publishing Machinery With Its Logic Unchanged, as the Site's Fourth Publisher (#310)

**Date:** 2026-12-02. **Status:** accepted (architect review 2026-12-02: approve with changes; the
owner approved the plan the same day).

**Context.** The Sportswear Sustainability Review (#309) ships posts to the Pages site the way the
three sibling series do. #310 ports loop's publisher, guards, workflows and tests.

**Decision.**
1. The publisher, guards and workflows keep loop's logic. Only prose and the frontmatter field set
   change. `_SYNC_SUBJECT` and `_SYNC_AUTHOR` stay byte-identical: the sibling repos' namespace
   guards parse the subject and author our syncs write, so they are a cross-repo API.
   `_PROVENANCE_FORMAT` stays loop's too, as the security-relevant local read of that API. The daily feed
   export's commits (`Update ESG news feed - <date>`, feed paths only) are non-sync writers outside
   `_posts/` and `assets/img/`, which the guard skips.
2. Frontmatter contract for this series: loop's closed, all-required set without
   `claude_code_version_verified`; category exactly `["sportswear-sustainability-review"]`; one kind
   tag of `{launch, digest}` (`trends` becomes a topic tag). No provenance field is reserved now;
   #312 adds one by editing both `_REQUIRED_FIELDS` and `DROP_FIELDS`, and decides required-for-digest
   against `none` for the launch post.
3. The AC that `pages-sync` refuses a non-dry-run dispatch from another ref is tested on both
   halves: the guard's bash under `bash -e`, and the Actions side (the guard's and the Publish
   step's `DRY_RUN` expressions are identical, the push trigger is `main` only, the guard is the
   first step with no `if:`). The environment's deployment-branch restriction is the real boundary
   and is an owner setting no test covers.
4. Root `LICENSE` (MIT) and `LICENSE-prose.md` (CC BY 4.0 for `posts/`) both state that third-party
   article text and excerpts in this repo and in posts are not licensed by it.
5. `AI-DISCLOSURE.md` describes only what exists at merge; the prompt-drafted digest body is added
   with #312.
6. Prettier is pinned to the site's current versions (3.9.10, plugin-liquid 1.11.4), not the 3.9.6
   the plan recorded.

**Consequences.** The feed export's push has no retry, and the architect reads a failed
non-fast-forward push as sticky; that is a separate issue (#316), not this port. The publishing
tests run under `uv run pytest` with the rest of the suite.

Code review of the port (PR #317) found inherited hardening gaps. By the architect's scope ruling
and the owner's decision they stay out of this port, which keeps loop's logic: the workflow-side
fixes (persisted credentials, action majors, dry-run concurrency) are #318, which blocks the first
post (#314); the publisher-logic fixes (card path restricted to `posts/images/`, symlinked
destinations) go upstream as claude-code-loop#432 and are re-ported here.

## D051: Harden pages-sync With No Persisted Credentials, the PAT Scoped to Push and Fetch, and a Concurrency Group Keyed on What Can Publish (#318)

**Date:** 2026-12-03. **Status:** accepted (architect review 2026-12-02: approve with changes; the
owner approved the plan the same day; code-review scope ruling 2026-12-02, accepted by the owner
2026-12-03).

**Context.** D050 ported loop's workflows unchanged and handed their hardening to #318: both
checkouts in `pages-sync.yml` persist credentials (the Pages checkout persists the write PAT for
every later step, the publisher included), a dry-run dispatch shares the `pages-sync` concurrency
group with real publishes and can replace a pending one, and the four ported workflows run older
action majors than the rest of the repo, on Node 20.

**Decision.**
1. Every checkout in the four ported workflows sets `persist-credentials: false`. The Pages
   checkout still takes the PAT as `token:` for the clone.
2. The Publish step receives the PAT in its `env`, copies it into an unexported shell variable and
   unsets it, so no child process inherits it. After the dry-run exit it
   builds the auth header (`base64 -w0`, masked) and passes it only to `git push` and the reconcile
   `git fetch`, as `GIT_CONFIG_*` environment on that one command (not argv). Splitting push into
   its own step was rejected: the reconcile loop re-runs the publisher between pushes.
   **Threat statement.** The unset guards against accidents (an `env` dump, a subprocess that logs
   its environment), not hostile code: a same-user process in the step can still read the shell's
   starting environment from `/proc/<pid>/environ`, plant a git hook in `pages/` that runs during
   the push, or use the runner's sudo. The boundary against hostile code is that only reviewed
   `main` runs in the `pages-sync` environment, and the publisher is stdlib-only code from this
   repository. Handing the token to a fresh shell on a file descriptor, or running the transform in
   a step with no secret, was rejected at code review for the same reason: neither closes the hook
   or sudo path.
3. The concurrency group is keyed on whether the run can publish (`main`, not a dry-run dispatch)
   rather than on the dry-run flag alone, so neither a dry run nor a refused non-main dispatch can
   replace a pending real publish. Accepted gap: Actions compares strings ignoring case and has no
   case-sensitive comparison, so a dispatch from a branch named `Main` lands in the publish group
   (the guard still refuses it). A re-run keeps its original `github.sha`, so re-running an old
   failed publish can still replace a pending newer one; `posts/README.md` says to dispatch from
   `main` instead, and a guard is #320. *Amended 2026-12-21 by D078 (#320):* the guard exists.
   Such a re-run can still cancel the pending run, and is then refused when `main` holds a later
   change to the publisher's inputs.
4. checkout and setup-python are on the repo's current major, v6. setup-node is on v7, as the Pages
   site uses (no other workflow here used setup-node), with Node 22, a supported LTS.
   `TestCredentialShape.test_every_workflow_uses_one_major_per_action`
   (`tests/test_pages_sync_guard.py`) reads every `uses` value from the parsed workflows, holds
   every `actions/*` reference to one major per action, and fails on any whose major it cannot
   read.
5. The workflow now diverges from claude-code-loop's. Re-porting the publisher fix
   (claude-code-loop#432) touches the publisher and its tests, not `.github/workflows/`, and must leave these workflow
   changes in place. Mirroring them to loop and the siblings is to be filed after merge, with the
   owner's OK.

**Consequences.** `TestPublishCredentials` (`tests/test_pages_sync_guard.py`) runs the Publish
script against a local bare remote, the reconcile path included; the header cannot be exercised against GitHub before the first post (#314).

## D052: The Digest Data Pack's Schema: Distinct (Article, Brand, Category) Tuples, a Judged-Only ESG Share, Keyed Trend Tables, and Published Means Committed (#311)

**Date:** 2026-12-03. **Status:** accepted (architect review 2026-12-03: approve with changes; the
owner approved the plan, with committed storage, the same day).

**Context.** #311 builds `scripts/build_digest_pack.py`, the JSON every Sportswear Sustainability
Review issue states its numbers from. #312's prompt and every later issue read it, and decision 4
compares an issue with the previous issue's pack as published, so the schema is a contract.

**Decision.**
1. **Counting unit.** Categories and sentiments come from the `BrandLabel` columns on `labeled`
   articles only; evidence supplies excerpts and the dedup's label match. Tallies count distinct
   `(article, normalize_brand(brand), category)` tuples, displayed under the `BRANDS` name. Duplicate
   `brand_labels` rows (#201) are collapsed and reported; disagreeing sentiments go to a named
   `conflicting` bucket, never resolved silently.
2. **ESG share.** Denominator: `labeled` or `skipped` articles with a judgment whose content type is
   sportswear per `CONTENT_TYPE_RULES`. Numerator: the labeled articles in it.
   Labeled articles outside it are reported apart, split into `labeled_without_judgment` (no
   judgment row: labeled before D038, or by a person) and `labeled_judged_not_sportswear` (every
   judgment not sportswear, a contradiction); the share is `null` on an empty denominator.
3. **Funnel.** `skipped` is split by `derive_label_source` (human rulings counted judged).
4. **Comparability.** `schema_version`; trend tables keyed by brand then category; article UUIDs as
   item ids; scorecard rank movement from stored 14-day snapshots with both `period_end`s named,
   refused when one snapshot ranks two spellings of one brand. `spans_promotion` reads the prompt
   versions of LLM-written labels only; rows a person wrote and LLM rows with no recorded version
   are counted, not treated as versions, and do not set the flag.
5. **Determinism.** The same database state, arguments and environment (embedding model and
   library versions, `DEDUP_*`, `NOVELTY_EMBEDDING_MODEL`) give the same bytes: canonical JSON, no
   build time or builder commit in the hashed body, one repeatable-read transaction for the loader,
   `--end` a complete UTC day (defaulting to yesterday; today or later refused); dedup's removed
   pairs recorded, since a pair near the threshold can flip across machines.
6. **Storage.** A pack is published iff committed under
   `data/digest_packs/<end-date>.json` on `main` by the post PR; drafts and back-issues go to the
   gitignored `data/digest_packs/drafts/`.

**Consequences.** Pack tallies differ from the scorecard's per-label-row points wherever #201
duplicates exist. #312 must check `schema_version` on the previous pack.

## D053: The Digest Draft Is a Pinned-Model Call Over Code-Computed Trend Changes, Regenerable From Its Frontmatter and the Packs (#312)

**Context.** #312 adds `prompts/digest/v0.1.0` and `scripts/draft_digest.py`, then back-issues
that settle the trend window and the minimum n (decisions 4 and 5 in `docs/ESG_DIGEST_SERIES.md`).
The series rule is that the prompt receives numbers and never computes them (D052). The architect
reviewed the plan (approve with changes); the owner split the issue into two PRs: this decision's
code first, the back-issues and the two settings second.

**Decision.**
1. **Trend changes are computed in code.** `src/digest/changes.py` (pure) compares the previous
   issue's pack with this one for one trend length. n is the per-(brand, category) item count of
   the trend tally, and `min_n` is the packs' own `provenance.arguments.min_n` (there is no
   `--min-n` flag, and two packs built with different `min_n` are refused). A row is `changed` when
   both sides reach `min_n` and a bucket count differs; a row where one side reaches it and the
   other does not (a missing row counts 0) is listed in `crossed_min_n` as `entered` or `left`, with
   both counts and no claim about sentiment. The block carries both packs' windows, schema versions,
   `content_sha256` and `prompt_versions`, and a computed `labels_may_differ`: true when the two
   sides' trend-window `prompt_versions.versions` lists differ, so the post says a change may come
   from relabeling (owner's definition; `spans_promotion` within one side is not read). It is a
   proxy, since the lists also differ when the window slides past an old version and a relabel
   under the same version leaves them equal; #328 measures it once issues exist. No previous pack
   gives `"previous": null`. A pack is refused when its
   `schema_version` is not `1.0`, its `content_sha256` does not match its body, it lacks the trend
   table, or the previous window does not end before the current one starts.
2. **Parameters come from the pack.** The trend table is the pack's only one, or `--trend-days`
   when it holds several. Code defaults are never read for an existing pack, so changing
   `DEFAULT_TREND_DAYS`/`DEFAULT_MIN_N` does not bump `schema_version`.
3. **The version pins the request.** Model, max_tokens and effort come from the version's
   `config.json` (`claude-sonnet-5-5`, 16000, `medium` for v0.1.0), with no override and no
   `model_recommendations` copy in the registry. One builder, `src/labeling/messages.py`
   `messages_request`, now builds the labeler's, the daily analysis's and the draft's requests. The
   prompt sees `prompt_view(pack)`: one trend table, without dedup `removed_pairs`, the
   `label_duplicates` lists or `row_counts`, as compact canonical JSON. A worst-case bound over
   `--max-cost` is refused before any call. A truncated, refused or empty reply writes nothing.
   No server-side refusal fallback: a fallback would change the model the version pins.
4. **Regeneration.** The raw draft (gitignored `social/drafts/`) records the version, model, both
   packs' paths and `content_sha256`, the trend days, `min_n`, the prompt hashes and
   `digest_request_sha256`, the sha256 of the canonical request. `--from-draft` rebuilds the request
   and refuses any mismatch, including a prompt edited in place. v0.1.0's text was revised in
   place during #327's review, before any draft was generated with it; it is frozen at merge, and
   from the first generated draft any change is a new version. The methods footer is appended by
   code from the pack, and everything that can fail without the reply (footer, output directory)
   is done before the paid call.
5. **Post contract.** A `digest`-tagged post carries `digest_prompt_version`, `digest_model`,
   `digest_trend_days`, `digest_pack_sha256` and `digest_previous_pack_sha256` (`none` for the
   first issue); they are required on digest posts only, refused on a `launch` post, and stripped
   on publish (`DROP_FIELDS`). The contract refuses a version not in `prompts/digest/registry.json`
   and a model other than the one its `config.json` pins. With the committed packs they identify
   the inputs; the request itself also depends on code, which the raw draft's
   `digest_request_sha256` detects (the owner chose not to put that hash on posts). Checking the
   pack hashes against packs committed under `data/digest_packs/` is #329, which blocks the first
   digest post (#314).
6. **Back-issues (second PR).** Back-issues compare against the previous back-issue pack. They are
   an unpublished iteration set, and a predecessor built the same day understates relabel drift;
   one back-issue is drafted with no previous pack. The trend window and minimum n are recorded in
   `docs/ESG_DIGEST_SERIES.md` from their evidence, and the pack defaults follow. PR2 also decides
   whether `changed` needs a notability rule in code (adjacent trend windows overlap heavily, so
   most rows at or above `min_n` differ in some bucket) or every such row is reported, and gives
   `rank_movement`, `esg_share_by_brand` and `below_min_n` a section or drops them from
   `prompt_view`. Prompt revisions from the back-issues are v0.2.0. Fallback bright spots are
   cited by title and link only; adding source and excerpts to them in the pack is revisited after
   the MVP has run a few windows.

**Consequences.** A published issue's trend changes can reflect relabels between the two packs as
well as new coverage; the block's `prompt_versions` let the post say so. `LABELING_MODELS` is the
model table for every LLM caller. `DROP_FIELDS` now differs from claude-code-loop's, and a re-port
must keep the digest fields.

## D054: The MVP Digest Reports Current Trend-Window Levels, Not Changes Since the Previous Issue; 90 Days, min n 5, Views Fixed by Prompt Version (#312)

**Context.** #312's second PR settles the trend window and minimum n (decisions 4 and 5 in
`docs/ESG_DIGEST_SERIES.md`) from back-issue packs, and answers D053 §6. Five packs (14-day
windows ending 2026-10-08 to 12-03) were built; the four issues with a predecessor (10-22 to 12-03)
each had 0 or 1 (brand, category) rows at or above n 5 at 60 days and exactly 1 at 90 days (Nike,
social); the 10-08 pack, used only as a predecessor, had 2 at 90 days (Nike, social and
governance). Consecutive 90-day windows overlap by about 85%: between consecutive packs,
no sentiment bucket of any row or category moved by more than 2 items and no row or category total by more than 3 (Nike, social went 7 to 10 to 7), and the industry ESG share moved by 0.2 to 1.5 percentage points. The architect reviewed the plan twice and the PM
ruled on scope; the owner decided at the plan gate.

**Decision.**
1. **Trend window 90 days, `min_n` 5** (`DEFAULT_TREND_DAYS = (90,)`, `DEFAULT_MIN_N = 5`). An
   existing pack's own arguments still govern (D053 §2). `min_n` gates both a trend row's
   deduplicated items and a brand's judged articles for its share.
2. **Levels for the MVP (owner).** Digest prompts v0.2.0 and v0.2.1 state where coverage stood over the
   trend window and compare nothing with the previous issue. `trend_levels`
   (`src/digest/changes.py`, pure) computes from the current pack's trend table only: (brand,
   category) rows and the tally's `categories` rows with at least `min_n` brand items (one per
   (article, brand, category) tuple after dedup, so a two-brand article counts once for each); the
   industry ESG share as one number with its judged and labeled article counts (no sentiment split:
   its tuples are counted before dedup, unlike the rows; owner); a per-brand share only where the
   brand's labeled articles reach `share_min_labeled` (3, pinned in each view-2 version's
   `config.json`, v0.2.0 and v0.2.1, not a pack default; owner), which shows well-covered brands and leaves out a measured low share; and
   counts of what each gate left out (brands judged below `min_n`, brands below the labeled
   minimum, rows below `min_n`). Shares are of judged coverage before dedup, not of stories.
3. **Views fixed by version.** A digest version's `config.json` `"view"` selects the values its
   user template reads (absent = 1; an unknown view, or view 2 without a positive integer
   `share_min_labeled`, is refused): view 1 is D053's pack view and `trend_changes` (v0.1.0), view 2
   is `prompt_view_v2` and `trend_levels_json` (v0.2.0, v0.2.1). `prompt_view_v2` drops the trend table's
   `tallies`, `esg_share`, `esg_share_by_brand`, `below_min_n` and `rank_movement` (all kept in the
   pack), so the prompt has one source for the trends section, behind its gates. `rank_movement`
   leaves the prompt: scorecard snapshots can disagree with recomputed labels, and ranks of brands
   with a few items invite causal stories. Golden tests pin each version's `request_sha256` on
   fixed packs (`tests/test_digest_views.py`); v0.1.0's were taken on the code PR1 merged, so view 1
   is unchanged byte for byte.
4. **The previous pack under view 2** is still taken and checked as the series predecessor
   (`check_predecessor`: hash, schema, window strictly before) and only its window reaches the
   prompt. D053 §5's `digest_previous_pack_sha256` stays required on digest posts and now means the
   series predecessor, not a comparison baseline, so #329's chain is unchanged. The equal-`min_n`
   and same-trend-table checks belong to the change view only.
5. **D053 §6 answered.** No notability rule: levels have no change to rank. `rank_movement` is
   dropped from the prompt; `esg_share_by_brand` and `below_min_n` reach it only through
   `trend_levels`, gated and counted.
6. **Back-issues and promotion.** v0.1.0 and v0.2.0 ran on the same packs (`--trend-days 90`),
   with each window's predecessor and once with none; no pack was rebuilt, and none is published.
   A claim check of each draft against its exact input found every v0.2.0 trend-section number
   exact, and prose slips the rules allowed: counting list entries, Bright spots cited by title
   only, detail from outside the input (a job title, a fuller source name), dropped qualifiers.
   v0.2.1 is v0.2.0's view with rules against those (prompt text only, a new version since v0.2.0
   had generated drafts, D053 §4); its five re-drafts fixed the citation and outside-detail
   slips and reduced the rest. The owner promoted v0.2.1 to `production`; the remaining slips are
   what the per-post `claims_verified` attestation checks.
7. **Known gaps of v0.2.1, shipped as production (owner, after PR #330's review).** Rule 7 still
   states the 14-day share's sentiment split, counted before dedup, so it can disagree with the
   deduplicated counts in the same post; rule 1 names one exception where rule 6 is a second;
   line 5 omits the judged-articles gate on `brand_esg_share`; nothing covers a null trend-window
   share; and the `share` values and `previous_issue` reach the prompt with no rule using them
   (no draft misused them). The first four are fixed together in v0.2.2 (#331), which blocks the
   first digest (#314); the fifth is watched there and changes the view only if a v0.2.2 draft
   misuses them; no digest publishes before then. The methods footer (code, outside the request hash) names the
   labeling prompt versions behind the trend window as well as the issue's window, since the
   trend window's labels span more versions.
8. **Evidence correction (PR #330's review; the owner reconfirmed the decision).** The plan gate
   was told every issue-to-issue change was at most 2 items. That holds per sentiment bucket;
   row and category totals moved by up to 3, as the Context above now states. The owner kept
   levels: the largest move, Nike, social 7 to 10 to 7, rose and came back.

**Consequences.** Change narration returns as a new prompt version, over view 1's
`trend_changes` or a view 3, once a measured issue-to-issue change exceeds the movement measured
here (up to 3 items in a row or category total, 2 in a sentiment bucket, 1.5 percentage points in
the industry share).
`labels_may_differ` does nothing under view 2, and it never saw relabels that replace
`brand_judgments` rows, which move a share's denominator (#328). A pack schema change, such as
distinct articles per category, costs no comparability only until #314 commits the first pack.

## D055: Digest Posts Chain by Date Through Committed Packs, Each Pack Claimed by Exactly One Post (#329)

**Context.** D053 §5 put `digest_pack_sha256` and `digest_previous_pack_sha256` on digest posts
and left checking them against the packs committed under `data/digest_packs/` to #329. The open
question was whether the previous hash must be the real predecessor, and whether `none` is
refused once an earlier pack exists. The architect ruled (on #329, 2026-12-04; the owner
accepted), and the plan-time architect review (approve with changes, no blocking) settled the
implementation's edges.

**Decision.**
1. **One rule about the series, not a per-post lookup.** Digest posts are ordered by `date` with
   its UTC offset; the first says `none`; each later post's `digest_previous_pack_sha256` is the
   previous post's `digest_pack_sha256`; along the chain the previous pack's `window.end` is before
   the current pack's `window.start` (`check_predecessor`'s rule; a gap is allowed); every
   committed pack is the `digest_pack_sha256` of exactly one digest post. Chaining by post date
   means a new valid post can never make an older one fail, and a back-filled or overlapping issue
   is refused at the PR that adds it.
2. **This tightens D052 §6.** A pack is published only with its post: a committed pack no post
   claims fails CI.
3. **A pack is verified by recomputing `src.digest.pack.content_hash`**, the builder's own
   definition, not by `check_pack`, whose schema-version gate would fail published history if a
   later schema stops reading an old pack. A pack is verified by its values: the parsed body
   must have no duplicate keys and no float digits past `FLOAT_DIGITS`, and must hash to
   `content_sha256`, so every value a reader sees is a value hashed. Formatting and key order
   are not checked, so a change to `render_pack`'s layout cannot fail published packs (a
   byte-exact check was ruled out for that reason). Window dates must be strict `YYYY-MM-DD`
   with `start <= end`, the filename `<window.end>.json`, and the entry a regular file (a
   symlink could point into `drafts/`).
4. **Fail closed.** A pack that fails is reported and matches no post; if any digest post cannot
   be placed (an unparseable date, or two posts at one instant), the order-dependent checks are
   skipped for the whole series and the run still fails.
5. **Placement.** The check is `_digest_series_problems` in `tests/test_posts_frontmatter.py`,
   beside the frontmatter contract, run by `ci.yml`'s `test` job; its `src.digest` imports sit
   inside functions so `check_post` and loading the module stay stdlib. `load_pack`, which
   drafting uses, reads packs leniently (duplicate keys, float residue); one strict pack reader
   in `src/digest/` for both is #334, and this check keeps its own until then.

**Consequences.** No series reset: a non-first post cannot say `none` (a schema break that needs
one is its own decision and field). A published issue cannot be withdrawn without breaking the
chain. #314's PR, which adds the first post and its pack, is the check's first live run.

## D056: The Sustainability-Review Skill Runs One Issue; Quotes Must Name Their Brand, the Predecessor Comes From main, the Claim Check Is Advisory (#313)

**Context.** #313 adds `.claude/skills/sustainability-review/SKILL.md`, which runs one issue of the
series from window to the post PR, and asks that the owner check every quoted excerpt and that an
excerpt not naming its brand is never quoted (#119: excerpts are checked for provenance, never for
category relevance). A read-only check of the v0.2.1 back-issue drafts found quotes taken from
excerpts that name no brand ("The sportswear company has also announced layoffs…" under Nike). The
plan-time architect review (approve with changes, one blocking finding) settled the edges below;
the owner approved the plan and chose the paraphrase rule.

**Decision.**
1. **The quote rule.** A quote passes only when it is verbatim (after normalizing case, quote,
   apostrophe and dash characters, whitespace and edge punctuation; segments split at an ellipsis
   must all lie in one excerpt) in an excerpt of an article its paragraph links, and that excerpt
   is stored under a brand B that both the excerpt and the paragraph name (`brand_match`
   patterns, `src/digest/claims.py`). Naming the brand is a proxy for "about the brand": it also
   rejects correct quotes in the company's own voice. A failing quote is removed; a paraphrase
   without quotation marks may replace it only after the owner confirms in the source article which
   company is meant, otherwise the claim is dropped. The check cannot see paraphrases. An unmatched
   span under `QUOTE_MIN_WORDS` is listed unchecked rather than reported (scare quotes). The rule
   holds on what ships because the post-PR checklist re-runs the check on the post after the
   humanizer commit; enforcing it in CI on committed digest posts is #335.
2. **The predecessor comes from `origin/main`'s tree.** `scripts/digest_issue.py predecessor`
   takes the latest pack committed under `data/digest_packs/` there: on a `main` that passes
   D055's check, that is the latest digest post's pack, so posts are not parsed. A failed fetch is a
   refusal, never a fallback to a stale ref; an entry that is not a regular file, a `.json` not named
   `<window.end>.json`, a pack failing `check_pack`, and a new window not starting after the pack's
   end are refused. The copy is written to `data/digest_packs/drafts/main-<its window end>.json`,
   named for itself so the post PR cannot copy it as the new issue's pack. Its `min_n` and trend
   lengths are the new pack's defaults; the owner may override them explicitly (view 2 does not
   require them equal, D054 §4). The window arithmetic is `src.digest.pack.window_start`, shared
   with `build_digest_pack.py`.
3. **The claim check has two halves.** The deterministic half is links and quotes (1). Numbers,
   attributions and qualifiers go to one fresh read-only reader given the working copy and the
   request input the draft was made from (`digest_issue.py check --write-input`, rebuilt and
   checked as `draft_digest.py --from-draft` does), not the whole pack, since the prompt's rule is
   "nothing from outside the input". Its findings are shown to the owner; the working copy changes
   only for findings the owner accepts. The raw draft is never edited.
4. **One go/no-go, on the built pack.** The skill builds the pack once and the owner decides on that
   file's printed summary and `content_sha256`, so the pack approved is the pack drafted.

**Consequences.** Removing quotes by hand each issue is manual work the prompt could avoid: a
proposal on #331 marks each excerpt's `names_brand` in the prompt view (a view 3 or a flag only
v0.2.2+ reads, so earlier versions' request hashes stay pinned), reusing `claims.names_brand`; the
skill's check stays as the guard either way. `predecessor` switches to #334's strict pack reader
when it lands.

**Amendment (owner, during #313's back-issue run).** The owner could not open the source articles
to confirm a paraphrase and asked for an explicit validation step. `digest_issue.py check --context`
reads each flagged quote's article from `articles.full_content` and prints the passage around the
excerpt and the mention of the brand nearest it, preferring one in the excerpt's own paragraph
(`claims.excerpt_context`). It shows evidence and decides nothing: in the run that prompted it, a
quote from Under Armour's CISO named the company nearby and was still general advice, which the owner
dropped.

**Amendment 2 (§5, owner, after the code review's scope ruling).** The review found the check
failing open: it verified only the quotes and links it recognized, so a stray straight quote, a
quote wrapped across lines, a blockquote, a reference or bare link, or a model-written footer let
an unchecked quote through, and a substring match let an altered figure pass. The ruling (owner
accepted) keeps the regex extraction and makes it fail closed rather than adding a Markdown parser,
which would fix links only and treats quotes as text:
1. **Residue.** After verified links and quotes are masked out, any quote mark other than an
   apostrophe (straight or curly double, curly single), URL, link syntax or blockquote line left in
   a paragraph is an `unparsed` finding; an odd number of straight double quotes in a paragraph is
   one, since pairing is ambiguous. Quotes pair within a paragraph, across line breaks. Only the
   last methods footer is stripped; an earlier one is reported. CRLF is read as LF.
2. **Whole words, in order.** A quote matches an excerpt as a run of whole words, after
   normalizing, with `$`, `%` and `#` kept; ellipsis segments match in order without overlap.
3. **Straight single quotes** are not checked by the code (they cannot be told from apostrophes
   cheaply); the claim-check reader reports any quotation in them.
4. **A post records its pack.** On a post, `check` reads `digest_pack_sha256` from the YAML
   frontmatter and refuses when it is missing or differs from `--pack`'s hash.
5. **`--context`** also covers a quote matched only in an article its paragraph does not link; an
   unmatched quote has no excerpt to show, so a paraphrase of it needs the source article.
`predecessor` fetches with an explicit refspec, so `origin/main` is updated whatever the remote's
configured refspec is. Every edit the skill makes to the working copy, from any part of the claim
check, is one the owner accepted.

**Amendment 3 (owner, after the review's second round).** Round 2 found the residue check blind
inside the spans it masked, and the owner accepted the architect's ruling:
1. **Two scans.** URLs, link syntax, raw HTML tags (`<` before a letter, `/`, `!` or `?`), HTML
   entities (any, so `&amp;` too) and blockquote lines (also in a list item) are looked for on the
   paragraph with only inline-link targets blanked, so nothing hides inside a quote or link text,
   and this scan runs even when quote pairing failed. Quote marks (straight and curly double, curly
   single, « » „ ‟ ＂ ″) are looked for with the extracted quotes masked out.
2. **Straight quotes pair by how they read.** An opening mark follows the start, whitespace, a
   bracket, a dash or an emphasis marker and precedes a non-space; a closing mark follows a
   non-space and precedes the end, whitespace, punctuation, a bracket or an emphasis marker. A mark
   that reads as both or neither, or a sequence that does not alternate opening and closing, is
   unparsed. An inch mark (`27"`) is refused; a quote opening on a figure ("100 percent …") pairs.
3. **A leading sign before a digit is kept** ("-3%" does not match "3%"); U+2212 reads as `-`.
4. **A post's `digest_pack_sha256` written twice is refused** (Jekyll reads the last).
Deferred, as recorded gaps: a figure in parentheses (`(5%)` matches `5%`; numbers are the
claim-check reader's); a curly apostrophe used as an opening quote (the reader's, like straight
single quotes); protocol-relative URLs need no rule of their own (they become links only through
HTML or `](`, both reported); Liquid and kramdown syntax are outside a quote and link check
(#337). The owner directed one more fresh review of this fix, beyond the usual two rounds.
5. **(Round 3, owner.)** Edge stripping keeps whatever starts a figure: a sign, a currency symbol
   and a leading decimal point ("-$5 million" is not "$5 million", ".5%" is not "5%"). A closing
   straight quote may also be followed by a dash or an ellipsis.

## D057: Digest Prompt v0.2.3 Reads View 3, Which Marks Each Excerpt by Whether It Names Its Brand; v0.2.1's Gaps Fixed (#331)

**Context.** D054 §7 shipped v0.2.1 with four known gaps (rule 7's 14-day sentiment split counted
before near-duplicate removal; rule 1 naming one exception where rule 6 is a second; the brand
share's judged-articles gate missing from the input description; no rule for a null trend-window
share) and one watch (share floats and `previous_issue` unused by any rule). D056's Consequences
proposed marking excerpts that name their brand in the prompt view, since #313's check removes
quotes from excerpts that do not. At plan time most excerpts in the four back-issue packs did not
name the brand they are stored under. The plan-time architect review (approve with changes, one
blocking finding) chose a new view and settled the paraphrase rule below; the owner approved the
plan.

**Decision.**
1. **View 3** (`prompt_view_v3`, `src/digest/changes.py`; `VIEWS[3]`, `src/digest/draft.py`)
   extends D054 §3: view 2 with each excerpt string replaced by `{"text", "names_brand"}`, in the
   same order, and `esg_share.numerator_tuples_by_sentiment` left out, so the pre-dedup split
   cannot reach the prompt. The flag is `claims.names_brand`, the excerpt half of D056 §1's quote
   rule, so it agrees with the check by construction; `tests/test_digest_views.py` pins that a
   verbatim quote passes `check_draft` exactly when its excerpt is marked. The pack is unchanged
   (no `schema_version` change); v0.1.0 to v0.2.1 send the same bytes as before. View 3 requires
   `share_min_labeled` as view 2 does. A future change-narration view (D054 Consequences) is view 4.
2. **The quote and paraphrase rule.** The prompt quotes only an excerpt marked `names_brand: true`,
   in a paragraph that links its article and names the brand as `articles` spells it. An excerpt
   marked false is described in the model's own words, keeping the excerpt's own subject ("the
   sportswear company"), with the brand named only in the pipeline-label sentence, never as the
   actor. The skill's claim-check reader (SKILL.md 6b) lists two kinds of description for the
   owner: (a) one that credits such an excerpt to the brand, which is the paraphrase D056 §1 allows
   only after the owner confirms the company; (b) one that reuses a phrase of three or more of its
   words, apart from names, figures and the excerpt's own subject phrase, which the owner rules to
   rewrite, keep or drop. A description that keeps the excerpt's subject, reuses no other such
   phrase and names the brand only as the pipeline's label is not listed: the
   owner accepted the risk (PR #338's review) that an excerpt stored under the wrong brand then
   reaches the post framed as a pipeline label, with no provenance check (#119's concern), rather
   than confirm most items each issue from the source article.
3. **The gaps.** Rule 7 drops the sentiment split (gap 1); rule 1 names rules 6 and 9 as its
   exceptions (gap 2); the trend-levels description states both gates on `brand_esg_share` (gap 3);
   rule 6 says no articles were judged when `industry_esg_share.share` is null (gap 4). Gap 5 was
   watched in the re-drafts and no draft misused a share float or `previous_issue`, so the view
   keeps them. Gap 6 stays in the code-written methods footer.
4. **v0.2.2, then v0.2.3 (owner).** v0.2.2 is the first view-3 version. Its five back-issue drafts
   (D054 §6's inputs, `--trend-days 90`) had no quote whose excerpt fails to name its brand, against
   findings in every v0.2.1 draft. Its claim check found other slips: wording of unmarked excerpts
   copied without quotation marks, twice credited to the brand; a cut-off link address "completed"
   by the model; label sentences without the brand. v0.2.3 (prompt text only, view 3) adds: link
   addresses copied exactly even when cut off, no phrase of three or more words reused from an
   unmarked excerpt, the brand named in every label sentence, and an ellipsis only on a quote stopped
   early. Its drafts fixed links and labels and stopped crediting unmarked excerpts to the brand;
   unquoted reuse of unmarked-excerpt wording dropped little, and two drafts set article titles in
   quotation marks, which the deterministic check reports. The owner promoted v0.2.3 to `production`
   after reading the drafts; v0.2.1 and v0.2.2 are superseded. The remaining slips are what the 6b
   reader and the owner's `claims_verified` attestation check.
5. **The claim-check reader gets the rules (owner, folded in).** `digest_issue.py check
   --write-input` now writes the request's system prompt and user message (`<system_prompt>`,
   `<user_message>`), so the reader can tell wording a rule requires from a claim of fact (D056 §3
   gave it the user content only, and the reader flagged required caveats as untraced).

**Consequences.** PR #338's review found rule conflicts in v0.2.3 (a title in quotation marks,
rule 2's subject phrase against its three-word ban, rule 3 against rule 9's fallback template and
rule 6's industry rows, rule 4 against required sentences, an example category not in the input,
the scope of rule 1's exception note); each fails closed in the check or reaches the 6b reader. The
owner kept v0.2.3 as production and filed them as v0.2.4 (#339), which does not block #314; at
#314's go/no-go a pack with `positive_items.fallback: true` takes the branch no draft has
exercised. A structural fix for unquoted reuse (a view that sends only the category and
sentiment of an unmarked excerpt, not its text) was not taken: the model would have only titles to
describe most items. #314 is no longer blocked by #331. D054 §7 and D056's Consequences are not
edited; this entry answers them.

## D058: The Digest Check Reports Liquid and kramdown Syntax by File Line (#337)

**Context.** Jekyll runs Liquid before markdown, so `{{ … }}` or `{% … %}` in a post is executed or
dropped, and a malformed tag fails the whole Pages site build. kramdown attribute lists and
extensions (`{: …}`, `{::nomarkdown}`, `{::options}`, `{::comment}`) change or hide what renders. A
digest body is model output written from scraped article text, and #313's check (D056 amendment 3)
deferred these forms because they are neither quotes nor links. At plan time no stored evidence
excerpt, draft or draft pack contained `{{`, `{%` or `{:`, and one stored article did: a rare
failure with a site-wide consequence.

**Decision.** `src/digest/claims.py` adds `jekyll_syntax(text)`, run by `check_draft`:
1. **What it reports.** Each occurrence of `{{` (Liquid output), `{%` (Liquid tag), `{::` (kramdown
   extension), `{:` (kramdown attribute list) and `$$` (kramdown math). Liquid starts a tag only at
   `{{` or `{%`, so these are the openers; the whitespace-control forms share the prefix.
2. **Where it looks.** Every line after the frontmatter, HTML comments and the methods footer
   included (Liquid runs inside an HTML comment, and the footer is published). The frontmatter is
   not scanned: the site's Jekyll (4.4.1) does not render Liquid in frontmatter values, its layouts
   print `page.title` and `page.description` without re-evaluating them, and the owner writes the
   post's frontmatter. The frontmatter rule is one helper shared with
   `strip_frontmatter_and_footer`, which now also recognizes an empty frontmatter block.
3. **How it reports.** A finding class of its own (`DraftCheck.jekyll_syntax`, `SYNTAX (line n)` in
   the report, counted in the header), by line in the file, not by paragraph: the scan covers text
   the paragraph numbering strips, and the remedy is always to remove or rewrite, where an
   `unparsed` item is for the owner to rule on. Any hit makes `check` exit 1. `jekyll_syntax` takes
   no pack, so a CI check on committed posts (#335) can call it alone.
4. **Detection, not escaping at publish time.** Wrapping a body in `{% raw %}` would break the
   publisher's byte-for-byte copy of the body. `render_with_liquid: false` is a frontmatter field
   and leaves the body intact, but it changes the frontmatter contract (a new field in the closed
   field set `tests/test_posts_frontmatter.py` checks; the publisher copies it unchanged). Neither does anything for kramdown, and both would still
   publish text the model never meant to write. `render_with_liquid: false` as a fixed frontmatter
   field is a possible later defense and is not taken here.

**Out of scope, each with its reason.** Footnotes and abbreviation definitions are already reported
by the link residue's `]:`. Definition lists: no form seen in output. Emoji shortcodes such as
`:fire:` (the site enables `jemoji`): rare, a known gap. Single-dollar MathJax math: the site sets
`enable_math: true` with `$…$` as inline math, so two dollar figures in one paragraph of a post
render the text between them as math; back-issue drafts have such lines. That is a rendering
setting, not content, and is fixed in the post frontmatter contract (`enable_math: false`), filed
as #344, which blocks #314. Header IDs (`## Heading {#id}`): kramdown removes the `{#…}` text and
sets the heading's `id`; the effect is confined to the heading, and digest headings are the
prompt's fixed section names. The end-of-block marker (`^` alone on a line): ends a block and drops
that line; block structure, not attribute or extension syntax. Both are #346. Typographic
conversions (`--`, `<<`, `...` to dashes, guillemets and an ellipsis): they change glyphs, not
content. So the check's scope is stated by effect, not as everything Jekyll processes: Liquid,
which executes and can fail the build, and the kramdown forms that hide or restyle content beyond
their own characters (owner, after PR #345's round-1 scope ruling; the owner read #337's
"attribute/extension syntax" as not including header IDs).

**Consequences.** The skill's step 6a lists the new finding. CI enforcement on committed posts is
still #335.

## D059: Every Series Post Sets `enable_math: false`, Checked as One Literal Line (#344)

**Date:** 2026-12-05. **Status:** accepted (owner approved the plan); implemented with #344.

**Context.** The Pages site sets `enable_math: true`, and `_includes/scripts.liquid` loads MathJax
(inline delimiter `$…$`) on a page unless `page.enable_math != false` fails. A `layout: post` page
reaches MathJax only through that include (`post` → `default` → `scripts.liquid`); the distill
layout's include ignores the page field, but the contract forces `layout: post`. Two dollar figures in
one paragraph of a digest would render the text between them as math (D058's out-of-scope note).

**Decision.**
1. `enable_math` joins `_REQUIRED_FIELDS` (launch and digest posts). There is no opt-in: no series
   post has math, and a post that needs it changes the contract.
2. The check reads the raw frontmatter: exactly one top-level `enable_math` line, and it is
   `enable_math: false`. A quoted `"false"` is a non-empty string to Jekyll, so MathJax would still
   load; a duplicate key would let a later value win; `False`/`no`/`off` are refused for one spelling.
3. The publisher is unchanged: the field is not in `DROP_FIELDS`, so it is copied like any other
   published field. Not publisher-injected, which would break "published = source minus
   `DROP_FIELDS`".
4. **The field governs the post's own page only.** The title is also rendered on `/blog/`
   (`_pages/blog.md`), the archive pages (`_layouts/archive.liquid`) and the related-posts list on
   every other post's page (`_includes/related_posts.liquid`), and the description on `/blog/`; there
   MathJax follows the site default. So `check_post` refuses any `$` in `title` or `description`
   (one `$` too: a title and a description can be shown together, and the owner can write USD). A
   content rule, unlike the field; it is the one defense this repo controls that covers every page.
   No issue in the Pages repo to turn MathJax off on `/blog/`: the page is shared with the other
   series, and the related-posts lists would stay exposed (owner, after PR #347's round-1 scope
   ruling).
5. AC3's dry-run check: the CLI's `--dry-run` against a Pages tree seeded with the expected bytes
   (the fixture minus its three stripped lines) reports the post `unchanged`; the negative control (a
   seed without the field reports `CHANGED`) runs in-process through `run(..., pages_owner=…)`, since
   on the CLI a differing seed reaches the shared-namespace guard, which needs a git checkout with a
   sync commit, a fixture this test does without.

**Architect review (approve with changes, 0 blocking).** Adopted: the CLI `CHANGED` companion
would need a git-initialized Pages fixture with a sync commit, so it moves in-process (I1); the
rule covers duplicate keys (I2); expected bytes derived from the fixture by literal removals (m3); `posts/README.md`'s "Adding a field" names the publisher
test's `published` set (m4); the README states the boundary (client-side `$…$` only; kramdown `$$`
is #337's check on digests; `layout: post` only) (m5). Decision 4 came from PR #347's code review: a
scope ruling found the listing pages, and the owner put the `$` rule in this change.

## D060: The Series OG Card States Pack Figures as the Post States Them (#343)

**Date:** 2026-12-05. **Status:** accepted (owner approved the plan, fork A); implemented with #343.
*(Revised by D069: §2, §3, §4's "labeled items" and share-gate constant, the architect review's
`n ≥ min_n` sublabel, and the Coupling note follow the reader-facing format; §6's #349 criteria are
revised on that issue.)*

**Context.** Every post needs an OG card rendered from a TOML brief by `tooling/render-og-card.py`,
and the series' specimen frame was not settled (#310). A figure on a card is a claim the post's
readers see first, and `digest_issue.py check` reads only the post's markdown. Over the five
back-issue draft packs, every 14-day per-category count was below the packs' `min_n`, so a 14-day
category panel would show numbers the post itself does not report.

**Decision (fork A).**
1. The chassis (template, palette, wordmark, renderer code) is unchanged; the two-panel specimen
   carries the series frame.
2. Left panel: the window's funnel, each row one pack field in the post's wording (prompt rules 5
   and 7): `funnel.collected`, `esg_share.judged_articles`, "`labeled_judged_articles` of
   `judged_articles`" (counts, never a percent; `share: null` stated as none judged), and
   `dedup.after`.
3. Right panel: the trend window's category brand items from `trend_levels`, only for rows that
   reach `min_n`, using the post's own trend table (`--trend-days` equal to `digest_trend_days`).
4. The digest brief is generated from the pack (`src/digest/card.py`, `digest_issue.py card`), from
   a template in `tooling/`; no brand count from `BRANDS` (the pack records none): the subhead's
   "about 50 sportswear and outdoor brands" is the template's fixed wording, the digest prompt's,
   not a pack field. Right-panel values read "labeled items" (rule 6); `trend_levels`' per-brand share gate,
   which the card does not read, is passed as a constant.
5. The launch brief is committed once, at `posts/images/sustainability-review-launch/og-card.toml`.
   AC3's samples are rendered, not committed.
6. Card figures are checked under `claims_verified`. A series check comparing a committed
   `og-card.toml`'s rows with its pack is #349.

**Architect review (2026-12-05): approve with changes.** Blocking, all adopted: B1 the card must
read the post's trend table (a pack can hold 60- and 90-day tables); B2 the ESG share as counts in
rule 7's wording, not a percent; B3 each left-panel row names one pack field (`funnel.skipped.judged`
and `esg_share.judged_articles` differ; `dedup.after` is the issue's n). Important, all adopted: I1
the launch brief at its final path, not a copy in `tooling/`; I2 samples rendered into a throwaway
directory, not committed (the renderer writes beside its brief, so two briefs in `tooling/`
overwrite each other); I3 no `len(BRANDS)` on the card; I4 the committed-brief check as a follow-up (#349).
Minor, adopted: the `n ≥ min_n` sublabel on every card, an "items" unit, `share_min_labeled`'s value
documented, Pillow imported without `importorskip` in the test.

**Coupling.** `card.py` encodes rule 7's share wording and the trend gate; a digest prompt version
that changes either updates the card.

## D061: A Digest Window Ends on a Sunday; the Issue Ships on Tuesday (#355)

**Date:** 2026-12-08. **Status:** accepted (owner, while drafting the first issue for #314).

**Context.** Decision 3 in `docs/ESG_DIGEST_SERIES.md` set a 14-day biweekly window but no fixed
weekday. The skill defaulted `END` to yesterday, so the window moved with whichever day it ran.
The owner proposed ending on a Sunday and publishing on Monday.

**Decision.** A window ends on a Sunday (UTC). The issue is built, reviewed and published on the
Tuesday after. In `issue` mode the skill defaults `END` to the most recent Sunday on or before
yesterday (UTC), and flags a non-Sunday end or a run before Tuesday's labeling.
`build_digest_pack.py`'s default (yesterday) is unchanged for back-issues and ad hoc packs.

**Why Tuesday, not Monday.** Cron runs on local time (PST). A Sunday UTC ends at 16:00 PST
Sunday. Its tail is collected at 18:00 Sunday and at 00:00 and 06:00 Monday, and scraped at 03:00
and 09:00 Monday. Monday's 06:30 `daily_labeling` run labels only what was scraped by 03:00, so a
Monday build would draft from a pack missing part of Sunday, and a later rebuild would give a
different hash. Tuesday's 06:30 run has labeled everything scraped through Monday 21:00. The
owner's review takes about an hour, which fits Tuesday as well. A freshness gate that refuses a
pack while window articles are pending is #341.

## D062: The Digest Is Written as News, by Brand, for Nontechnical Readers (#357)

**Date:** 2026-12-09. **Status:** accepted (owner reviewed and approved the mockup as the MVP shape).

**Context.** The first issue's v0.2.3 draft (window 2026-11-23 to 2026-12-06) was organized by ESG
category, opened with pipeline counts, named the brand at the end of each record-like sentence, and
stated 90-day levels in dense counting sentences. The owner's readers are nontechnical: consumers
following the brands they buy and employees watching competitors. Brand loyalty or dislike drives
the traffic, so readers look for a brand first.

**Decision.** The structure in `docs/ESG_DIGEST_SERIES.md` decision 10: a model-proposed working
headline with no brand in it; the owner's opening note carrying the positive items (no Bright spots
section, no tabloid tone); a three-number funnel chart; brand links; alphabetical brand sections
written as news with numbered citations to one source list, story groups written as one story;
per-brand trend-window context as unit squares and counts, with "too few to call a trend" below
`min_n`; a weekly chart across all brands after near-duplicate removal; the full funnel in the
methods footer. The trend window becomes 91 days (13 weeks ending Sunday, D061), revising D054's
90; `min_n` stays 5.

**Deferred to the implementing issues, with architect review:** stories vs articles in brand
context (#358; the scorecard's deduplicated articles are the default so the post and `/esg-news`
agree), what the prompt reads beyond the excerpts (#360; the owner leans to the full text, the lede
at least), charts as images or as post chart data (#359), citation markup and its check (#361).

**Consequences.** Digest prompt v0.3.0 (#360) supersedes v0.2.x's section rules; #339 (v0.2.4) is
likely folded in. The claim check (#361) moves from paragraph links to numbered references. The
OG card (D060) is unchanged. The first digest (#314) waits for #358 to #361.

## D063: Pack Schema 1.1 — Story Groups, Brand Items and Weekly Totals (#358)

**Date:** 2026-12-09. **Status:** accepted (architect review of #358's plan: approve with changes;
the owner approved the plan as recommended: threshold 0.70, weekly `collected` kept, deduplicated
items as the brand-context unit).

**Context.** D062's reader-facing format needs three things the 1.0 pack does not hold: which of the
window's articles are one story, every window brand's trend-window items with this issue's marked,
and weekly totals across all brands. No pack is committed yet, so a schema change costs no
comparability (D054).

**Decision.**
1. **Schema 1.1, additive.** New keys: `story_groups` (top level) and `brand_items`, `weekly` (in each
   `trends[<days>]` table). No existing field changes. `READABLE_SCHEMA_VERSIONS` gains `"1.1"`
   (amends D053 §1, "refused when not 1.0"); views 1-3 drop the new keys, so a 1.1 pack's v0.2.x
   request differs from the same data's 1.0 request only in `schema_version`, and requests from 1.0
   packs are unchanged. #360's view 4 reads the new keys and must refuse a 1.0 pack that lacks them.
2. **One embedding per article and one labeled dedup per build.** `src/scorecard/dedup.py`'s
   `embedding_text` is the one text rule; `build_pack` embeds each trend-window article once, and
   every pass reads its vectors from that call. The labeled articles are deduplicated once, over the
   longest trend table: the window's and every shorter trend table's kept sets, counts and removed
   pairs are that pass restricted to their range (each is a newest-first prefix of its order, and a
   removed article's kept twin precedes it in that order (no older), so is in the range too). One pass means no pair is compared
   twice, so the window, the trend tables and the weekly totals cannot disagree about which labeled
   articles were kept. Separate passes would not guarantee it: identical vectors give similarities
   that differ in the last bits with the matrix's size, so a pair at the threshold could be removed
   in one pass and kept in another. `trend_days < window_days` is refused.
3. **Story groups: the window's deduplicated articles, similarity only, threshold 0.70,
   anchor-based** (an anchor takes every unassigned article at ≥ 0.70 to it; no chaining; groups of
   two or more). With the label guard on and the dedup threshold below 0.70, two kept articles at or
   above the dedup threshold always differ in labels, so the groups are drawn from the pairs the
   guard kept apart; a dedup threshold above 0.70 (#351 retunes it) would let a group also hold a
   pair the dedup never merged. The threshold was chosen for precision over recall on the validation
   pairs a story group can see (both labeled, different label sets); the measurement and the script
   that derives it are on #358. Precision first: a false merge makes the prompt write two stories as
   one. The threshold is its own constant. With the label guard off and the dedup threshold below
   0.70 the section is empty, since two articles the dedup keeps are then below its threshold.
   Groups drive the prose only.
4. **Brand context counts deduplicated (article, brand, category) items**, the owner's default:
   `trend_levels` gates trend rows at `min_n` on this unit, story groups exist for the window only, and it is the
   scorecard's unit (agreement with `/esg-news` is approximate: the scorecard counts points per label
   row over its own rolling 14 days). Every brand with an item in the window is listed, below `min_n`
   included; the view gates.
5. **Weekly totals nest by construction.** The trend window's collected articles are split into
   labeled, judged skips and the rest; each class is deduplicated on its own (labeled is the trend
   table's kept set, read off §2's one pass). Per week ending Sunday: `labeled` = kept labeled articles with a sportswear
   judgment (`esg_share`'s numerator definition), `judged` = that plus kept judged skips, `collected` =
   all three classes; every calendar week is listed, partial weeks stated by `days_in_trend`.
   Unlabeled articles have empty label sets, so they dedup on similarity alone.
6. **Trend window 91 days** (`DEFAULT_TREND_DAYS = (91,)`, amends D054 §1). After the first issue the
   length carries forward through `digest_issue.py predecessor`; a later change needs an explicit
   override.

**Consequences.** The funnel chart counts before dedup and the weekly chart after, so the window's
weeks do not sum to the funnel; #359's caption and #360's prompt must not compare them. #359 needs a
square style for `conflicting`. The frozen v0.2.3 prompt says "over the 90 days"; no issue ships
before v0.3.0. #324 (the label-match key) and #351 (the dedup threshold) are unchanged; either would
move `trend_kept` and the weekly counts, and both thresholds are recorded in the pack. Once #314
commits the first 1.1 pack, a change to these definitions needs a schema bump.


## D064: Digest Charts Are Inline SVG in the Post, Generated From the Pack and Checked (#359)

**Date:** 2026-12-09. **Status:** accepted (architect review of #359's plan: approve with changes;
the owner approved fork C and the AC wording's reading at the plan gate).

**Context.** D062 deferred whether the digest's charts (the lead-in funnel, the weekly totals, each
brand's trend-window context) ship as committed images or as chart data in the post. The publisher
copies the post body byte for byte and only the OG card; the Pages site enables Chart.js, ECharts
and Plotly per post and switches theme with `html[data-theme]`.

**Decision.**
1. **Inline SVG in the post body** (fork C), not image files with a publisher extension (A: an
   `<img>` SVG cannot follow the site's theme toggle, and the cross-repo publisher would grow) or
   chart JSON (B: a frontmatter switch, JSON to parse, raw JSON in feed readers). The issue's
   "committed under `posts/images/<slug>/`" is read as committed inside the post file (owner's
   ruling, 2026-12-09, recorded on #359).
2. **Generated, never hand-written.** `src/digest/charts.py` renders each chart from the pack and
   the trend table the post's frontmatter names; blocks sit between `<!-- digest-chart: <id> -->`
   and `<!-- /digest-chart -->`, ids `funnel`, `weekly`, `brand:<Brand>`.
3. **Checked by equality.** A block must equal what the pack generates. The check runs as a pass
   in `digest_issue.py check` before the prose check, outside `claims.py`; a post on a schema 1.1
   pack must carry exactly the expected set (decided by `schema_version`: 1.0 admits no marker,
   and a later pack missing a chart section is refused, never passed), a draft only has its
   non-empty blocks verified (an empty pair, as a prompt may emit, counts as absent for
   completeness, but its id is still checked when the trend table is known). Committed
   posts are checked in the test suite against their committed packs.
4. **Theme and access** (narrowed after #364's review). Text, axes, outlines and rings in
   `currentColor`; fixed fills only for sentiment and ESG, each clearing 3:1 on both site
   backgrounds. Sentiment is told by shape as well as hue: negative a filled square, neutral a
   hollow square, positive a filled circle, mixed an outlined square half filled; a ring marks
   this issue's items. *(Amended 2026-12-13, #367: a brand chart's legend key and figcaption
   phrase for mixed appear only when that chart draws a mixed mark.)* The weekly chart sets the
   ESG part off from the rest of each bar with a gap (the two fills are close in luminance), and
   outlines this issue's weeks with a dashed line. The
   `<title>` names each chart, and its figcaption is the one text that states every number (no
   `<desc>`), so a screen reader hears them once and a feed reader that drops SVG keeps them. Each
   chart is drawn on a 360-unit canvas shown at most 432px wide, so its text reads at phone width
   (about 11px at a 343px column) and stays at about 17px or under on a desktop; `charts --preview`
   shows both themes and a phone column. No `<style>` element, ids prefixed.

**Consequences.** #360's prompt can emit the markers (grammar in `posts/README.md`); #361 reworks
`claims.py` with no chart code inside it; the production build with the site's minifier and the
feed reading are #342's. *(Amended 2026-12-14, #342, D071: the production build is #342's; feed
reading is a manual check in #314's acceptance list.)* Brand-marker placement under the right heading is #360/#361's. The
committed-post check compares each block with what today's `charts.py` generates, so once a digest
post is committed a change to the charts' output fails that check: such a change re-renders the
committed posts' blocks (a post edit, republished) or versions the renderer, decided then. That
check reads each committed pack through `check_pack` and `charts.py`, so dropping a published
schema from `READABLE_SCHEMA_VERSIONS` is the same kind of change; D055's series and hash check
stays independent of it.

## D065: Digest Prompt v0.3.0 — Reader-Facing Format, Structured Reply, Numbered References (#360)

**Date:** 2026-12-10. **Status:** accepted (two architect reviews of #360's plan, approve with
changes; the owner approved the plan at the plan gate with the decisions below). v0.3.0 is a
**candidate**: promotion is #361's, once the claim check resolves numbered references on the
v0.3.0 drafts (#360 and #361 amended 2026-12-10). *(Amended by D066: v0.3.0 is superseded, never
promoted; #361 evaluates v0.3.1. Amended by D067: v0.3.1 is production.)*

**Context.** D062 fixed the digest's reader-facing structure and left four questions to the
implementing issues, two of them #360's: what the prompt reads beyond the excerpts, and the citation
markup (with #361 for its check).

**Decision.**
1. **The prompt reads each article's feed description and a capped lede (fork T2), in pack schema
   1.2.** Each window article gains `description` (capped at 600 characters) and `lede` (the
   opening of its scraped text after `brand_match.without_consent_notice`, whole paragraphs, else
   whole sentences, else words and "…", at most 1,200 characters), `None` when absent. Additive;
   views 1-3 drop both, so v0.2.x requests from a 1.2 pack equal those from the same pack without
   them. Not the full text (T3): committed packs are public (D055), and full articles go beyond the
   bounded excerpts and titles the repo already redistributes; reading the text from the database at
   draft time instead would break regeneration from the pack (D053). T3-from-DB, with the text's
   sha256 in the raw draft's frontmatter, is the fallback if the eval shows ledes are too thin.
   1.2 commits a bounded amount of new third-party text per article (the public feed does not
   publish `description`); `docs/ESG_DIGEST_SERIES.md` decision 4 says so. Quotes stay excerpt-only
   (D057).
2. **View 4 sends no pipeline count.** `prompt_view_v4`: the window, the window brands (the trend
   table's `brand_items` keys) with their articles' keys and their story groups restricted to
   members labeled for that brand (kept at two or more), and each article as key, title, source,
   date, description, lede and per-brand categories with sentiment and excerpts; the description,
   lede and every excerpt marked per brand by `claims.names_brand` (view 3's rule). No URL, id,
   funnel, share, tally, trend row, gate or positive item: what the model never sees it cannot
   misstate (D062: no pipeline count above the footer). Refused for a pack before 1.2. D057 §1
   reserved "view 4" for change narration; that becomes a later view.
3. **Structured output.** v0.3.0 pins `reply_schema.json` (closed objects): a working `headline`
   and, per brand, `paragraphs` of `segments`, each a plain `text` and the citation keys (`cites`)
   it comes from. `load_prompt` refuses a view-4 version without a schema and a schema on another
   view. A reply not of that shape is not written (the paid reply is printed). **The raw draft is
   the frontmatter and the reply JSON byte for byte, with no footer**: D053 §4's "the model's text
   verbatim" read for a JSON reply.
4. **Code writes the post around the reply.** `digest_issue.py render` (`src/digest/render.py`)
   writes the working copy once from the raw draft, refusing a reply whose brands are not exactly
   the window's, a duplicate brand, an unknown key, or a string with a line break, markup (an HTML
   tag or comment, Liquid, a kramdown attribute list or math: model text can carry what a
   third-party article planted, and an escaped entity would itself be claim-check residue, so it is
   refused, not escaped), a block marker at a paragraph's start or a dollar sign in the headline.
   In order: the headline as
   a `<!-- HEADLINE: … -->` comment, an owner-note scaffold comment listing the pack's positive
   items (fallback included) with a citation token each (D062: positive news goes in the owner's
   note, no Bright spots section), the funnel marker, the brand row, `## What the news said`, per
   brand alphabetically its heading, its category and sentiment tags (the window's labels;
   `conflicting` reads "mixed"), its paragraphs with tokens and its chart marker, then `## Sources`
   with its block, the weekly heading and marker, and the methods footer. Order, markers, tags and
   headings are correct by construction.
5. **Citations (fork C1, rendered on the working copy).** The model cites keys (`a<n>` window
   articles in pack order, `p<n>` fallback positive items); `refs.citation_keys` is the one key map,
   shared by view 4, render, `refs` and the claim check. A citation point is one generated token
   whose anchors carry the keys and whose numbers are the order of first citation; Sources and the
   brand row are generated blocks between markers (D064's pattern), filled by `refs --write`
   (idempotent), verified by equality (`REFS` in `check`) and excised before the prose check.
   Numbers are never written by the model, so removals, the owner's note and the humanizer pass are
   safe: `refs --write` renumbers. Third-party titles in generated text are HTML-escaped with braces
   as entities, since excised blocks skip the Liquid scan (D058), and a cited article whose URL is
   not a plain http(s) link is refused. Blocks are excised only on a view-4 file, after `refs.verify`
   compared them; on any other file their markers and any citation token are reported. Brand headings carry explicit ids
   from the slug the charts use; only the exact heading of a brand the pack's articles name is masked
   from the quote check. Brands are ordered alphabetically ignoring case (`refs.alphabetical`), in
   the view, the post and the chart ids. The grammar is in `posts/README.md` and is #361's contract.
6. **The claim check learns the token in this issue** (owner): a token's articles count as its
   paragraph's links for D056's quote rules, an unknown key is reported with the unknown links, and
   tokens and generated headings are masked before quotes are paired. Section scoping (a brand's
   section citing only its articles), prose-link exclusivity and the committed-post refs check stay
   #361's.
7. **Brand context is the chart caption's, stated once.** `brand_context_svg`'s figcaption gains
   "too few to call a trend" for a category row below the pack's `min_n` (owner's option b; changes
   D064's output, which no committed post holds yet). The prompt states no trend counts and does not
   describe coverage over time.
8. **Methods footer (view 4).** The funnel in the funnel chart's caption words (`charts.funnel_caption`,
   one wording), the deduplicated article count, the labeling prompt versions, model, digest prompt
   and pack hash; written `_Methods._`, the form Prettier leaves (it rewrites `*…*`), and the claim
   check's footer pattern now accepts both forms. v0.2.x footers are unchanged.
9. **Placeholders fail closed.** `check` on a post reports the headline and owner-note comments
   (`PLACEHOLDER`, exit 1), and `tests/test_posts_frontmatter.py` fails on either.
10. **The OG card is redesigned in #365**, not here: its right panel states trend category rows a
    v0.3.0 post no longer states (D060's coupling clause).

**Two PRs.** PR1 (this decision's code) and PR2, the paid drafts of the back-issue packs and the
first issue's, rebuilt at schema 1.2, read by the 6b reader and the owner. From the first generated
draft any prompt change is a new version (v0.3.1, D053 §4). #339's surviving items are folded into
v0.3.0's rules (titles never quoted, the excerpt's own subject phrase exempt from the three-word
rule; its link items are moot under C1).

**Consequences.** Once a v0.3.0 post is committed, a change to the generated Sources or brand-row
output, like a chart change (D064), re-renders the committed posts' blocks or versions the renderer.
#342's production build and feed reading must cover the raw-HTML tokens, headings and blocks.
*(Amended 2026-12-14, #342, D071: the production build covers them; feed reading is a manual check
in #314's acceptance list.)*

*(Amended 2026-12-22, #386, owner at the plan gate: §8's funnel wording names the third count's
categories as "environmental, social, governance or digital topics", since
`esg_share.labeled_judged_articles` counts every labeled judged article, a Digital-only one
included; the count is unchanged. It adds one sentence for the articles between the first and
second counts, "The other <n> were not about the brands, could not be read, or repeated another
article's headline." (singular at 1, left out at 0), so the remainder, which can hold articles
never judged (`unlabelable`, `deduplicated`), is not read as a judgment. The pack splits the
remainder only by labeling status (`funnel.by_status`), and a status is not a cause (an
`unlabelable` article failed to scrape or named none of its brands), so the sentence names the
causes without counting them. The short labels keep "ESG" (`charts.FUNNEL_LABELS`, the OG card,
the weekly chart): the series counts Digital as an ESG category, and the caption under the bar
spells the four out. So that the sentence does not misdescribe an article's status, `charts.funnel_values`, which
the funnel chart, the view-4 methods footer and the OG card all read, refuses a pack holding an
article in a status the sentence does not describe (any `funnel.by_status` outside
`charts.FUNNEL_STATUSES`: `labeled`, `skipped`, `false_positive`, `unlabelable`, `deduplicated`; so
`pending`, `failed` and any later status), a labeled article outside the third count
(`by_status.labeled` above `esg_share.labeled_judged_articles`: labeled with no sportswear
judgment, such as a human label), and counts out of order (judged above collected, labeled above
judged). The architect's scope ruling on PR #419's review recommended this narrow refusal; the owner
chose it. Its price: a pack built while window articles are still pending or failed is refused
until they are labeled or resolved; the freshness check before the build stays #341. Accepted
residual: skips outside the judged count (a reply with no verdict, a brand left unjudged, an
unattributed skip, or a judged skip with no sportswear `brand_judgments` row) fall in the
remainder, and the pack does not separate them by reason.)*

*(Amended 2026-12-27, #420: the residual is closed by D080. A 1.3 pack counts those skips by
reason class, and `charts.funnel_values` refuses a pack holding a class the remainder sentence does
not describe.)*

## D066: Digest Prompt v0.3.1 Is the Candidate; Prompting Stops at Rule Text (#360 PR2)

**Date:** 2026-12-10. **Status:** accepted (owner, after reading the v0.3.0 drafts and the v0.3.1
pass's findings, and again on PR #368's review scope ruling; no plan-informing architect pass:
v0.3.1 changes only v0.3.0's system prompt, within the plan #360's architect reviews approved,
D065). *(Amended by D067: the owner promoted v0.3.1 to production; §4's citation check on post
edits and its nested-quote rule are D067 §3 and §5; its §5 known defects stand.)*

**Context.** D065 left v0.3.0 a candidate to be evaluated on the back-issue windows and the first
issue's. Its drafts, checked by `digest_issue.py check` and a fresh reader each, fell short in
recurring ways: articles as the subject of a sentence, background the input does not give, dropped
qualifiers, facts credited to a brand from text that does not name it, and quotes taken from
descriptions or ledes; one quote (11-05) also held an excerpt's own attribution with the
speaker's words. v0.3.1 wrote rules against each (`docs/ESG_DIGEST_SERIES.md`, decision 11, has
the comparison).

**Decision.**
1. **v0.3.1 is the candidate** #361 evaluates; v0.3.0 is superseded, never promoted. The reason,
   though v0.3.1 had more drafts with a quote `check` fails (each such quote is caught by `check`
   and removed): its headlines name no brand and describe no volume of news, its one nested quote
   holds only the speaker's words, its readers found fewer untraced claims and less "the report
   says" framing, and misstated claims were level. v0.3.1's view, reply schema, user template and
   model settings are v0.3.0's (`test_v0_3_1_changes_only_v0_3_0s_system_prompt`).
2. **No further rule-text revision.** v0.3.1 fixed some of what its rules named, not the habits
   they also named (quoting descriptions and ledes, crediting a brand from text that does not name
   it, placing a remark at the wrong event), and brought new slips of the same kinds. What a draft
   still gets wrong is caught by `check`, the skill's 6b reader and the owner, and fixed by the
   owner's edits in the post PR before merge; `claims_verified` stays the owner's attestation.
3. **A further version changes the input, not the instructions**, as a view change through the
   architect gate (#369: per-sentence brand flags in a description or lede, a flag on the title),
   and carries the rule fixes for §5's contradictions with it.
4. **`render` refuses a segment with a letter or digit and no citation key** (v0.3.1 returned one
   once). The claim check never sees whether a segment is cited (it matches a quote against every
   citation token in its paragraph), so an uncited statement would otherwise reach the post
   unseen. The refusal is stricter than the prompt, which asks a citation for every statement of
   fact; the reply schema does not require one, and a refused reply costs a paid re-draft (the
   raw draft is never edited). A citation check on what the owner edits after rendering, and a
   quote that holds a quotation of its own, are #361's.
5. **Known defects of v0.3.1**, for #361's promotion decision and the 6b reader:
   - Rule 1 says articles that disagree on a detail are given version by version, each cited,
     while an article may not be a sentence's subject, and rule 4 writes a story group once
     citing all its keys; rule 1 also keeps attribution only when made to a person or an
     organization, so a claim the text attributes to a report has no allowed form.
   - Rule 8 (American English outside quotes) conflicts with rules 1 and 6 (names and figures
     exactly as the text gives them).
   - Rule 3's "..." clause, and "punctuation copied exactly" against "no quotation marks inside a
     quote", read two ways; its example is taken from the 11-05 window's excerpt, so its quote fix
     is unconfirmed on other windows.
   - Input: one brand flag covers a whole description or lede, and titles carry none (#369).
   - Text that names the brand may be copied word for word without quotation marks, and article
     text is its publishers' (`posts/README.md`); a deterministic check is #370, which blocks the
     first digest (#314).

**Consequences.** The post PR carries the corrections the prompt does not make, so the raw-vs-shipped
diff stays the evaluation signal for the next version. #361 promotes v0.3.1 or names what blocks it.

## D067: The Digest Claim Check Reads Brand Sections; v0.3.1's Promotion Is Decided on Its Output (#361)

**Date:** 2026-12-11. **Status:** accepted (architect review of #361's plan, approve with changes;
the owner approved the plan at the plan gate: one PR, v0.3.1's promotion as its last commit, strict
brand-section naming, nested quotes a finding; revised after PR #371's first review round on the
architect's scope ruling, which the owner approved: one section reader, committed posts run the
whole check, the predecessor check in every view).

**Context.** D065 §6 left section scoping, prose-link exclusivity and the committed-post refs check
to #361; the owner's 2026-12-11 hand-off (D066 §4) added citation coverage after rendering and
quotes holding a quotation of their own, and made v0.3.1's promotion #361's.

**Decision (as reviewed).**
1. `claims.check_draft` gains a view-4 mode switched on by caller-injected tag lines and the
   sections `refs.sections` read (no `render` import in claims: changes imports claims, render
   imports changes). The I/O-free order of `digest_issue.py check` is one pure function,
   `postcheck.check_text`.
2. Brand sections come from one reader in `refs`: the region between `## What the news said` and
   `## Sources` (each with a blank line on each side), split only at generated brand headings. The
   claim check takes its line ranges (a unit is in the section holding its first line that is
   not a generated brand heading or a bounding heading; blank lines are kramdown's, `refs.blank`;
   comments are replaced by the line breaks they held so lines keep their place; lines split on `\n` alone
   and a lone carriage return is one), and so does the chart check. A first version re-derived the
   sections in the claim check, and edits that the two readers read differently passed
   unreported. Any other heading there (also after list markers), text before the first brand
   heading, a comment sharing a line with text anywhere after the frontmatter, an exact generated
   brand heading outside the region, or a missing, repeated or out-of-order heading is a finding
   (fails closed). A heading outside the region that only resembles a generated one, one blank
   rule for the chart and refs marker checks, and comment spans crossing the frontmatter are
   #335's (round 2 deferrals).
3. In brand B's section: the tag line equals the pack's; a quote passes only on an excerpt stored
   under B that names B (strict, the section brand); a citation of an article not labeled for B, or
   of a positive-item key, is a finding; every prose unit ends with a citation token. Only a
   unit's tail is read: a sentence-level rule, probed on the ten v0.3.x working copies, flagged
   the multi-sentence segments the model cites with one token, so a sentence inserted before a
   later token counts as that token's. The 6b reader never sees post-PR edits, so the owner's
   read of the post PR covers it (owner, who accepted the gap knowing the humanizer pass rewrites
   sentences there). A line indented as a code block in a section, and, above the methods footer,
   inline Markdown links, citation-like non-tokens (`[^…]`, `[n]`, `[ n ]`, fullwidth brackets,
   `[a4]`), backticks and three tildes in a row (a fence at any indent or after a container
   marker) in view-4 prose are findings; an indented code block outside the sections is #335's; `(3)`, `³` and `^3` are left to the reader
   (units and figures in news text). The footer and the layout after `## Sources` are not read
   yet: #335.
4. Brand chart markers must sit in their brand's section (`charts.check_charts`, `CHART`).
5. A quote holding a quotation of its own (an opening-shape or doubled single quote, an inner
   double-quote-like mark: the quote's own marks) is a finding in every view; a closing-shape single
   quote alone is read as an apostrophe (a plural possessive looks the same). An attribution with no
   quote marks is the 6b reader's, and a quote whose inner marks were dropped while it still
   matches an excerpt holding them is #370's (it needs the excerpt span mapping #370 builds).
6. Committed digest posts run `postcheck.check_text` in post mode in
   `tests/test_posts_frontmatter.py` (owner: the whole check now, which takes in #335's quote check
   on committed posts): citations, quotes and, on view 4, the brand sections, against their
   committed packs; a citation token on an earlier view fails. #335 keeps the footer and
   post-Sources layout checks and still blocks #314.
7. Kramdown survival is shown by a probe on the site's pinned stack (kramdown 2.5.2,
   kramdown-parser-gfm 1.1.0, `input: GFM`): tokens and their anchors, brand heading ids, the
   brand row, Sources ids and the tag line's emphasis survive, and a title holding `_`, `*` or
   `[^1]` is read as text, not footnote or emphasis. The probe's run is recorded on PR #371 and the
   script goes to #342, whose site build it seeds.
8. **v0.3.1 is production** (owner, 2026-12-11), promoted in the PR's last, separate commit on the
   new check's output over its five drafts and v0.3.0's at commit `712d8de`: every draft resolves its
   citations (no `REFS` or `CHART` finding), and each v0.3.1 draft has quote findings of the kinds
   `check` catches and the owner removes in the post PR (D066 §2); the 10-22 working copy also has
   one uncited segment, which `render` now refuses. v0.2.3 is superseded. D066 §5's known defects
   stand (#369, #370). Production does not mean publishable: #365 (the OG card states trend rows a
   v0.3.x post no longer states), #370, #342 and #335 still block the first view-4 post (#314).
   Tests that draft from packs before schema 1.2, which view 4 refuses, name v0.2.3.
9. A previous pack is checked as the current one's predecessor in `draft.build_request` for every
   view: view 4 reads none, and promoting it had dropped the check from the default draft, dry run
   and regeneration paths.

## D068: A View-4 Digest File's Tail Is Exactly the Generated One (#335)

**Date:** 2026-12-11. **Status:** accepted (architect review of #335's plan, approve with changes;
the owner approved the revised plan at the plan gate on 2026-12-12 and moved the review-round
deferrals to #373).

**Context.** #361 (D067) runs the whole digest check on committed posts but leaves the methods
footer unread and reads prose after `## Sources` under the owner-note rules (PR #371 review, FC3
and FC4; #335's 2026-12-11 scope amendment). D065 makes the footer code-written.

**Decision.**
1. `postcheck.check_text` takes the loaded prompt (keyword-only `prompt`, None when the file
   records no version) in place of `view4`; the view is read from it, and callers load it.
2. One writer of the expected tail, `render.tail_text(pack, trend_days, prompt)`: `## Sources`,
   the empty refs pair, the weekly heading, the empty weekly pair, `draft.methods_footer`.
   `render` writes its tail from it, and the check compares a view-4 file's tail against it with
   each well-formed block's interior collapsed (blocks found by `refs.parse_blocks` and
   `charts.parse_markers`); block contents stay with `refs.verify` and `check_charts`. Every
   differing line is a `LAYOUT` finding (its own class, not `REFS`). The `## Sources` line comes
   from one definition, `refs.bounds`, factored out of `refs.sections`, not a second implementation.
3. On view 4 the claim check never cuts at a methods footer: `check_text` blanks from the unique
   `## Sources` line to end of file, exact tail or not, and any footer-like block above it is
   reported as unparsed ("a methods footer outside the code-written tail"). Blanking only an
   exact footer would make an imitation earlier in the file the cut point and leave the brand
   sections unread (architect B1). Liquid and kramdown syntax is still looked for in the text
   before the blanking (D058): the tail's lines come from an unescaped generator, which `LAYOUT`
   compares only with itself (PR #374 review). Views 1–3 keep the cut at the last footer.
4. Exact equality, trailing newline included: Prettier 3.9.10 leaves the five v0.3.1 working
   copies byte-identical, footer included (probe, 2026-12-11). The footer has no manual escape
   hatch. A new prompt version does not affect committed posts (each footer is built from the
   post's own `digest_prompt_version`); a change to the view-4 footer wording, to
   `charts.funnel_caption` (which the footer reuses) or to the tail's headings fails committed
   view-4 posts in CI, as D064 and D065 already have it for the charts, Sources list and brand row.
   There is no re-render of a committed post (`render` builds a working copy from the raw draft);
   until #375, the repair is a hand edit guided by `LAYOUT`. Whether published generated wording is
   rewritten or the renderer versioned is #375's decision (the owner filed it from PR #374's
   round-1 scope ruling, which rejected freezing the footer per prompt version and a footer hash in
   frontmatter).
5. The architect recommends moving #335's review-round deferrals (a lookalike brand heading
   outside the sections, one blank-line rule in the block parsers, comment spans across the
   frontmatter, an indented code block in the owner's note) to a new non-blocking issue; this
   change closes the after-`## Sources` half of the last one. The owner moved them to #373.
6. The view-4 methods footer names the labeling pipeline's first stage (owner, PR #374): "Before
   a language model reads an article, a machine-learning classifier filters out articles that use a
   brand's name for something else, such as the animal for Puma, or mention the brand only in
   passing." It says what the classifier removes without claiming the language model reads
   everything else (articles that could not be downloaded or read never reach either model), and
   does not borrow the funnel caption's "about the brands themselves", which would credit the
   funnel's drop to the classifier (PR #374 round 3 and its scope ruling). It describes the
   process, as the collection sentence does, and assumes the production labeling run enables the
   pre-filter (`FP_CLASSIFIER_ENABLED`); no pack field records whether it ran, and the owner chose
   not to add one: readers need to know a classifier pre-filters, and the repository README gives
   the detail. It is set before the first view-4 post (#314), since published footer wording is
   #375's to change. Working copies rendered before it report one `LAYOUT` finding at that
   sentence until they are rendered again.

## D069: The Digest OG Card Shows the Funnel and the Issue's Brands (#365)

**Date:** 2026-12-12. **Status:** accepted (owner chose fork A at the plan gate; implemented with
#365).

**Context.** D060's right panel states the trend window's industry category rows. Under digest
prompt v0.3.x (view 4, D062/D065) the post is organized by brand and no longer states those rows,
so the card would state numbers the post does not. The owner chose to redesign the card (#365).

**Decision (fork A).**
1. Left panel, `This issue`: the funnel chart's three labels and counts (`charts.FUNNEL_LABELS`,
   `charts.funnel_values`), then `dedup.after`, which the methods footer states, labeled with the
   footer's before/after distinction. The sublabel's day count is derived from the window dates the
   post states (the card refuses a pack whose `window.days` differs from them).
2. Right panel: each window brand (`refs.window_brands`, in `refs.alphabetical` order, as the post's
   brand row) with its ESG items in this issue, the figure its brand chart caption states ("<M> of
   them in this issue"), read through the same `charts._brand_rows` and `charts._window_count` the
   caption uses (`charts.brand_window_items`). More than six brands: the five with the most window
   items, listed alphabetically, then "and <k> more brands", a count derived from the post's brand
   row.
3. Rejected: the window's weeks (after near-duplicate removal, beside a funnel counted before it,
   which the charts never set side by side); one funnel panel (the renderer draws exactly two panels;
   a chassis change D060 §1 kept).
4. `card.py` depends on `charts.py`, not the reverse: the shared category list and date/count helpers
   move to `charts.py`.
5. #349's row comparison stays; its "other trend table" criterion no longer holds (window items are
   the same in every table, D063) and becomes "a brief from another pack".

**Revises** D060 §2, §3, §4 ("labeled items" and the share-gate constant), the `n ≥ min_n`
sublabel its architect review adopted, and its Coupling note, and closes D065 §10's pointer
to #365. **Coupling.** The card reads the funnel labels, funnel values and per-brand window items
from `charts.py`, so they change with the charts; row 4's wording is the card's own and follows the
view-4 methods footer.

**Architect review (2026-12-12): approve with changes.** Blocking B1 (an import cycle: `charts.py`
imported from `card.py`) adopted as item 4. Important, all adopted: I1 name each panel's unit (the
right panel's items are one per article and topic, so they can sum past row 4), I2 the post's
casefold brand order, I3 this Coupling note and a test that the footer states `dedup.after`, I4 chart
output byte-identical across the refactor. Minor, all adopted: the derived day count recorded (M1), a
no-brand row that cannot contradict the funnel (M2), `--trend-days` unchanged (M3), the CLAUDE.md
Commands line and `posts/README.md`'s coupling sentence (M4).

## D070: The Digest Check Reports Article Text Copied Without Quotation Marks (#370)

**Date:** 2026-12-12. **Status:** accepted (architect pass at #370's plan; the owner set N = 8 and
put §7 in scope at the plan gate; implemented with #370).

**Context.** Digest drafts copy article wording without quotation marks, and nothing checks it:
`src/digest/claims.py` checks quoted spans only, and the skill's 6b reader listed 12-word runs by
reading. Article text is its publishers' (`posts/README.md`); an unquoted copy ships as the post's
own CC BY 4.0 prose. A plan-time probe over the v0.3.1 working copies found long unquoted runs;
runs of 6–7 words were names of events and awards, runs of 8 or more copied phrasing.

**Decision.**
1. `digest_issue.py check` (and the committed-post check, which lists the class) reports every
   unquoted run of at least `COPY_MIN_WORDS` words that appears verbatim in a source text, as its
   own finding class `COPY`, with the source article and field. N = 8, the owner's. Raising it later is
   safe for published posts; lowering it is not (#375).
2. Sources, from the committed pack: every window article's `title`, `description`, `lede` and every
   excerpt under every brand, plus positive items' `title`, deduplicated by article id. Not only the
   articles a sentence cites: copying is a publisher's-text problem whatever the sentence cites.
3. Words are `claims.tokens`, now defined through `token_spans` (core spans, edge punctuation
   excluded), so the quote check and the copy check share one word rule.
4. Link targets, citation tokens, generated headings and the quote spans `_quotes` returns (curly
   always; straight only when they paired) are cut as boundaries: no run joins across them. Text
   outside them is prose, single-quoted text included (fail closed). A view-4 section's first unit
   is skipped only when it equals the tag line code writes. Chart blocks, the Sources list, the brand
   row and the code-written tail are blanked by `postcheck.check_text` as before. The frontmatter
   (`title`, `description`) is not read.
5. Detection runs per piece between boundaries; sentences (split with citation tokens removed)
   only say where a run is listed, under the sentence holding its first word. Runs overlapping from
   different sources merge into one finding that lists each source.
6. Every view is checked; link text in views 1–3 is prose.
7. A quote whose matched excerpt span holds a quotation mark (`_NESTED`'s set)
   inside it, not at its outer edges, is reported as dropping its excerpt's quotation marks, unless
   another matching excerpt in the set its status was decided on holds the passage without one (or
   the same excerpt holds it without one at another placement), or the prose quote is already
   reported as nested (D067 §5 assigned this here).
8. The owner's options on a `COPY` finding are to rewrite it, quote it where the prompt's quote rule
   allows, or drop it; there is no "keep". The skill's 6b list (c) is retired.

**Coupling.** A change to `tokens`, `_NESTED`, the source set or a lower N re-checks published
posts in CI; the repair policy for a published post is #375's. A prompt version that adds an input
text field (#369) adds a source kind.

**Amendments (2026-12-13, owner, on the architect's scope ruling at #370's code review round 1).**
- §4: an inline link's brackets and target are blanked, not cut, so link text joins the prose
  around it (a reader sees no target; cutting there missed a copy split by a link). Citation
  tokens, generated headings and quote spans remain cuts.
- §5: the listed sentence is an approximate location: an abbreviation's period ("U.S. ", "Inc. ")
  can start one. Detection is per stretch between cuts and is unaffected. An abbreviation rule was
  deferred: it is brittle and changes only where a run is listed.
- §6 (unchanged): under v0.2.x a rule-9 fallback title of 8 or more words, and a title used as
  link text, are `COPY`. The prompt asks for them; that is accepted while v0.2.x is superseded. A
  views 1–3 exemption in code was rejected.
- §8: "quote it" is open only to a run with an `excerpt` among its sources, and the re-run quote
  check decides whether the quote stands; the prompts quote excerpts only, so a run from a title,
  description or lede is rewritten or dropped. The report carries no "quotable" marker: the quote
  check is the one authority. The skill records the owner's ruling on each finding.

## D071: A Post Is Built Into the Pages Site Before It Publishes, on the PR and in pages-sync (#342)

**Date:** 2026-12-13. **Status:** accepted (architect pass at #342's plan; the owner approved fork
B in one PR, `--future`, and #359's feed-reader and phone-width checks as manual; implemented with
#342; amended 2026-12-14 on the architect's scope ruling at PR #379's code review round 1, owner
approved).

**Context.** Nothing built the Pages site with a post in it before `pages-sync` pushed it to the
site's `main`, which three sibling publishers and the daily feed deploy share. `jekyll build` exits
0 on a missing layout, an unresolved image, an unknown category and unreadable frontmatter, so a
check that reads only its exit status catches little that #337 does not.

**Decision.**
1. A reusable workflow, `site-build-check.yml`, checks out the public Pages repo at `main` with no
   `token:` input (the job's read-only `GITHUB_TOKEN`, not persisted), applies
   `tooling/publish-to-pages.py` with `pages-sync`'s arguments and interpreter, mirrors the site's
   `deploy.yml` build recipe (adding `--future`; omitting purgecss; Python 3.12, `pages-sync`'s
   interpreter, on which the publisher and the checker run, not the site's 3.13, with no pip cache;
   like the site, no `--strict_front_matter`), and runs `tooling/check-site-build.py` on the built output: each
   post's page at its permalink with its title, its `og:image` equal to the post's `og_image` with a
   file of that name in the built `assets/img/`, no build-log warning or error naming it, and on a
   `digest` post the generated markup surviving the production build (asserted on elements, not
   comments).
2. It runs on pull requests (path-filtered) and as a `build-check` job in `pages-sync` that `sync`
   needs, so nothing is pushed unless the site built with the posts. What is built is the Pages
   repo's `main` as of `build-check`'s checkout; `sync` clones it again afterwards and may
   reconcile onto later tips, so commits that land there in between (a sibling's post, the feed
   export) are pushed alongside posts that were never built with them.
3. It holds no write credential to the Pages repo: `contents: read`, no environment, no secrets
   declared or passed, no persisted credential, no job-level `if:` on either job (a skip would skip
   `sync` silently), no `continue-on-error`, and every gated step on the detect output; pinned by
   tests. D051's `sync` steps are unchanged.
4. The frontmatter contract refuses `"` in `title` and `description`: the site writes both into
   meta tags unescaped, so a `"` would cut them short on the live page.

**Threat statement (owner accepts the residual risk).** On a push or dispatch to `main`,
`build-check` runs the Pages repo's Gemfile, `_plugins/` and `_config.yml` as they stand on Pages
`main`, gems from rubygems, `ruby/setup-ruby@v1` (a major tag) and unpinned apt and pip installs, with the runner's sudo. Pages `main` is writable by the three
sibling publishers' PATs and by this repo's feed export, so whoever holds one of those can run code
here. That code can reach the job's read-only `GITHUB_TOKEN` and, through the runner, the Actions
cache scope of this repo's `main`, which every workflow here that restores a cache reads: on
`main`, and on pull requests through the default-branch fallback (today `ci.yml`, `monitoring.yml`
and `prettier.yml`); it could poison a cache or make the check pass. It cannot reach `PAGES_SYNC_TOKEN`: that is an environment secret
only `sync` names, and `sync` runs as a separate job that uses only `actions/checkout` and
`actions/setup-python`, with no cache input and no `needs.build-check` reference (pinned by
`TestGate.test_sync_restores_no_cache_and_reads_nothing_from_build_check`). A
holder of a Pages-writing PAT already controls the site, so the new exposure is this repo's cache
scope. Pinning actions to commits is a repo-wide question, not decided here.

**Consequences.** A publish waits for a full site build. `build-check` adds failure causes outside
this repo (the site's own `main` broken, a gem, apt or pip outage, the recipe tripwire, the
timeout), which makes re-running an old failed publish likelier: a failed publish is recovered by a
dispatch from `main`, never a re-run, and #320's guard now blocks #314 (owner, 2026-12-14). The
tripwire fails when the site's `deploy.yml` no longer contains one of the recipe's four key
strings; an added flag or step there is not caught. Feed-reader rendering and the phone-width look
(#359's hand-off) are manual checks in #314's acceptance list; D064 and D065 are amended to match.
A digest built once on a throwaway branch (draft PR #382) showed that the production build removed every HTML comment, the chart markers included, and kept the figures, their SVGs, the citation tokens, brand headings, Sources entries and brand row. The SVG markup is not byte-identical to the source, and the checker asserts an `<svg>` in each figure without comparing its content. The post
and its built page are a test fixture (`tests/fixtures/site_build/`). Whether the Atom feed keeps
`viewBox` is checked on #314's built `feed.xml`.
A URL shared with another series' post (same year and slug, different date) is not caught here
(#380). Parsing and tripwire hardening that fails closed today is #381.

## D072: Collection Counts Failed Fetches by Class, and a Source Whose Every Call Failed Fails the Run (#387)

**Date:** 2026-12-15. **Status:** accepted (architect pass at #387's plan; the owner approved it
2026-12-16 with AC5 reworded to "Tests fake httpx (`MockTransport`) for both clients"; the API key
already in the collection logs is #400).

**Context.** Both collection clients logged a failed call and returned no articles, so a source
that failed every call looked like a quiet news day: exit 0, `collection_runs.status = 'success'`.
The NewsData SDK (`newsdataapi` 0.1.29, `NewsDataApiClient.__get_feeds`) retries 429, 500,
transport errors and unreadable bodies itself (default 5 tries, 1800 s apart, 300 s timeout) and
then raises one generic "Maximum retry limit reached" exception, so a 429, a timeout, a connection
error and a parse failure cannot be told apart through it; it also logs the request URL, API key
included, at INFO.

**Decision.**
1. Failure vocabulary `FetchFailure` (`rate_limited`, `http_error`, `transport`, `parse`) in
   `src/data_collection/fetch_failures.py`, with a `FetchResult` each client's `search_news`
   returns. #392's bulk path reuses both and adds `checksum`; "no new file" is not a fetch failure
   and never counts toward all-failed.
2. NewsData is called with httpx directly (the SDK's `news_api` is deprecated and hides the class);
   `newsdataapi` is removed. One retry after a short delay on `transport` and 5xx, none on 429; the
   API key never reaches a log line. Risk: the SDK's 30-minute sleeps recovered outages one short
   retry will not; #391's per-source metrics show whether it is enough.
3. Only `httpx.RequestError` and JSON/shape errors are classified; any other exception keeps the
   existing exception path (`'failed'`, exit 1). A call whose returned items all fail to parse is a
   `parse` failure. A GDELT body with no `articles` key stays an empty success.
4. Partial failure: counted in the run's stats, exit 0. Every call of the run's source failed
   (calls > 0): an error in `stats.errors`, so the existing rule applies, `'partial'` and exit 2;
   no new status value. A non-success run writes its errors to `error_message`, whose
   `<source>: all <n> calls failed` prefix names the source until #391 adds a column.
5. The cron wrappers capture the script's exit code under `set -e`, so a non-zero exit reaches the
   log line that reports it.

**Amendment (2026-12-16, PR #401 round-1 scope ruling, owner approved).**
- §1: #392's bulk path *is to* reuse `FetchFailure`/`FetchResult` and add `checksum`; nothing in
  the tree uses them for file fetches yet. *(Amended by D074 §4, #390: `checksum` is added by
  #390's parser, `gkg_parser.parse_gkg_file`, which returns `FetchResult`; #392's download is to
  return `http_error` or `transport`.)*
- §2: `--max-calls` and `api_calls_made` count fetches, as before; a retried NewsData fetch counts
  once and makes two HTTP requests (the SDK made up to five, uncounted). A retry that recovers is
  invisible to the run's stats (only a WARNING line records it), so whether one retry is enough
  needs #391 to count retried and recovered fetches (scope comment on #391). The key is in the
  query string and httpx logs request URLs at INFO; `collect_news.setup_logging` holding the
  `httpx` logger at WARNING is what keeps it out of the logs, tested through `main`; moving the
  key to NewsData's `X-ACCESS-KEY` header is #402. The query encodes spaces as `%20`, as the SDK
  did.
- §3: the clients used to log and swallow every exception, so an exception they do not classify
  now ends the run (`failed`, exit 1, no scrape phase).
- Hermetic tests of the cron wrappers' exit-code capture are #403.

## D073: A Lowercase "on running" Is Not a Mention of On Running, and Li-Ning Needs a Separator (#397)

**Date:** 2026-12-16. **Status:** accepted (architect pass at #397's plan, review on #397
issuecomment-7786924983; the owner approved the plan 2026-12-16, kept `LiNing`, and made the merge
wait on #287's corpus check, run by the owner from the branch). Amends D044 §2's invariant.

**Context.** #389's spike over GDELT GKG titles found Li-Ning's `\bLi\s*Ning\b` matching "lining"
and On Running's `\bOn\s+Cloud\b` matching "on cloud" (patterns are matched with `re.IGNORECASE`);
#287 records the same for "on running". #390 will match GKG titles against these patterns. D044's
tests pin that the scraper's brand test is never narrower than collection-time extraction, and both
legacy extractors (`api_client._extract_brands`, `gdelt_client._extract_brands`) match the lowercased
brand name in lowercased text, so they extract "on running".

**Decision.**
1. On Running's `On` token is case-sensitive inside each pattern (`(?-i:On|ON)`), the word after it
   case-insensitive, so the patterns behave the same alone or joined into one alternation under a
   global `IGNORECASE`. Li-Ning requires a separator (space or a hyphen form) or the case-sensitive
   run-together `LiNing`.
2. D044 §2's invariant is restated: the brand test is never narrower than collection extraction,
   except for listed brands whose first word counts only in the brand's casing or all caps (On
   Running: "on running" and "on Running" are rejected, though collection extracts them).
   The list (`FIRST_WORD_CASED`) lives in `tests/test_brand_match.py` with each brand's reason; the
   agreement tests skip only the lowercase sample for listed brands and check every other sample form
   for every brand, and tests assert that each listed brand is in `BRANDS`, that its patterns reject
   the first word lowercased or mixed case, and that collection still extracts the lowercase name.
3. The collection extractors are unchanged (fork B rejected): calling `brand_match` from them would
   widen NewsData extraction wherever a brand's patterns are wider than its name, and change the
   collector's keep/drop; special-casing On in both duplicates the
   rule in a client #393 deletes. `src/fp1_nb/feature_transformer.py`'s extractor feeds the served
   FP model's features and does not change.

**Accepted residuals.** A sentence-initial, all-caps or title-case "On Running/Cloud/Holding" still
matches ("Doubles Down On Cloud"); "On Cloud" must match. The personal name "Li Ning" still matches.
Run-together "Lining"/"LINING" as the brand no longer matches (collection's key is `li-ning`).

**Consequences.**
- Stored rows: the owner runs `scripts/triage_no_brand_content.py --dry-run`, then the move after a
  backup. #287 stays open for its corpus research and checklist; this change answers its item 2
  (extractors unchanged, the gate narrower).
- Digest quote outcomes (`claims.names_brand` and the paragraph's `brand_span`) and view-3/4 request
  bytes (`src/digest/changes.py`'s `names_brand` marks) follow the patterns, so a pattern change can
  make `draft_digest.py --from-draft` refuse an older raw draft (D053), and the committed-post check
  (`tests/test_posts_frontmatter.py`, D067) re-reads committed digest posts under the new patterns;
  the policy for repairing a published post is #375's.
- For #390/#388: collection patterns come from `brand_match`, with any stricter subset defined there
  rather than in the GKG parser, so collection stays within the gate; #390 extends the differential
  test to its matcher and carries the title-case residual to its gate.

## D074: The Bulk GDELT Path Matches Titles and Extracted Names With Strict Patterns, and Records Provenance in raw_response (#390, for #388)

**Date:** 2026-12-16. **Status:** accepted (architect pass at #390's plan, review on #390
issuecomment-7796286134; the owner approved the plan 2026-12-16 and declined the architect's minor
recommendation on Altra Running). Rules #388's epic-wide questions once; #391, #392, #393 and #398
read it. Amends D072 §1's attribution of `checksum`.

**Context.** GDELT's DOC API refuses this host (#387), so #388 moves GDELT to the bulk GKG 2.1
files. #389's spike read real files: one tab-separated member a zip, 27 fields a row, a
`<PAGE_TITLE>` in `V2EXTRASXML` on nearly every row (some with HTML entities), `V2.1DATE` the
file's processing stamp, no source-country field. Bare "Columbia" and "Brooks" match places and
people in titles; the extracted-names lists (`V1ORGANIZATIONS`, `V2.1ALLNAMES`) find articles whose
title names no brand, mostly passing mentions, which the owner keeps for now in place of the DOC
API's full-text search (#398 decides from labeled data).

**Decision.**
1. **Matching.** `src/data_collection/gkg_parser.py` matches the title, and each entry of the
   organizations and all-names lists one name at a time, with `brand_match.COLLECTION_PATTERNS`
   (`collection_brands_in_text`): `BRAND_PATTERNS` with Columbia Sportswear and Brooks Running
   counted only by their full names. Each collection pattern is one of the brand's
   `BRAND_PATTERNS` (tested), so the scraped-text test is never narrower than what the bulk path
   collected (D044, D073); a separate differential test covers the bulk matcher, since the
   collection extractors' test requires lowercase "on running" to be extracted. Altra Running
   keeps its bare `\bAltra\b` (owner: the press names the brand "Altra", and a full-name rule
   would lose those stories; no Altra false positive is known). Anta, Vans, Converse and Black
   Diamond are not narrowed: Vans, Converse and Black Diamond have no longer form, and requiring
   "Anta Sports" would also drop the press's plain "Anta"; the FP classifier and #398 handle their
   false positives. The title-case On Running residual D073 hands here is accepted;
   #398 reports On Running separately. A lowercase organizations entry does not name On Running;
   an all-names entry in the source's casing does.
2. **Provenance.** No migration. A bulk row's `raw_response` is `{"source": "gdelt_gkg",
   "gkg_record_id", "gkg_date", "matched_by": {"title", "organizations", "all_names"}}`, each a
   list of brands, so #398 can ask "organizations only" (the raw row is not stored).
   `gkg_parser.GKG_SOURCE` is the one spelling of the source; #391's run-source vocabulary reuses
   it. A run's source (what a run did) and an article's provenance (which source inserted the row)
   are different fields. `raw_response` is `json`, which `->`, `->>` and
   `json_array_elements_text` read.
3. **Rows.** A row that is not a web article, has no title, or names no brand is left out and
   counted (`FetchResult.dropped`: `non_web`, `no_title`, `no_brand`). A row without 27 fields, or
   whose URL is not a storable http(s) URL, or whose title holds a control character or is too long
   for the unique `lower(title)` index, is malformed (`unparseable`): a value that fails an INSERT
   aborts the collector's shared session. Optional fields that would not store become None.
   `language` is `en`, `country` is empty, `published_at` is `V2.1DATE`. `article_id` is md5(url),
   the DOC rule, so a URL stored from the DOC path collides. No within-file dedupe: the collector
   dedupes by id and title.
4. **Failures.** An md5 mismatch is a new `FetchFailure.CHECKSUM`, added here (D072 §1 said #392
   would add it); it counts toward all-fetches-failed. An unreadable zip, a member count other than
   one, a member not named with 14 ASCII digits and `.gkg.csv`, a member compressed other than
   stored or deflate, or a declared unzipped size over `settings.gkg_max_uncompressed_bytes`
   (`GKG_MAX_UNCOMPRESSED_BYTES`, default 64 MiB) is `parse`, with the size in the detail. In
   CPython's zipfile, a plain `read()` decompresses up to 1 GiB (deflate), or without limit (bzip2,
   LZMA), before trimming to the declared size, and a corrupt LZMA stream raises outside the zip
   errors; hence the compression allow-list, and the member is read with
   `read(<declared size> + 1)`, which zipfile passes to zlib as its output limit, so memory stays
   near the declared size, within the cap (pinned by
   `tests/test_gkg_parser.py::test_decompression_stays_bounded_when_a_header_understates_the_size`,
   so a Python change that drops the bound fails CI). zipfile returns no more than the declared
   size and checks the CRC over it, so a header that understates the size is refused when the CRC
   does not match; the extra byte makes the check run at a declared size of 0 too (`read(0)`
   returns nothing unchecked). **Accepted
   residual:** with a CRC forged over the shorter content, the member reads as that prefix. The md5
   against GDELT's listing is what the file is trusted on, and #392 fetches the listing over HTTPS,
   so whoever could forge that could forge arbitrary rows; decompressing the raw stream ourselves
   to close it (rebuilding part of zipfile) was declined (round-1 scope ruling on PR #406, owner
   approved 2026-12-17). Every row malformed is `parse`. Nothing in the bytes raises.
5. **Return type.** `FetchResult` gains `dropped` (the API clients leave it empty); there is no
   wrapper type, so #392's download failures and parse results share one shape. GKG's `no_brand`
   count is not the collector's `articles_no_brand` (for #391).

**Consequences.**
- #392: fetch `lastupdate.txt` and `masterfilelist.txt` over HTTPS (or the md5 is no integrity
  check), cap a download at its listed size, rule whether an oversize file is retried or marked
  processed, and pass parser output through the collector's filters.
- #393 deletes the DOC client and the test comparing `article_id_for_url` with it; the literal-md5
  test stays.

## D075: Each Collection Run Records Its Source and Per-Source Fetch Metrics on collection_runs (#391, for #388)

**Date:** 2026-12-17. **Status:** accepted (architect pass at #391's plan, review on #391
issuecomment-7801774314; the owner approved the plan 2026-12-17, adopted §11 (the architect's
dry-run recommendation) and `run_mode` in #391, and added §12; amended by PR #407's round-1 scope
ruling, which the owner accepted 2026-12-17).

**Context.** `collection_runs` had no source column and no failure counts. GDELT's DOC API failed
for months while its runs looked like quiet news days (#387), and a run's source showed only in the
`<source>: all <n> calls failed` prefix of `error_message` (D072 §4). D072 §2 left open whether
NewsData's single retry is enough, and a retry that recovers was visible only in a WARNING line.
#396 will flag a degrading source from these records: a failure rate over a span, a no-yield streak
(including no run at all), and yield below a trailing baseline. #392 adds the bulk GKG path, which
fetches files rather than making calls. #394 backfills from historical files. D074 §2 ruled that a
run's source and an article's provenance are different fields.

**Decision.**
1. **Shape.** The new fields are columns on `collection_runs`, one row per run and one source per
   run. A command that ever collects several sources writes one row per source. A per-source child
   table was rejected: no current or planned run spans sources, and it would add a join to every
   read and a second write on the exception path.
2. **Source.** `source` is one of `newsdata`, `gdelt` (the DOC API) or `gdelt_gkg`
   (`gkg_parser.GKG_SOURCE`). It names the fetch path, not the CLI flag: a bulk run says `gdelt_gkg`
   even if #392 exposes it as `--source gdelt`. It is written when the run is created, so a run that
   raises still has it; `create_collection_run` requires and validates it. The caller creating the
   run passes it: `collect_daily_news` writes `NewsCollector.source`, which equals the fetch path
   for both call sources, and a run on the bulk path passes `gdelt_gkg` whatever its CLI flag
   (#392). Rows written before
   migration 010 keep `source` NULL, meaning unknown, and are not backfilled. Once #393 deletes the
   DOC client, `gdelt` remains only on historical rows and is not renamed.
3. **Unit.** A source's fetch unit (`call` for `newsdata` and `gdelt`, `file` for `gdelt_gkg`) is
   derived from one mapping in code, which is also the source vocabulary. It is not stored.
4. **Counts.** New columns: `fetches_attempted`, `fetches_succeeded`, `fetch_failures` (JSONB,
   `FetchFailure` value → count), `fetches_retried`, `retries_recovered`, `articles_returned`
   (articles a source returned on successful fetches, before the collector's filters),
   `articles_unparseable` and `articles_dropped` (JSONB, `FetchResult.dropped` summed by reason),
   kept separate from the collector's `articles_no_brand` (D074 §5). `articles_fetched` keeps its
   meaning: rows inserted as new. Invariants: `fetches_succeeded + sum(fetch_failures) =
   fetches_attempted` and `retries_recovered <= fetches_retried <= fetches_attempted`. A poll that
   finds no new file adds nothing to `fetches_attempted` (D072). Every new column is nullable with no
   SQL default, so NULL means not recorded (migration 008's rule): `complete_collection_run` writes
   every count, `0` and `{}` included, and a run killed before it completed keeps its `source` and
   `run_mode` with NULL counts. With no default on either side, `create_all` and migration 010
   build the same schema. A fetch that raised returned no result and is not counted: the run ends
   with status `failed` and its exception in `error_message` (owner, PR #407 round 1). *(Amended by
   D076, #392: a failed run's `error_message` is its exception followed by the errors recorded
   before it, at most five entries; both collectors.)*
5. **`api_calls_made`.** *(Amended by D076 §10, #392: a file-unit run writes `api_calls_made` NULL at creation.)* Kept for existing readers. Call-unit runs write it from the same count as
   `fetches_attempted`, not from the client's lifetime counter; file runs write NULL. Both are
   written when the run completes; a run killed before it completed keeps the insert default 0.
   `fetches_attempted` supersedes it.
6. **Run mode.** `run_mode` is `live` or `backfill`, written when the run is created, so a backfill
   does not enter a live source's baseline or streak. `collect_daily_news` derives it: a run given a
   start date (`gdelt_backfill.py`, `--start-date`) is `backfill` (`collector.run_mode_for`).
   `create_collection_run` takes `run_mode` keyword-only with no default, so a caller that leaves
   it out is refused rather than recorded as `live`; #394's mode passes `backfill`.
   *Amended 2026-12-19 by D077 (#393):* `gdelt_backfill.py`, `--start-date` and
   `collector.run_mode_for` are deleted with the DOC client; `collect_daily_news` is NewsData only
   and always writes `live`.
7. **Scrape stats.** `articles_scraped` and `articles_scrape_failed` stay run-level. They count the
   shared pending-scrape queue and are not a measure of a source's health.
8. **Retries.** `FetchResult.retried` is set on the final result of a fetch that was retried. A
   recovered retry is a retried fetch with no failure. A retried fetch counts once in
   `fetches_attempted` (D072 §2 amendment).
9. **One counting seam.** `SourceRunMetrics` in `fetch_failures.py` turns each `FetchResult` into run
   counts through `record(result)`. `CollectionStats` holds one and reads its failure, unparseable
   and call counts from it, with no second count. #392's file loop records through it and writes
   through `create_collection_run` and `complete_collection_run`.
10. **Exception path.** The caller owns the run's metrics, so a run that raises writes the counts it
    reached, with status `failed`. An article counts as new, and a scrape as scraped or failed,
    only after its session commits. *Amended 2026-12-19 by D077 (#393):* each scrape's update has
    its own session, so the rule holds per article.
11. **Dry run.** `--dry-run` writes no `collection_runs` row (owner): a dry run's `articles_fetched`
    counted articles it would have saved, which a reader of these records would take for yield.
12. **Timestamps.** `started_at` and `completed_at` become `TIMESTAMP WITH TIME ZONE` in migration
    010 (owner). The model declared `started_at` time-zone aware while tables built before it hold
    `timestamp without time zone`, and `completed_at` was naive in both. Both were written from UTC
    clocks, and production's server TimeZone is UTC, so the conversion reads stored values as UTC
    (`USING ... AT TIME ZONE 'UTC'`); migration 010's header lists the checks the owner runs before
    applying it. Only a column still naive is converted, and the migration fails unless both end up
    aware. A reader's `::date` on these columns takes its day from the session's zone (UTC by
    default); the queries this change adds use `(started_at AT TIME ZONE 'UTC')::date`, and the
    earlier readers are #409.

**Consequences.**
- `daily_labeling`'s 24-hour counts are deliberately updated: still one row per run, but a dry run
  writes no row, and a failed run now contributes the articles it committed and scraped (it wrote
  zeros before).
- #392 records through `SourceRunMetrics` with source `gdelt_gkg`, and does not derive processed-file
  state from these run-level counts, which cannot say which files a run processed.
- #394 writes `run_mode = 'backfill'`.
- Deferred to #392's plan (pointer on #392): an end-to-end database test per run writer, whether
  the clients carry a run source, file-unit wording of the all-failed error and the no-call log
  line, and whether a file run writes `api_calls_made` NULL at creation.
- #396 reads live rows per source; treats a NULL source as unknown, a stale `running` row as a
  failed run, and a `failed` run as a failure whatever its counts say; normalizes yield per fetch;
  does not read the scrape columns as source health; and keeps its own list of expected sources,
  which drops `gdelt` after #393.
- A new failure class or drop reason needs no migration.
- Applied to production before the code that writes the new columns reaches the collector (the
  new code fails at its first INSERT on an unmigrated table; the code before it runs unchanged on a
  migrated one). A check that names the missing migration at startup is deferred to #408
  (recording applied migrations).
- The DB-tier test applies 010 to a frozen copy of the pre-010 table, under a session that is not
  UTC, and compares the result with what `create_all` builds from the model. A further run field
  needs a later migration, the model change, and its own comparison against a frozen pre-migration
  table.

## D076: The Bulk GDELT Path Tracks Each GKG File in a gkg_files Table, Committed With Its Articles (#392, for #388)

**Date:** 2026-12-18. **Status:** accepted (architect pass at #392's plan, approve with changes;
the owner approved the plan 2026-12-18, kept the one download retry, and accepted the defaults
pending measurement in operation, #410). Amends D075 §5 for file-unit runs, and D075 §4 for a
failed run's `error_message` on both collectors (round-2 amendment below).

**Context.** #392 fetches GKG files on a schedule and must catch up after missed runs without
gaps or double work. #389 measured about 120–140 brand-matched rows a day, 0–4 already stored,
210–470 MB a day zipped; GDELT keeps every file online. `masterfilelist.txt` is about 130 MB and
its host serves byte ranges (checked 2026-12-18). D074 trusts a file on its md5 only if the
listing came over HTTPS.

**Decision.**
1. **State.** A `gkg_files` table (migration 011, `IF NOT EXISTS`, identical to what `init_db`
   builds): one row per listed stamp the path has resolved, `status` `processed`, `refused` or
   `failed`, with the listing's url, size and md5, the failure class, attempts, articles returned,
   the run and its mode. A file's articles and its `processed` row commit in one transaction. Not
   derived from `collection_runs` (D075).
2. **Selection.** Listed stamps newer than the newest live row, plus every `failed` row, oldest
   first, at most 48 a run (`GKG_MAX_FILES_PER_RUN`, `--max-files`). `processed` is final;
   `refused` (the parser's `parse`, including oversize) is not retried, and deleting its row
   re-queues it. A download failure or md5 mismatch is `failed` and retried every run until it
   succeeds. The first live run anchors at the current file. A horizon older than 3 days
   (`GKG_CATCHUP_MAX_DAYS`) is a run error naming the skipped span; the run continues from now
   minus 3 days.
3. **Containment and concurrency.** An exception in a file's body rolls back that file, marks it
   `failed` and moves on. A run claims a stamp before downloading it (insert on conflict do
   nothing; skip-locked for a retry); a stamp another run holds is skipped and not counted. No
   global lock.
4. **Listing.** HTTPS only, no HTTP fallback, no redirects, TLS verified, host pinned to
   `data.gdeltproject.org`. `lastupdate.txt` for the newest file; the tail of `masterfilelist.txt`
   by Range requests for catch-up, a 206 with a consistent `Content-Range` required (a 200 is
   refused). A stamp listed with conflicting size or md5 is refused. A failed listing fetch is a
   run error, not a file fetch (D072). Each download is capped at its listed size, held in memory,
   retried once on transport or 5xx (owner's call at the plan gate).
5. **Run errors (exit 2).** A failed or refused file; a listing failure; a stale feed (newest
   listed file older than 90 minutes at run start, `GKG_STALE_AFTER_MINUTES`); a catch-up skip; a
   zero-match day: a UTC day judged once, by the run that completes it (a later stamp is in the
   table, none of the day's rows is `failed`, and the day is not cut by the anchor or a skip),
   when its `processed` rows returned no article. No new file on a fresh feed is not an error and
   records no fetch. Run-level errors are written ahead of file errors in `error_message`.
   "Not cut" is read from the table: a row is stamped before the day (tracking began before it),
   and no two consecutive rows from the last one before the day to the first one after it are
   more than the stale span apart (a skip or an outage); a few missing GDELT slots do not stop a
   day being judged. The run that completes a day is the one for which it is complete with its
   own rows and was not with them taken as `failed`.
6. **Shared code.** Filtering (pure), saving (counts returned, added after the caller's commit,
   D075 §10), scraping and the run lifecycle are module-level functions both collectors call. The
   run source is a lifecycle argument; the clients carry none.
7. **CLI.** `collect_news.py --source gdelt_gkg` until #393 switches the cron. *Amended
   2026-12-19 by D077:* the cron runs it (#393).
8. **Unchanged.** Scrape order and caps; no cross-source URL dedup beyond the md5(url) id and the
   title check. *Amended 2026-12-23 by D079 §9 (#394):* both pending queues (scrape and labeling)
   are taken newest published first (`database.newest_published_first`).
9. **Disk.** Nothing is written to disk; one file in memory at a time; no retention window, since
   GDELT keeps every file online.
10. **Amends D075 §5.** A file-unit run writes `api_calls_made` NULL at creation. The all-failed
    error and the no-fetch log line word the unit from `fetch_unit`.

**Consequences.**
- #394 writes `gkg_files` rows through the same per-file path (resumable; live and backfill never
  process a stamp twice), finds gaps by set difference, and must keep its rows from crowding
  NewsData's out of the `created_at`-ordered scrape queue.
- #393's cron switch is `--source gdelt_gkg` with `--max-files`; deleting the DOC client does not
  touch the bulk path.
- A missed run cannot report itself; liveness stays with `run_audit` and #396.

**Amendment (2026-12-18, PR #411 round-1 scope ruling, approved by the owner).** Code review
found that §2's horizon left files below the newest row unread for good, and that §3's claims
about overlapping runs did not hold. The owner chose the live lock (option A), a retry share of a
quarter (to be measured, #410), the savepoint per article including its change to the API
sources, and to keep every hardening item in #411.
- **Context.** #389 reported about 120 brand-matched titles a day under the lenient patterns, 54
  under the strict ones, and about 84 more found by extracted names only (not "120–140").
- **§1.** The migration and the model are compared in
  `tests/test_gkg_collector_db.py::test_migration_011_builds_what_the_model_builds`.
- **§2.** A live run reads every listed file with no row from the window's start (the later of
  `GKG_CATCHUP_MAX_DAYS` before now and the oldest live row) through the newest listed file, plus
  the live `failed` rows. Retries take at most a quarter of the run's files (at least one), oldest
  first; new files fill the rest. A row's `run_mode` is that of the run that first claimed it and
  never changes. Deleting a `refused` row re-queues it while its stamp is inside the window; older
  stamps are #394's. Every live run reads the master list's tail for the window; a failed read is
  a run error and the run still reads the newest file. `GKG_CATCHUP_MAX_DAYS` must be 1 to 30
  (the run is refused otherwise), as must a file bound and a stale limit of at least 1. The
  window's start uses the oldest live row in the table, not only the rows a run loads. The
  ceiling error is unchanged. A file that keeps failing is retried by later live runs within the
  retry share; the owner may set it `refused` by hand; a cap on attempts is left to #410.
- **§3.** A live run holds a PostgreSQL advisory lock across reading files and judging days; a
  second live run records a run error and reads nothing. Backfill runs do not take it. Residual: a
  live run's claim of a new stamp a backfill holds waits for it, then skips it if it was resolved.
  *Amended 2026-12-23 by D079 §3 (#394):* a backfill's range ends below the oldest live row, or at
  or before today's midnight when there is none, so this residual no longer arises in practice.
  Each article is saved in its own savepoint; a unique violation counts as the duplicate it names,
  not a file failure, on the API sources too (the title check behind it is #412). If marking a
  raised file `failed` itself fails, the run raises.
  *Amended 2026-12-28 by #412 (architect review approved with changes by the owner):* the title
  check runs on the value stored. `text_normalize.stored_title` (`normalize_text`, then stripped)
  is the rule `upsert_article` stores titles by (`scripts/repair_text_encoding.py` still writes
  `normalize_text` unstripped; #430): `upsert_article` stores it and checks `lower(title)` in SQL
  against `lower()` of it and of the normalized title before stripping, so the check covers every
  title the unique index would refuse. The second key keeps a padded title identical to a padded
  row stored before #412 a duplicate, and can go once stored titles are rewritten (#430). Titles
  are stored stripped from #412's merge; stored rows are not rewritten. The check runs whenever
  the stored value is not `None`, so a second whitespace-only title is a duplicate. The savepoint
  stays as the backstop for a title another run stores meanwhile. `collector.normalize_title`, the
  in-run key, is `stored_title` lowercased in Python. Residuals: Python's and PostgreSQL's
  `lower()` can disagree, so a pair Python lowercases alike is dropped in-run though the database
  would store both (they differ in case alone); agreement with the index assumes the `title`
  column uses the database's default collation (the models set none); a new title matching a
  stored row only once the stored side is normalized or stripped is still stored (#430).
- **§4.** A file listed over `GKG_MAX_UNCOMPRESSED_BYTES` plus zip overhead is `refused` without
  being downloaded. Only a unique violation counts as a duplicate article; any other integrity
  error takes the ordinary error path. A download failure is `rate_limited`, `http_error` or
  `transport`, never `parse`. Any line naming a GKG file must be a well-formed listing, or the listing is refused.
  Every request asks for the body uncompressed and refuses another encoding; every body must be
  read within 5 minutes of the start of its body read; TLS verification is set explicitly.
  Nothing bounds the request phase as a whole, so a stalled request holds the file's transaction,
  its claim and the live lock until it ends. Accepted residual (owner, PR #411 rounds 4 and 5); a
  run-level wall clock around the bulk cron command is #393's. *Amended 2026-12-19 by D077:* the
  cron's wall clock bounds it (SIGTERM at 3000 s, SIGKILL 60 s later, on a host that stays
  awake); a manual run has no bound.
- **§5.** A stamp the run newly claimed is absent, not `failed`, when testing whether a day was
  complete before the run. Accepted residual: a day whose completing run ends before judging it
  is left unjudged (#396 covers yield). Errors a run recorded are kept on it, and logged, even
  when the run then raises (see the round-2 amendment for how a failed run stores them).
- **§6.** Filtering is not pure: it adds to the seen sets the caller passes, which the bulk path
  copies and keeps only once a file commits.
- **Counting (D075 §4 per file).** A file counts as one fetch, in its result's class, once its
  download and parse returned, even if its transaction then raised; one that raised before that
  counts nothing. Either way it is a file error.
- **Dry run.** A dry run writes no rows; `init_db` may create a missing table (#408).

**Amendment (2026-12-18, PR #411 round-2 fix and round-3 scope ruling, approved by the owner).**
Amends D075 §4. A run that raises keeps the errors it had recorded, and `collector.run_lifecycle`,
which both collectors run, writes a failed run's `error_message` as the exception first, never
cut, then the run's recorded errors (for the bulk path, run-level errors before file errors), at
most five entries in all and "(+N more)" for the rest. This applies to NewsData and DOC API runs
as well, where it keeps, for example, an all-calls-failed error recorded before the scrape phase
raised. Nothing parses `error_message`; #396 reads status and counts. Accepted residual: the
entries are joined with "; ", so an exception text holding "; " cannot be split back out. D072
§4's all-failed prefix now follows the exception on a failed run; `collection_runs.source`
(D075) names the source.

---

## D077: The GDELT Cron Runs the Bulk Path Hourly Under a Wall Clock, and a Killed Run Stays `running` (#393, for #388)

**Status:** Accepted (owner, 2026-12-19, at #393's plan gate; architect review 2026-12-19)

**Context.** #392 built the bulk GDELT path (`--source gdelt_gkg`, D076) but the GDELT cron still runs
the DOC API. D076 amendment §4 left a residual: nothing bounds a bulk run's request phase, so a server
trickling bytes can hold a file's transaction, its claim and the live advisory lock indefinitely. The
owner decided on 2026-12-15 to delete the DOC client.

**Decision.**
1. `scripts/cron_scrape.sh` runs `collect_news.py --source gdelt_gkg --scrape-limit 50` under
   `timeout --kill-after=60 3000` (no `--foreground`, so the whole process group is signaled), with
   `--frozen --no-sync` kept (#51): SIGTERM at 3000 s, SIGKILL 60 s later. `GDELT_WALL_CLOCK_SECONDS`
   in the wrapper's own environment (not the project's dotenv file) overrides 3000; a value that is
   not a positive whole number of seconds is refused, logged, and exits 2. `setup_cron.sh` schedules it
   hourly at minute 30, replacing an installed entry with another schedule, and `status` reports the
   line installed. *Amended 2026-12-19 (PR #413 round-3 scope ruling, owner):* the job counts as
   installed only when the crontab's live lines naming `cron_scrape.sh` (comment lines excluded) are
   exactly the current entry; any other live line (another schedule, a duplicate, a prefix on the job
   line) is reported by `status` and replaced by `install-scrape`, which removes every line naming the
   script, a comment line included (accepted residual: `remove-scrape` did so before #393). On a host that stays awake a scheduled run ends before the next starts, so the
   previous scheduled run's lock does not refuse it. Two exceptions, accepted: timeout's timer does
   not advance while the host is suspended, so a run that spans a suspend can outlive the next start;
   and a manual live run has no wall clock. Either can hold the live lock, and the next scheduled run
   then records the held lock, exits 2, and still runs its scrape phase (the lock covers file reading
   only, D076). Declined: a watchdog in the wrapper counting wall time across a suspend (scope ruling
   on PR #413: a second kill path in shell, for a residual #396 can tolerate).
   *Amended 2026-12-21 (#410, owner):* the schedule is hourly at minute 35, not 30. GDELT lists a
   file at its quarter-hour stamp before it serves it, and a run starting at :30 asks for the :30 file
   about 3 s later: 4 of the bulk path's first 27 runs (2026-12-19 to 2026-12-21) got an HTTP 404 on
   that file, recorded `partial` and exited 2; the next run processed each file. Five minutes of
   margin narrows the race and does not close it; treating a 404 on the newest listed file as not yet
   available (a change to D076's run errors) waits for #410's count of 404s on the newest file at :35.
   A run still ends before the next starts (50-minute wall clock).
2. A run stopped at the wall clock is not recorded by the process: SIGTERM's default action ends it,
   its connection closes, the in-flight file's transaction and claim roll back, and the live lock is
   released. Its `collection_runs` row stays `running` with its source and mode (D075 §4). A
   `running` row is inferred stopped, not known to be: one that outlives the next scheduled run may be
   a run that spanned a suspend, a manual run, or a run stopped by the wall clock, an out-of-memory
   kill or a host restart, and a later run that completed does not show the earlier one stopped
   (the lock does not cover the scrape phase). #396 chooses its own age rule with those in mind
   (D075 Consequences). Declined: a Python SIGTERM handler (a database wait defers it, it needs a
   one-shot guard and depends on uv's signal handling) and a sweep by the next run (a second writer to
   D075's record). Deferred to #396: a marker of what started a run (cron or a person), which needs a
   migration.
3. `scrape_pending` commits each article's update in its own transaction, so a kill loses at most one
   scrape and no scrape holds row locks across the phase. The pending list is not claimed, so two
   scrape phases running at once can both scrape an article; `update_article_content` is one UPDATE
   whose WHERE clause requires `scrape_status = 'pending'`, so the first committed write wins and a
   later one writes nothing, is counted as neither scraped nor failed, and is logged. A failed first
   write that wins over a later successful scrape leaves the article unlabelable, as if only one run
   had scraped it. Deferred: a row claim (`FOR UPDATE SKIP LOCKED` or a `scraping` state); after the
   conditional write only a duplicate fetch remains.
4. The DOC client is deleted (`gdelt_client.py`, `gdelt_backfill.py`, `GDELT_TIMESPAN`,
   `GDELT_MAX_RECORDS`, `--timespan`/`--start-date`/`--end-date`); `--source gdelt` is refused, not
   aliased. `NewsCollector` loses its GDELT-only parameters, and `collector.run_mode_for` is deleted:
   a NewsData run is always `live`. `SOURCE_UNITS` keeps `gdelt` for historic rows.
5. **Wrapper test.** `tests/test_cron_wrappers.py` runs each cron wrapper from a temporary project
   tree with a stub `~/.local/bin/uv` and cron's minimal environment, and checks the exit code each
   returns and logs (#403), the GDELT command, exit 124 at a shortened wall clock, the 137 wording
   and the refused wall-clock values; and runs `setup_cron.sh` with a stub `crontab`. Process-group
   delivery and the 60 s backstop are pinned as text only (a timing test was declined at the scope
   ruling).

**Consequences.** The NewsData cron has no wall clock, so #396 has no such bound for `newsdata` rows.
The digest methods footer's "brand-name queries" wording is #395's.

**Amendment (2026-12-26, #395, architect review on #395 approved with changes by the owner).** The
methods footer states collection in one sentence true of both ways GDELT articles reached the
database, the DOC API's brand-name search (last run 2026-12-19) and the bulk GKG files matched by
brand name: `draft.COLLECTION_SENTENCE`, used in every view, with a link to `docs/COLLECTION.md` for
the details (owner); that document's Overview says how each source finds articles, in both GDELT
eras (code review round 1, owner). A date-conditioned clause was rejected, since no pack field
records which collector found an article (an article's `source` is its publisher). The launch post's
collection step is general too and points to the same document; its dated Update note names the
switch. No new decision entry (architect, owner).

## D078: pages-sync Refuses a Run Behind a Later Commit on the Publisher's Inputs, Fetching main Itself (#320)

**Status:** Accepted (owner, 2026-12-21, at #320's plan gate; architect review 2026-12-21)

**Context.** A re-run of a `pages-sync` run keeps its original `github.sha`. It joins the
`pages-sync-publish` concurrency group, where it can cancel a pending newer publish and push older
`posts/` content. Since #342 (D071), `sync` needs `build-check`, so failed publishes, and with them
the "Re-run failed jobs" button, are more likely.

**Decision.**
1. **A step, `Guard — refuse a run behind a later posts/ change`,** in `sync`.
   - **Placement:** after the detect step and before the PAT preflight, the Pages clone and the
     transform.
   - It names no secret, and its condition is the detect step's, with no status function.
   - It refuses every publishing run, not only re-runs (fork A): `pages-sync` never publishes when
     main's guarded paths, as fetched by the guard, differ from the sha's or a later commit changes
     them.
   - No newer run is promised. A change to `tooling/publish-to-pages.py` alone triggers none (the
     push filter is `posts/**`), a re-run can cancel the pending one, and newer runs may already
     have finished. Every refusal message therefore says to dispatch from main (a failed fetch or
     `rev-list` stops the step with git's own error). A dispatch is harmless when nothing differs,
     because the publisher compares content.
   - **Cost:** a red run whenever a later change overtakes a run. Adding
     `tooling/publish-to-pages.py` to the push trigger, so that a newer run always exists, was
     deferred at code review: it would change when the shared Pages site is written.
   - **Amended 2026-12-22 (#416, owner): manual dispatch stays the policy.** The push trigger
     stays `posts/**`. After a publisher change, or a refusal, the owner runs a dry-run dispatch
     from main, then a publishing one. A trigger on the publisher would re-transform and push every
     published post to a site shared with three sibling publishers and the feed export, with no dry
     run first, to save one dispatch per rare publisher change.
   - Dry runs (`DRY_RUN` exactly `true`) are exempt.
2. **The guard fetches main itself,** anonymously and blobless, into `refs/pages-sync/main` (with
   `GIT_TERMINAL_PROMPT=0`). It does not read `refs/remotes/origin/main`, because
   `actions/checkout` (v6, `src/git-source-provider.ts`, `src/ref-helper.ts`) resets that ref to
   `github.sha` when the branch has moved: with `fetch-depth: 0`, checkout fetches again with
   `+<sha>:refs/remotes/origin/main` and requires the two to match. A guard comparing against
   `origin/main` would never refuse. The source checkout takes `fetch-depth: 0` and
   `filter: blob:none` for the sha's ancestry.
3. **Refusal conditions:**
   - the fetch fails;
   - the sha is not a commit;
   - the sha is not an ancestor of main;
   - `git rev-list <sha>..refs/pages-sync/main` over the guarded paths is non-empty. The message
     names the newest such commit and the count.
   - `git diff-tree -r --quiet <sha> refs/pages-sync/main` over the guarded paths reports a
     difference. This catches a merge whose result equals one parent's on those paths: history
     simplification leaves such a merge out of `rev-list`. The comparison reads tree objects only.

   Any failing command refuses. `merge-base --is-ancestor` and `diff-tree --quiet` answer with
   exit 1; any other non-zero exit from them refuses under its own "could not …" message, not the
   message for their answer.

   A run behind a change and its revert is still refused. That refusal is loud and rare.
4. **Guarded paths:** the publisher's inputs, `posts/` and `tooling/publish-to-pages.py` (owner).
   After a publisher fix and a dispatch, a re-run of an older sha would otherwise republish with
   the older transform, and content-compare would push it. #320's second criterion is amended to
   match.
5. **Accepted gaps:**
   - A re-run of a run created before this change uses that run's workflow file, which has no
     guard.
   - OG cards are covered only because they live under `posts/images/`, a convention the publisher
     does not enforce.
   - A re-port from or to the sibling repos must keep the guard; it is repo-local logic (D051 §5).

## D079: The GKG Backfill Reads Below the Live Window Through the Same Per-File Path, and Both Pending Queues Are Taken Newest Published First (#394, for #388)

**Status:** Accepted (owner, 2026-12-23, at #394's plan gate; architect review 2026-12-22,
issuecomment-7944881690, approve with changes; plan rev 2, issuecomment-7945151161; §2, §3, §6–§9
revised 2026-12-23 at code review round 1 by the owner on the architect's scope ruling)

**Context.** Before the bulk path went live (D076, D077), GDELT rows were missing from #314's
window and its 91-day trend window. Without them, the trend window would show volume rising at the
cutover, from the collection fix and not from the news. Backfilled rows also change the database
state behind a pack, so the backfill, its scrape and its labeling finish before #314's pack is
built.

**Decision.**
1. **Entry point.** `collect_news.py --source gdelt_gkg --backfill --start YYYY-MM-DD [--end]
   [--max-files N] [--dry-run] [--sample-files N]` runs `GkgCollector.backfill`: one
   `collection_runs` row with `run_mode='backfill'` (D075 §6).
2. **Range.** `[start, end)`: `start` is a UTC midnight; `end` defaults to the oldest live
   `gkg_files` row's stamp. Refused before any run starts (`BackfillRefused`, exit 1): no live row
   and no `--end`; an `--end` after today (UTC) or after the oldest live row; a start not before
   the end; a range over `BACKFILL_MAX_DAYS` (120); a start more than `BACKFILL_REACH_DAYS` (180)
   before now. 180 days is the refusal bound, inside what the backfill's tail read reaches:
   `BACKFILL_TAIL_MAX_BYTES` (8 MiB) covers about 260 days at GDELT's line lengths
   (`tests/test_gkg_feed.py::test_the_backfill_tail_covers_the_backfill_reach` checks the reach
   and a day fit). `GkgFeed.since` takes `max_bytes` and `start_bytes`; a live run's defaults are
   unchanged. `--scrape-limit` is refused with `--backfill`, which does not scrape.
3. **Disjoint from the live window by construction.** A live run reads stamps after the slot before
   its oldest live row and retries only live `failed` rows (D076 amendment §2); the backfill ends
   at the oldest live row (exclusive), or, with none, at an `--end` no later than today's midnight,
   which a first live run's newest listed file is not before once GDELT has listed the day's first
   file. It plans by set difference (`plan_backfill`: listed stamps in the range with no
   `gkg_files` row) and retries only backfill `failed` rows (a quarter of `--max-files`, at least
   one, when given). D076 amendment §3's residual (a live run waiting on a backfill's stamp) no
   longer arises in practice. Any row, live or backfill, is otherwise left. Files are read through
   the live path's claim, read and save (one transaction per file, a savepoint per article), with
   the run mode a parameter; a row keeps the mode it was first claimed under.
4. **Lock.** A backfill takes `BACKFILL_LOCK_KEY`, never the live lock: two backfills never
   interleave, and a long backfill never stops the live path. A second backfill records a run error
   and reads nothing.
5. **No live-only checks.** No stale-feed or catch-up-ceiling error. A circuit breaker ends reading
   after `BACKFILL_FAILURE_STREAK` (10) failed files in a row (a network drop); the rows stay
   `failed` and are retried by later invocations (all at once without `--max-files`, a quarter of
   `--max-files`, at least one, at a time with it). Resuming is re-invoking: resolved files drop
   out of the plan.
6. **Day judging.** A backfill judges only the days it touched that are now complete: every stamp
   of the day it knows of (listed in its range, or with a row there) has a row that is not
   `failed`. Counting listed stamps, not 96 slots, keeps a day GDELT skipped a slot of judgeable;
   judging only touched days keeps a later chunk from repeating an earlier one's errors. A complete
   day whose processed files returned no brand-matched article is a run error (exit 2). The day of
   an end that is not a UTC midnight (by default, the oldest live row's) is never judged by the
   backfill, which reads only its part before the end; the live run does not judge it either,
   since the backfill completed it. Residual: that one day is missing from the zero-match check.
   A live run's `days_to_judge` is unchanged and does not judge a day the backfill completed
   (backfill rows count before and after its run alike); a live run that completes such a day by
   retrying a live `failed` row after it could still judge it, which is rare and correct.
7. **Dry run.** Takes no lock and writes no row. Reports files listed, already resolved, to read,
   retries and bytes; reads `--sample-files` (96) files spread over the planned files (with
   `--max-files`, that chunk) and reports the measured seconds per file and the read time
   extrapolated from it; reports candidates as an estimate from the sample, likely high (a dry read
   dedups only within its sample, not against stored rows), with a slow-case scrape time
   (`SCRAPE_DELAY_SECONDS` plus the scraper's 30 s request timeout per article; not a bound, since
   the timeout is per connect and per read and the scraper's library makes further requests) and a
   typical one (4 s, assumed, not measured).
8. **No inline scrape.** A backfill does not scrape. Its closing summary prints the exact
   pending-scrape count with its typical and slow-case scrape times; the owner scrapes with
   `--scrape-only --scrape-limit <that count>`. The breaker's error names the planned files not read
   and those beyond this invocation's `--max-files`, and how the failed files are retried (§5).
9. **Both pending queues are stacks** (owner: the most recent articles matter most to a reader).
   `database.newest_published_first` orders `get_articles_pending_scrape` and
   `get_articles_pending_labeling`: `published_at DESC NULLS LAST, created_at DESC NULLS LAST, id`.
   Each column is compared only with itself, so no time-zone conversion happens and the order is
   the same in any session time zone, whether `created_at` is stored with a time zone (the model)
   or without (production's older DDL; the drift is its own issue). The hourly cron's scrape limit
   takes live rows before backfilled ones, and a `daily_labeling` run labels the newest rows first.
   Within a labeling batch, title dedup keeps the earliest published copy: `_deduplicate_by_title`
   chooses survivors over a copy of the batch sorted oldest first (undated last, then id) and
   returns both lists in the batch's own newest-first order, so the original report survives, not
   a later repost, and the run still labels newest first. Amends D076 §8.
   - **Residuals:** a NewsData row with an old `pubDate` sorts among backfilled rows; a row with no
     `published_at` is treated as the oldest (after every dated row); when more rows are pending
     than a run takes, the oldest wait (no starvation of new rows, by design).
10. **Labeling: no `--max-cost` in code; the article count is the bound.** `daily_labeling` must not
    take the backlog (its subprocess is killed at 1800 s; the FP pre-filter's one batch call has a
    30 s timeout; pending rows are not claimed, so an overlapping manual run double-labels). The
    owner removes the agent labeling cron, computes the worst case (labelable count ×
    `worst_case_call_cost_usd`), loops `label_articles.py --batch-size 250` (unattended when the
    worst case fits the remaining credit, attended otherwise, reading
    `labeling_runs.estimated_cost_usd` between batches), and reinstalls the cron before the next
    06:30 run that must label the live window. If credit runs out mid-batch, that batch's
    remaining calls become `failed` rows, recoverable through `backfill_relabel.py`'s `failed` arm.
11. **#394 stays open until the labeling is done** (owner): its PR says `Part of #394`, and the
    loop's row parks until the owner reports the backfill scraped and labeled, so #314 stays
    blocked.

**Consequences and notes.**
- No migration: a file's run mode is in `gkg_files`, and the queues separate live from backfilled
  rows by published date.
- Pre-cutover weeks still differ from later ones: old URLs fail scraping more often, and those weeks
  hold DOC-API rows the GKG files did not match.
- `scorecard_snapshots` and `rank_movement` are not recomputed; view 4 does not read them.
- The week's drift check includes the backfill's FP predictions (report-only, D025), and the feed
  export grows by the backfill's labeled rows (check the first export for Jekyll YAML and control
  characters).
- A manual backfill has no wall clock (D077 §1 covers the cron); the owner wraps unattended reads
  and scrapes in `timeout --kill-after=60 <N>h`.
- Anything older than the trend window, and a full-history backfill reading `masterfilelist.txt`
  whole, are out of scope.

## D080: Pack Schema 1.3 Counts the Skips Outside the Judged Count by Reason, and the Funnel Refuses the Classes Its Caption Does Not Describe (#420)

**Status:** Accepted (owner, 2026-12-27, at #420's plan gate: fork B; architect review
2026-12-27, #420 issuecomment-8115412584, approve with changes)

**Context.** The funnel caption calls the articles between its first two counts "not about the
brands, could not be read, or repeated another article's headline" (D065, amended #386).
`skipped` articles outside `esg_share.judged_articles` (no sportswear `brand_judgments` row, D052
§2) fall in that remainder, and before this decision the pack did not say why they were skipped,
so the caption could misdescribe them: a reply with no verdict, a brand left unjudged, an
unattributed skip, or a skip judged sportswear with no row. `funnel.skipped` (judged / unjudged /
unattributed, by stored reason) is a different measure and cannot answer it. The change is cheap
only before #314 commits the first pack, which the committed-post checks then read for good.

**Decision.**
1. **Schema 1.3** adds `funnel.skips_outside_judged` (`pack.SCHEMA_1_3_FUNNEL_KEYS`): the window's
   `skipped` articles outside `pack.sportswear_judged_ids` (the one helper the ESG share, the funnel
   and the weekly chart's judged count share), counted by class, every class present. No earlier
   field changes; `funnel.note` is unchanged. The window's funnel only: trend tables and the weekly
   chart are out of scope (owner, 2026-12-23).
2. **Classes, assigned by who judged the skip first** (`derive_label_source`), so each skip is in
   exactly one: `HUMAN` → `human_ruled`; `LLM` or `PRE_CLASSIFIER` → `llm_judged_without_row`;
   `UNATTRIBUTED` → `unattributed`; `UNJUDGED` by stored reason (`pack.UNJUDGED_SKIP_CLASSES`):
   "Insufficient content" → `insufficient_content`, "No brands mentioned" → `no_brands_mentioned`,
   "No ESG content found" and "No sportswear brand ESG content" → `no_verdict`, "Some brands not
   judged; the rest not sportswear" → `brand_unjudged`. The unjudged map must cover
   `UNJUDGED_SKIP_REASONS` exactly (checked at import); a reason with no class raises at build.
   Class names are never renamed: a later schema adds classes.
3. **Refusal, not naming.** `charts.funnel_values`, which the funnel chart, the view-4 methods
   footer and the OG card read, refuses a 1.3 pack holding a nonzero class outside
   `charts.FUNNEL_DESCRIBED_SKIPS` (`insufficient_content`: could not be read;
   `no_brands_mentioned`: not about the brands), naming each class and count; a `human_ruled`
   refusal names #426. On a 1.3 pack the section must hold exactly 1.3's classes
   (`charts.SKIP_CLASSES_BY_SCHEMA`, pinned per schema so a later class never fails a committed 1.3
   post) and add up to `by_status.skipped` less the judged skips. A pack before 1.3, which does not
   split them, is refused when that difference is above 0 (rebuild it); a schema the funnel does
   not know is refused. Naming the classes in the caption was rejected: it makes the reader-facing
   caption and footer vary and puts pipeline terms in front of readers.
4. **No prompt view sends it** (owner): views 1-3 drop the section (`changes.prompt_view`); view 4
   sends no funnel. `changes.READABLE_SCHEMA_VERSIONS` and `VIEW_4_SCHEMA_VERSIONS` read 1.3.
5. **Shown at the go/no-go.** `build_digest_pack.py`'s summary prints the section and any
   `funnel_values` refusal, since a view-4 draft computes no footer and the refusal would
   otherwise first appear at `render`, after the paid draft.
   *(Amended 2026-12-27, #420, owner on the architect's scope ruling at code review round 1: the
   summary line alone had nothing in the procedure acting on it. `draft_digest.py` now writes every
   view's methods footer before any call, dry run and `--from-draft` included, and refuses (exit 1)
   a pack whose footer cannot be written; for view 4 that is the footer `render` would write from
   the same pack, which the raw draft does not hold. Views 1-3's footer does not call
   `charts.funnel_values` (it reads only `funnel.collected`), so they gain no funnel refusal. The
   `sustainability-review` skill's step 3 treats a `REFUSED:` summary line as a no-go.)*

**Consequences.** A pack whose window holds an undescribed skip is refused until the article is
relabeled or ruled and the pack rebuilt. `fix_label.py update --manual` writes no `brand_judgments`
row, so a labeled article ruled `skipped` keeps its sportswear row and stays judged; only a ruling
that makes an article with no sportswear row a sportswear skip yields `human_ruled`. Counting a
human sportswear ruling as judged is a D052 §2 amendment across the window, trend, weekly and
per-brand shares (#426); writing a `brand_judgments` row from `fix_label` was rejected (that table is
the LLM reply's per-brand record, D038, and a relabel would erase a human row). Drafts built before
1.3 must be rebuilt.

## D081: The Series Method: Pack-Backed and Source-Backed Claims, and the Launch Post Is the Method's One Statement (#437)

**Status:** Accepted (owner, 2026-12-30: D3 on #437; owner, 2027-01-01: D4 = option 2 and the
revision form (B), at #437's plan gate; architect proposal on #437 2026-12-30 and review
2027-01-01, issuecomment-8277112626, approve with changes)

**Context.** The launch post described the method before the first issue: the model writes the
headline, the owner writes the note, and every figure other than the pipeline's is "copied as the
article's text in the pack gives it". The first issue (#314, PR #435) was made differently:
Claude Code drafted the title and the owner's note for the owner and made the brand-section edits
the owner asked for, and the owner checked, and added, details from the full linked articles,
which the pack does not hold. The issue disclosed this in its note; `posts/README.md`'s
`claims_verified` definition already covers the cited article. The method had no decision record.

**Decision.**
1. **Two tiers of claim.** *Pack-backed* claims (counts, charts, tags, quotes) come from the pack
   and can be re-derived from the repository; code checks the code-written ones and the quotes (the
   OG card's figures are the owner's to check until #349 lands), and the owner checks any other pack figure the prose states.
   *Source-backed* details (a figure, a date or another fact) come from the full text of an article the sentence cites. They **cannot be
   re-derived from the repository and no script checks them**: the full text is in the database,
   is not committed and may not be redistributed. The owner checks each against its article and
   attests it under `claims_verified`; a reader re-checks it by following the citation. D052 is
   unchanged: the series' own statistics (funnel, tallies, charts, card, footer) stay pack-only and
   code-generated. The digest prompt's rule to write only from its input (v0.3.1: "Write only from
   <issue>.") binds the model, not the owner (D3).
2. **Limits on source-backed details.** In a brand section: from an article the paragraph cites,
   one labeled for that section's brand. In the owner's note: from an article the sentence cites,
   one labeled for the brand the sentence credits. In both, the detail elaborates an item the pack
   holds, never adds a story or brand the pack does not label, and never makes the prose disagree
   with the tags and charts; it follows D056's brand rule (the passage is about this company, confirmed by
   the owner); and it follows #439's dating rule (owner ruling D5): a relative time phrase in the
   article is neither copied nor converted to a date.
3. **Quotes stay verbatim from pack excerpts only** (D056 unchanged): a quote from the full text
   cannot be re-checked in CI. Reconsider only if #438 grows a quote mode.
4. **Checks.** `COPY` against the full text is #438's (pre-merge only, since it reads the
   database). Until it
   lands, the post PR runs #438's first-version scan (from a scratch path, not committed, with
   `DATABASE_URL`, 8-word runs as `COPY`, D070) on the post after the humanizer commit and records
   its result in the PR. The step-6b reader's full-text block is #439 item 4; until then, an
   untraced 6b finding the owner traces to the cited article, and that meets §2's limits, moves to
   the source-backed list, and the rest are fixed or dropped.
5. **Recording.** The post PR description and the skill's step-7 report list each source-backed
   sentence with its citation key, with no article passages.
6. **A misleading pack item.** The prose may correct a detail from the full text in this issue,
   with the correction recorded in the PR, but never so that it disagrees with the item's tags and
   charts: a category or sentiment the owner finds wrong is a label question for #441, and until
   #441 rules, the owner decides the case and the PR records the ruling. A published post's pack is
   never rebuilt (its `digest_pack_sha256` names the committed pack, D055), so its statistics, tags
   and charts stand; a label ruling made after publishing changes later packs only, and whether the
   published post then gets a note is #375's policy once ruled.
7. **Drafting.** The digest prompt proposes a headline and writes the brand sections. Claude Code,
   directed by the owner, drafts the title and the owner's note and makes the brand-section edits
   the owner asks for. The owner chooses and edits all of them.
8. **Disclosure (D4 = option 2).** The launch post states the method. An issue's note says how the
   issue was made only when it departs from that method (did not follow a step of it as stated on
   the issue's date). Issue 1's "A note on how this issue was made" paragraph stays as published;
   issue 2 on leaves it out unless the issue departs. A fixed methods-footer sentence (the
   architect's proposal point 7) is not adopted; it may be reconsidered with #436.
9. **Revisions, launch post only.** The launch post is a living method page: its text states the
   current method, and a `## Revisions` section at its end, before the closing rule, holds one dated
   line per change, oldest first; nothing at the top (owner, form (B)). This replaces the three
   dated Update notes at its top and amends the D077 amendment's "its dated Update note names the
   switch" (that entry is now the 2026-12-26 revision line). A digest issue is a dated report: its
   notes go at the top (`LAYOUT` forbids text after the footer) and are never moved or removed
   (owner, at #437's plan gate). Whether a change to a published issue
   gets an Update or a Correction is #375's to rule (its 2026-12-30 recommendation is not yet a
   ruling).

**Consequences.** The launch post's steps 6 and 7, "How to check an issue" and the AI-use paragraph
state this method; the `sustainability-review` skill's steps 6 and 7 carry §2, §4 and §5;
`AI-DISCLOSURE.md` points to the launch post for how a post is drafted. #438 and #439 item 4 replace
§4's interim measures when they land.

## D082: run_audit Judges Each Collection Source From Its Live Runs, With Terminal Runs Defined and Running Rows Never Counted (#396, for #388)

**Status:** Accepted (owner, 2027-01-02, at #396's plan gate; architect review 2027-01-02,
#396 issuecomment-8303839019, approve with changes)

**Context.** A run's exit code misses a slow decline: a source can fail a growing share of its calls
while each run still has some successful ones (#387, #388). The collection crons are not
agent workflows, so `run_audit`'s liveness and failure-streak checks, which read the run archive,
never see them. D075 gave `collection_runs` per-source fetch metrics for this check and stated, in
its Consequences, how #396 would read them. D077 §2 left the rule for stale `running` rows to #396.

**Decision.**
1. **Host: two steps in `run_audit`** (`check_source_health`, `send_source_health_alerts`), after
   the failure-streak steps. Not a new `source_health` workflow on its own cron (a cron entry and up
   to a day's latency for one check), and not a `daily_labeling` step (collection failures would
   become labeling failure streaks). The rules live in `src/agent/source_health.py`, pure, reading
   plain records; the step supplies them from one query.
2. **The auditor reads a second source.** D014.1's "two checks over one data source" now holds for
   the archive checks only. `run_audit` depends on the database, so a database outage fails its
   run. The archive checks run and alert first, because they come first in the step order; since
   `StepFailure` does not halt the step loop, the check-failure alert, the report and the gate still
   run after the source check fails. A malformed database URL is different: `workflows/__init__`
   imports the database module through `daily_labeling`, so it stops every agent workflow at import
   (the shape of #211 and #260, out of scope here).
3. **Three conditions per watched source, over live runs** (`run_mode = 'live'`):
   `failure_rate` (failed over attempted fetches across a span, above a maximum; not judged below a
   minimum fetch count), `no_yield` (no terminal run that saved a new article in a window, which
   includes no terminal run at all; always judged) and `low_yield` (new articles per successful
   fetch in the current 24 h window below a ratio times the median of the earlier windows).
4. **A terminal run is any status but `running`.** A run whose every call failed is stored
   `partial`, so reading "terminal" as `success` would leave out the runs that carry the failures.
5. **Amends D075's Consequences bullet for #396, in four clauses:**
   - (a) A stale `running` row is never counted as a run (D075: counted as a failed run). It is
     inferred stopped, not known to be (D077 §2), and it has no counts. Its count is reported in the
     observed values. A source whose every run is killed reaches `no_yield` with no terminal run. No
     migration, and no cron-or-person marker (deferred by #393). Accepted residual: runs killed
     part of the time while the rest still yield raise no alert.
   - (b) A `failed` run counts only through its fetch counts (D075: a failure whatever its counts
     say). `no_yield` backstops a source whose runs raise before saving; a run that raises after
     saving did yield. Observed values report run counts by status.
   - (c) Yield is per fetch, as D075 said; this fixes it as new articles (`articles_fetched`) per
     successful fetch, summed within each window, so hours the host was off do not read as a drop.
     NewsData's `articles_returned` counts the results each page returned, before filters and
     dedup, so it does not measure new articles.
   - (d) A NULL source is left out by the source filter (D075: treated as unknown); none can be
     written after migration 010, since `create_collection_run` requires one.
   D075's other #396 clauses stand: the scrape columns are not read as source health, and the
   source list drops `gdelt`.
6. **Windows.** Disjoint 24 h windows anchored at the time of the check: the current one is the
   last 24 h, the baseline the `baseline_days` windows before it. A baseline window with no
   successful fetch is excluded from the median and from the history floor (half the windows).
   `low_yield` is not judged when the current window has no successful fetch (`no_yield` and
   `failure_rate` own that case), below the floor, or on a zero median. A trailing median catches a
   step drop, not a slow drift: a drop that outlasts about half the baseline becomes the median. A
   slow decline is `failure_rate`'s to catch.
7. **Not judged is not `unknown`.** A condition without the data to judge it is recorded in the
   source's `not_judged` with its reason, shown in the report, and does not change the verdict.
   That is safe only because `no_yield` has no floor, so a `healthy` verdict always rests on
   positive evidence (`tests/test_agent_source_health.py::test_no_yield_is_judged_on_a_history_too_thin_for_the_others`
   pins it). `unknown` is kept for a check that could not run: the database could not be reached
   or queried, a setting would not parse (including one too large to look back over), the source
   lists are unusable, or a row could not be judged. Then every watched source is `unknown`, a check-failure alert is sent, and the terminal
   gate fails the run.
8. **Degraded alerts and completes, every window.** A degraded source is a real detection (D012):
   `send_source_health_notification` names the source, each condition and its observed values, and
   the run completes. It repeats every audit window while the condition lasts, with no high-water
   mark (the `send_stale_alerts` precedent); the auditor's read-back of its own archive is unchanged.
9. **Separate subjects.** Source verdicts are `source_health_<source>` subjects under their own
   `SOURCES_KEY`, with their own `source_health_summary`. `AUDITED_KEY` and `audit_summary` (the
   typed shape #77/#78/#79 bind to) stay workflows only, so a degraded source is never reported as
   a stalled workflow; `audit_summary.all_checked_healthy` goes false when a source is degraded,
   unknown or unchecked. The terminal gate reads both subject lists. The step does not stop on the
   liveness config error or an unreadable archive: it reads neither.
10. **Never `error_message`.** The query selects counts only. An older row's message can quote a
    request URL, and before #402 NewsData's key traveled in the URL (#400). What the check does not
    read, no alert or archived context can carry.
11. **Governance.** `source_health_sources` (watched) and `source_health_retired` (with a reason
    each) are code-only, like the cadence dicts;
    `tests/test_agent_source_health.py::test_every_run_source_is_watched_or_retired_with_a_reason`
    requires them to cover `SOURCE_UNITS` exactly, so a new source with no health check breaks CI. The five thresholds are environment
    settings (`AGENT_SOURCE_HEALTH_SPAN_HOURS` 72, `AGENT_SOURCE_MAX_FAILURE_RATE` 0.25,
    `AGENT_SOURCE_NO_YIELD_HOURS` 24, `AGENT_SOURCE_YIELD_RATIO` 0.25, `AGENT_SOURCE_BASELINE_DAYS`
    14), held raw and parsed at the point of use, refused and never clamped out of range; the
    minimum fetch count and the history floor are code constants. #410 keeps measuring the bulk
    path in operation.
12. **Accepted residual: cross-source dedupe.** A NewsData article GDELT saved first counts as a
    NewsData duplicate, so a shift in that split can read as NewsData's yield falling.
13. **#80 stays open.** A single run that filters every article is still not distinguishable by
    exit code, and the backup half is #80's; the comment on #80 offers to amend its collection
    criterion to this span-level check.

**Consequences.** Tests replace `run_audit._read_source_runs` for every test, unconditionally,
with a reader that raises (`tests/conftest.py::_refuse_real_source_runs`), so no test reaches a real database through the workflow; the query is
tested against the test database through `query_source_runs`.
