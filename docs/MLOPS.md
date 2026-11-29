# MLOps: Experiment Tracking & Monitoring

This document provides detailed information about the optional MLOps features for experiment tracking and production monitoring.

> **Quick Start:** For a high-level overview, see the [main README](../README.md#mlops).

## Overview

The project includes optional MLOps features that use **graceful degradation** - they work when disabled with no code changes required.

## MLflow Experiment Tracking

Track training experiments with hyperparameters, metrics, and model artifacts.

### Enable MLflow

```bash
# In .env
MLFLOW_ENABLED=true
MLFLOW_TRACKING_URI=sqlite:///mlruns.db  # Local SQLite tracking
# Or use a remote server:
# MLFLOW_TRACKING_URI=http://mlflow-server:5000
```

### Training with MLflow

```bash
# Train with automatic MLflow logging
uv run python scripts/train.py --classifier fp --verbose

# View experiments in MLflow UI
uv run mlflow ui --backend-store-uri sqlite:///mlruns.db
# Open http://localhost:5000
```

### What Gets Logged

- Training parameters (model type, hyperparameters, target recall)
- Metrics (test F2, recall, precision, threshold)
- Artifacts (pipeline, config JSON)
- Run metadata (timestamp, classifier type)

### Programmatic Usage

```python
from src.mlops import ExperimentTracker

tracker = ExperimentTracker("fp")
with tracker.start_run(run_name="fp-v1.2.0"):
    # Your training code...
    tracker.log_params({"n_estimators": 200, "max_depth": 20})
    tracker.log_metrics({"test_f2": 0.974, "test_recall": 0.988})
    tracker.log_artifact("models/fp_classifier_pipeline.joblib")
```

## Evidently AI Drift Monitoring

Detect prediction drift and data quality issues in production.

### Enable Evidently

```bash
# In .env
EVIDENTLY_ENABLED=true
DRIFT_THRESHOLD=0.1  # Alert if drift score > 10%
```

### Running Drift Monitoring

```bash
# Production drift check from database (recommended)
uv run python scripts/monitor_drift.py --classifier fp --from-db

# Extended analysis with HTML report
uv run python scripts/monitor_drift.py --classifier fp --from-db --days 30 --html-report

# Create reference dataset from production data: the 30 days ending where the
# default comparison window starts, so it does not contain that window
uv run python scripts/monitor_drift.py --classifier fp --from-db --create-reference --days 30

# Or pin the window's end explicitly (exclusive, 00:00 UTC) for a reproducible baseline
uv run python scripts/monitor_drift.py --classifier fp --from-db --create-reference --days 90 --reference-end-date 2026-09-01

# Check reference dataset stats
uv run python scripts/monitor_drift.py --classifier fp --reference-stats

# Legacy: from local log files (for local API testing)
uv run python scripts/monitor_drift.py --classifier fp --logs-dir logs/predictions
```

### Data Sources

- `--from-db`: Load predictions from `classifier_predictions` database table (recommended for production)
- `--logs-dir`: Load from local JSONL log files (for local API development)

### Exit-code contract

`monitor_drift.py` distinguishes three outcomes (`src/mlops/exit_codes.py`). The agent workflow
reads the exit code, never the report text.

| Code | Meaning | Retried? |
|------|---------|----------|
| `0` | The check ran; no drift | n/a |
| `1` | The check ran; **drift detected** -- a result, not an error | No: re-running returns the same answer |
| `2` | **Indeterminate** -- no verdict was produced (the analysis raised, or there was nothing to compare) | Yes: the cause may be transient |

Exit 2 never reads as healthy. Before this contract (issue #71) exit 1 meant both "drift detected"
and "the analysis raised", so a failed check was indistinguishable from a clean one and the drift
safety net reported "all classifiers healthy" on 219 of the 223 runs that failed (out of 232).

Errors go to **stderr**, with a traceback; the agent runner logs the tail of that stream.

### Monitor Output

```
============================================================
DRIFT MONITORING REPORT - FP
============================================================

Timestamp: 2025-12-29 10:30:45
Drift Detected: NO
Drift Score: 0.0000 (threshold: 0.1000)

HTML Report: reports/monitoring/fp/drift_report_20251229_103045.html

============================================================
✅ Status: Healthy - no significant drift detected
--- drift summary (machine-readable) ---
{"classifier": "fp", "exit_code": 0, "indeterminate": false, "drift_detected": false, "drift_score": 0.0, "threshold": 0.1, "error": null, "reference_window": {...}, "reference_observed": {...}, "reference_overlaps_current": false, "columns_assessed": [...], "columns_skipped": {}, "columns_missing_from_reference": [], "metrics_unreadable": [], "columns_checked": [...]}
```

The last line is a single-line JSON summary the `drift_monitoring` workflow consumes via
`ScriptResult.parsed_output`. A run whose exit code claims a verdict but whose summary is absent,
incomplete, or inconsistent with the exit code is treated as `unknown` rather than trusted.

The summary also names what the check assessed (issue #104): `columns_assessed`, `columns_skipped`,
`columns_missing_from_reference`, `metrics_unreadable`, and `columns_checked` (the columns offered
for comparison on the Evidently path, before its per-column input checks). Every summary carries every key; a run that fails before printing a
summary has none. An empty list or object means that measurement ran and found nothing. `null` means
it did not run on the path taken, or was not recorded. For example, a run with no reference or too
few rows never reaches per-column assessment, so its `columns_assessed` and `columns_skipped` are
`null`. An Evidently run with no column in common also has `columns_assessed` of `null`, but it
checks brand columns against the reference first, so its `columns_skipped` records any the
reference lacks (`{}` when there are none; #105). `metrics_unreadable` is `null` wherever no
Evidently metric snapshot was produced, and `columns_missing_from_reference` is `null` when there is
no reference to compare against. The agent workflow copies these fields into its context, report and
run archive. The fields are a record: the workflow neither requires them nor rejects a summary over them. What partial coverage
means for the verdict is decided upstream of them, in the check itself (#105, D023): an offered
**core** column that was not assessed makes the result indeterminate (exit 2) on both paths. A
`brand_*` shortfall is recorded and does not change the verdict. When no brand column was assessed
`brand_drift_score` stays `0.0`, and `brand_assessed_count` of `0` is what says nothing was measured.

### Keeping the reference dataset current

A reference written against an older schema is the failure that started #71: `novelty_score` was
added to `classifier_predictions` after `fp_reference.parquet` was written, and the mismatch raised
`KeyError` from 2026-01-25 (when the column was added) until 2026-09-06, the last run before the
fix. The failure logs are empty -- that is defect 2 of #71 -- so the attribution is from the code
and the schema dates, not from a logged traceback. Two guards now exist, on **both** the Evidently
and the legacy code paths, and neither removes the need to regenerate:

- a **core** column (`probability`, `prediction`, `novelty_score`) present in the current data but
  missing from the reference is **logged as not assessed** and recorded in
  `details["columns_missing_from_reference"]`, which reaches the machine-readable summary and the
  agent's run archive, so a partial comparison is not reported as a whole one. `brand_*` columns are
  not tracked this way: they come and go with `TRACKED_BRANDS` and would bury the signal;
- a **core column offered and not assessed** returns `indeterminate`, i.e. exit 2 -- on both
  paths (#105, D023). That covers a reference sharing no core column, and also any core column
  that was present in both frames and came back unusable: too few values after the NaN drop, the
  same constant in both frames, a metric whose value cannot be read or is non-finite, or a column
  no recognised metric came back for (for example after an Evidently metric rename). Each is
  recorded in `details["columns_skipped"]` with its reason. `details["metrics_unreadable"]` is the
  narrower record: only the ones whose value could not be read. A core column **absent from the
  reference** is the exception. It is never offered, stays in `columns_missing_from_reference`,
  and does not make the result indeterminate: that loss is already logged and fixed by
  `--create-reference`, while #105 is about losses that were silent;
- a column that is **present but cannot be assessed** is recorded in
  `details["columns_skipped"]` with its own reason and left out of the score entirely.
  `details["columns_assessed"]` is the complementary record of what produced a reading. Counting
  an unassessable column as "not drifted" is the shape these two exist to prevent (#102). Both
  fields exist on both paths. Both now record a `brand_*` column absent from the reference as
  `not in reference`, and both apply the same input checks to core columns. Reasons for a skipped
  `brand_*` column still differ between the paths, so the two records are not like-for-like;
- **too few rows** is a floor with two scopes (`DRIFT_MIN_SAMPLE_SIZE`, default 30 — #94). Enough
  rows to compute a statistic is not enough for it to mean anything. A whole *frame* below the
  floor — the reference and the current window are checked independently — returns `indeterminate`
  rather than healthy. A single *column* below it, counted after its NaN are dropped, is skipped
  and recorded. For a `brand_*` column the check still returns a verdict from whatever else it
  could measure; for a core column the result is `indeterminate`, on both paths (#105);
- **no reference dataset at all** returns `indeterminate` as well. This used to split the current
  window in half and compare the halves -- two samples from one window, which agree by
  construction and so always read as "no drift". Use `--create-reference` to establish a
  baseline.

Regenerate after any change to a column the drift check reads: `CORE_DRIFT_COLUMNS`
(`src/mlops/monitoring.py`) from `classifier_predictions`, and the `brand_*` columns derived from
`articles.brands_mentioned` via `TRACKED_BRANDS`:

```bash
uv run python scripts/monitor_drift.py --classifier fp --from-db --create-reference --days 90
```

The reference window ends where the default comparison window (`DEFAULT_DRIFT_WINDOW_DAYS`,
`src/mlops/config.py`) starts, so a reference does not contain the default comparison window
(issue #97). A check run with a longer `--days` can still overlap it. `--exclude-recent-days N` or
`--reference-end-date YYYY-MM-DD` move the end, and `--create-reference` prints the resolved
window. The requested window is stored inside the parquet (`attrs["reference_window"]`). Every
drift report that loaded a reference carries `reference_window`, `reference_observed` and
`reference_overlaps_current`, both in its details and in the machine-readable summary. The agent
workflow copies them into its context, report and run archive. An overlap is recorded, and it does
not change the verdict. A reference built before this was recorded reports
`reference_window: null`, never a window inferred from its data.

The EP check stays skipped while `AGENT_EP_DRIFT_ENABLED=false`, but the skip counts `ep`
predictions in the drift window first (issue #96). Below `DRIFT_MIN_SAMPLE_SIZE` it stays
`skipped`, and a nonzero count is named in the reason. At or above the floor the verdict is
`unknown` and the drift workflow fails, because EP is running unmonitored. A count that could not
be taken is `unknown` too; the count runs with a connect and a statement timeout, so a database
that stops answering fails the check instead of hanging it.

### Model version in `classifier_predictions`

`model_version` records the version of the artifact the classifier API **loaded**, not the
registry's production pointer (#115, D026). Every script that records a version in
`models/registry.json` (`register_model.py --update-registry`, `retrain.py` promotion,
`promote_model.py`) stamps `version` and `pipeline_sha256` into the artifact's
`<type>_classifier_config.json`. The API reports that version only when `pipeline_sha256` is present
and matches the joblib it loaded. `/model/info` returns it as `version`, with the loaded joblib's short
hash as `artifact_sha256`.

All three write through `write_version` in `src/deployment/registry.py`, which hashes the joblib once
and records that hash both in the version's registry entry, as `pipeline_sha256`, and in the config
stamp (#189, D033). It also records the config's `threshold` in the entry, and refuses a config
without a numeric one before anything is written (#141, D035). A version name already in the
registry is refused before anything is written: before files are copied into `models/`, before
training, and, for `register_model.py --update-registry`, before MLflow registration. A name that
is not canonical `vMAJOR.MINOR.PATCH` (no leading zeros, MAJOR
at least 1) is refused too. A new version
is numbered from the highest registered version, not from the pointer.
`promote_model.py --version <vX.Y.Z> --pointer-only` moves `production` to an existing version
without rewriting its entry or re-stamping the config. It refuses unless the entry records a
`pipeline_sha256`, the joblib in `models/` has that hash, the config is stamped with that version
and hash, and the config's `threshold` equals the entry's (D035). FP `v2.4.0`'s hash was recorded by
hand in #189, and its threshold at full precision in #141 (D035 §3); a move to a version with no
recorded hash is refused until that version is reconciled by its own hand edit, with its own byte
evidence and D-entry (D033).

A pointer move does not move `FP_SKIP_LLM_THRESHOLD`. Unset, the labeling pipeline skips below the
threshold the served model returns, so a promoted model brings its own once it is built and served;
set, the override applies
whatever model is served. After promoting an FP model, re-check any override set in the labeling
environment against the new model's threshold (D035 §6). No tool checks it.

The stamp is written to the working tree. An image picks it up only when it is built from a tree that
holds the stamped config: a local `docker compose build` reads the working tree, while `deploy.yml`
builds from the committed tree, so commit the stamped config with its joblib before deploying. Every
supported build (all but a local `SKIP_MODEL_GUARD=true` smoke test) runs the Dockerfile's build guard
(#172, D034), which refuses an artifact that is not the
pointer's registered, stamped bytes ([DEPLOYMENT.md](DEPLOYMENT.md#the-registry-pointer-decides-what-is-built)).

`pipeline_sha256` binds the version to the joblib only. The config's `threshold` is bound separately:
the build guard and pointer moves refuse a config whose `threshold` is not exactly the entry's
(D035). Other config fields are not covered. The MLflow run that `register_model.py` logs carries
the version as its `version`
tag, but the config file it logs is the one from before the stamp.

When no version can be reported, one of these is recorded instead. The constants live in
`src/deployment/versioning.py` (`NON_VERSION_SENTINELS` is the set):

| Value | Meaning | What to do |
|---|---|---|
| a registry version string (e.g. `v2.5.0`) | a registered artifact whose hash matched | nothing |
| `unversioned` | the loaded artifact has no version, or its config's `pipeline_sha256` is missing or does not match the loaded joblib | register the artifact, then rebuild the image from a tree holding the stamped config |
| `unreported` | the API answered, but its `/model/info` has no `version` field (the image predates it) | rebuild the image |
| `unavailable` | the model-info fetch failed (the client logs why), or the FP batch step failed — the API call, result handling, or saving the prediction; such a row is `action_taken='failed'` and its `error_message` says which | read the log or `error_message` |
| `disabled` | the FP classifier is turned off | configuration |
| `unknown` | legacy value from before #115; never written now | nothing |

When the FP API answered but reported no usable version (`unversioned`, `unreported`, or `unavailable`
from a failed model-info fetch), the labeling pipeline logs one WARNING for the batch. A batch whose
API call fails logs only its batch-failure WARNING; a failure after an unusable version was read
(result handling or the save) logs both; after a verified version, only the batch-failure WARNING. `disabled` rows are written without a warning. A missing version does not stop the pre-filter.

**What changes at merge.** The labeling pipeline runs from the tree, so the first labeling run after
merge records `unreported` for the currently deployed `fp-classifier-api` image (its `/model/info`
has no `version` field), and `unavailable` for a failed fetch or batch, where it used to record
`unknown`. #176 re-stamped the FP bytes served to the labeling pipeline as `v2.4.0`
and committed them with the pointer and
the stamped config, so an FP image rebuilt from the tree reports `v2.4.0`.

`model_version` is not a drift column (`CORE_DRIFT_COLUMNS` in `src/mlops/monitoring.py`), so a change
in the values it records does not require regenerating the drift reference.

### Served, registered and committed models

**Invariant: the registry pointer (`models/registry.json` → `<clf>.production`) decides which model is
built and deployed.** The artifact in `models/<clf>_classifier_*` must be the pointer's registered bytes,
and every image must be built from those bytes. The Dockerfile's build guard enforces it for every
supported build (#172, D034): `docker build`, `docker compose build`, `deploy.yml` and
`scripts/deploy_cloudrun.sh` all fail unless the packaged joblib's sha256 equals the pointer entry's
`pipeline_sha256` and the config is stamped with the pointer and that hash
([DEPLOYMENT.md](DEPLOYMENT.md#the-registry-pointer-decides-what-is-built)). For FP, #176 reconciled the
pointer with the committed artifact (`v2.4.0`, the bytes the labeling pipeline is served), and
`tests/test_committed_model_registry.py` runs the guard on the committed tree in CI.

**Training data of the production model.** `data/fp_training_data.jsonl` is the file the fp notebooks,
`train.py` and `ablation_study.py` read, so it holds the latest export, not necessarily what the
production model was trained on. The registry's `trained_on` names that path for every version, so
it does not identify the bytes. v2.4.0's training data is kept beside it as
`data/fp_training_data_v2_4_0_ref.jsonl` (1,634 records, sha256 `5cc6ca8d6c74…`), copied from
`51edccb`, the last commit of the file before v2.4.0 was created (2026-01-16T02:15Z; the registry
notes say 1,634 samples). It predates `label_source` and the #154 exclusions. On 2026-11-26 the
fixed path was overwritten with #154 PR2's export (4,933 records); the export it replaced (2,318
records, `55c3b87`) trained no registered model and stays in git history. On 2026-11-28 it was
exported again (4,951 records) after the keyword-sweep rulings and the Puma gate holdouts below.

**#154 PR2's retrain was not promoted (2026-11-28).** fp1–fp3 were re-run on the 4,951-record export.
The candidate (RandomForest, TF-IDF + LSA 120 + NER + proximity + brands) scored test F2 0.971, recall
0.989, precision 0.906, and at its 99%-recall threshold (0.4925) recall 0.990 and precision 0.905. It
passes #154's Puma gate (the synthetic fixture 0.461, the three held-out articles 0.217–0.426); the first
run, before the rulings and holdouts, failed it. It is not promoted: it is no better than v2.4.0, whose
test precision (0.977) was measured on data that still held the classifier-only negatives, so the two
are not comparable, and its tuned settings differ from the first run's only within noise. The notebooks
in git hold its outputs; `models/` keeps v2.4.0's bytes.

**The FP classifier's precision ceiling (#295, D048).** At 99% recall, about 1 in 10 articles the
classifier passes to the LLM is not sportswear. #295 found why, and the owner decided not to pursue
it further:

| Finding | Evidence |
|---|---|
| False positives sit where the label depends on the brand's role: finance pieces, incidental mentions, sale listings | 75 test false positives: ~26 finance, ~25 incidental mention, ~16 sale or deal, ~8 another entity. Error rate by content type: `retail_only` 40%, `mention_only` 32%, `other_entity` 12% |
| Confidently wrong, not marginal | Median false positive 0.725 against a 0.4925 threshold |
| More data helps about 1 point per doubling | Precision at 99% recall: 0.880, 0.888, 0.897, 0.899 at 990, 1,980, 2,970, 3,960 rows |
| Length and brand-mention features do not move the operating point | Precision at 99% recall unchanged; PR-AUC 0.980 → 0.986 |
| Seed noise is about 1 point | 0.893–0.905 across three RandomForest seeds at 3,960 rows |

The LLM downstream filters what the classifier passes, so the cost is an LLM call per false
positive. A future FP model is promoted only if it holds 99% recall with precision several points
above 0.905, as a mean over several seeds or splits on the same export and split (D048). fp2's grid
search refits its best model on train+val, so the served model sees 3,960 rows, not the train split's
2,970; a learning curve or comparison has to train on the same rows.

**EP has no production version while it is on hold** (#180, D029). v1.0.0's registered bytes are not
recoverable (#175), so `ep.production` is `null`. The v1.0.0 record and its metrics stay in
`models/registry.json` as the reference for a retrained EP. The unpromoted SVM that was committed as
`models/ep_*` (from `2a14794`) is deleted and can be recovered from that commit. With no EP artifact in
the tree:

- `deploy.yml`'s `deploy-ep` job fails at its image build, where the build guard refuses EP by name.
  A dispatch with `classifier=all`, the default, still deploys FP, because `deploy-fp` does not depend
  on `deploy-ep`.
- `scripts/deploy_cloudrun.sh ep` and `all` fail at the EP image build for the same reason, whatever
  `models/ep_*` files the working tree holds. `all` deploys FP first.
- `ep-classifier-api` is behind the compose `ep` profile, so `docker compose up` does not build it.
- `tests/test_committed_model_registry.py` pins the retired EP entry and checks that git tracks no
  `models/ep_*` file.

The build guard refuses a classifier whose pointer is `null` before it looks at any file, so EP
artifacts written to `models/` (by the ep3 notebook, say) never make EP buildable by a supported build
(#172). Which rule
the promotion paths use for a classifier with no production version is #191's.

The served, registered and committed models are three separate things and can differ. Which ones
differ today, with evidence, is recorded on #175. The steps where they can come apart are listed
below, each with a fix (or none) and an owner (an issue, `deferred`, or `rejected`). The owners follow
the 2026-10-08 split of #172 into #189, #172, #190 and #191 (D033, D034); a fix owned by an open issue
is a proposal until that issue settles it:

| Divergence point | Where | Fix | Owner |
|---|---|---|---|
| Candidates and production share `models/<clf>_classifier_*`. The fp3/ep3 deployment cells and `train.py` (default `--output-dir models`) overwrite it unstamped, and never write `models/registry.json` | `src/fp3_nb/deployment.py`, `src/ep3_nb/deployment.py`, `scripts/train.py` | the build guard refuses bytes that are not the pointer's registered bytes | #172 (done) |
| `register_model.py --update-registry` stamps the shared config even without `--set-production`; `promote_model.py` stamps it even without `--production` | `scripts/register_model.py`, `scripts/promote_model.py` | the build guard refuses a config whose stamp does not name the pointer (D027 §2) | #172 (done) |
| `retrain.py` promotion moves the pointer and dispatches `deploy.yml` with no commit or push, so CI builds whatever `main` holds | `scripts/retrain.py` | fail a deploy whose served version differs from the pointer, which makes a dispatch-time check unnecessary (D034) | #190 |
| `deploy.yml` skips deploying on a patch bump: the pointer moves, the served image does not | `.github/workflows/deploy.yml` | remove the skip for model changes | #191 |
| `retrain.py` skips triggering a deploy on a patch bump, with the same effect | `scripts/retrain.py` | remove the skip for model changes | #191 |
| The `model_training` promote step registers without `--set-production`, so the pointer never moves | `src/agent/workflows/model_training.py` | pass `--set-production` (failure handling stays #79) | #191 |
| `trigger_deployment` reads a `version` key the registry does not have, so every workflow deploy is tagged `unknown` | `src/agent/workflows/model_training.py` | pass the pointer | #191 |
| Local `docker compose build` and `scripts/deploy_cloudrun.sh` build from the working tree, so they can serve unregistered bytes | `docker-compose.yml`, `scripts/deploy_cloudrun.sh` | the build guard runs in the Dockerfile's builder stage, which both use | #172 (done) |
| A locally registered but uncommitted pointer and artifact agree with each other, so a working-tree build passes the guard. The local compose container is the labeling pipeline's serving path | `docker-compose.yml`, `scripts/deploy_cloudrun.sh`, `models/registry.json` | the guard does not bind committed state: the pointer and artifact agree, so what remains is a reproducibility gap, not a wrong-model risk | rejected (D034) |
| `retrain.py` numbered the next version from the production pointer, so it could collide with, and overwrite, an existing non-production version | `scripts/retrain.py` | fixed in #189: every registry writer numbers from the highest registered version and refuses an existing name before any side effect (D033) | #189 (done) |
| A promotion commit can carry `registry.json` without the artifact, or the artifact without the pointer | commit discipline | the build guard fails a tree whose artifact is not the pointer's registered bytes (FP reconciled in #176) | #172 (done) |
| With no production version, the two promotion paths disagree. `retrain.py`'s `compare_versions` treats a new model as an improvement when there is no production metric (`no_production`), so `--auto-promote` would promote it. That path is latent today: `retrain.py`'s training step exits before training (#186), and fixing #186 first makes it reachable. The `model_training` workflow records no improvement and promotes nothing. Neither compares a retrained EP with the v1.0.0 record | `scripts/retrain.py`, `src/agent/workflows/model_training.py` | pick one rule for a classifier with no production version | #191 |
| A commit message can name a version the registry does not record | commit discipline | not checked; git history and the registry remain the evidence | deferred |
| `pipeline_sha256` does not bind the config's `threshold` | `src/deployment/versioning.py` | the build guard and pointer moves refuse a config whose threshold differs from the entry's, and `write_version` records the config's threshold (D035) | #141 PR1 (done) |
| `pipeline_sha256` does not bind the `src/fp1_nb`/`src/ep1_nb` transformer code the pickle imports, `BRANDS`, or library versions. v2.4.0's pickle predates a transformer attribute and needed a compatibility default to run under today's code (D028); `tests/test_committed_model_registry.py` loads the committed FP artifact and compares its probabilities with values captured from the served container | `src/deployment/versioning.py`, `src/fp1_nb/feature_transformer.py` | record the code SHA at registration | deferred |
| `models/fp_feature_config.json` and `models/fp_training_config.json`, written by the notebooks, describe the last candidate (`6246fae`), not the pointer's artifact. The experiment log's state snapshot pairs the pointer's config with the candidate's `fp_feature_config.json`, and a retrain reads the candidate's `fp_training_config.json` | `src/experiment_log/tracker.py`, `src/deployment/training_config.py` | not decided | deferred |
| `deploy.yml`'s cleanup keeps only `:latest` and one other digest, deleting older images that show what was served | `.github/workflows/deploy.yml` | keep images tagged with a registered version | deferred |
| Cloud Run is not on the labeling path (`FP_CLASSIFIER_URL` points at the local container), so "deployed" there is not what serves labels. Its last revision is inferred (#175) to hold v2.5.0's bytes under an `:unknown` tag, while the pointer names `v2.4.0` | `src/labeling/config.py`, `deploy.yml` | decide whether Cloud Run remains a serving target | deferred |

### What Gets Monitored

- Probability distribution drift (KS test or Evidently)
- Prediction rate shifts
- Data quality issues (missing values, outliers)

## Automated Monitoring

Set up daily drift monitoring with cron or GitHub Actions.

### Local Cron Setup

```bash
# Install monitoring cron job (runs daily at 6am UTC)
./scripts/setup_cron.sh install-monitor

# Check status
./scripts/setup_cron.sh status

# Remove monitoring job
./scripts/setup_cron.sh remove-monitor

# View logs
tail -f logs/monitoring/fp_monitoring_$(date +%Y%m%d).log
```

### GitHub Actions

The project includes `.github/workflows/monitoring.yml` for automated drift monitoring:

```yaml
# Runs daily at 6am UTC
# Monitors FP and EP classifiers
# Uploads HTML reports as artifacts
# Sends alerts via webhook if drift detected
```

**Required GitHub Secrets:**
- `ALERT_WEBHOOK_URL` - Slack/Discord webhook for alerts

**Manual Workflow Trigger:**

```bash
# Trigger via GitHub CLI
gh workflow run monitoring.yml --field classifier=fp --field days=7
```

## Webhook Alerts

Receive Slack or Discord notifications when drift is detected.

### Configure Alerts

```bash
# In .env
ALERT_WEBHOOK_URL=https://hooks.slack.com/services/YOUR/WEBHOOK/URL
ALERT_ON_DRIFT=true
ALERT_ON_TRAINING=false  # Optional: alert after training
```

### Alert Example (Slack)

```
⚠️ ESG Classifier Alert
━━━━━━━━━━━━━━━━━━━━━━━━
Drift Detected
Drift detected! Score: 0.1523 (threshold: 0.1000)

Classifier: fp | 2025-12-29 10:30:45

Drift Score: 0.1523
Threshold: 0.1000
Reference Size: 1000
Current Size: 250
```

### Programmatic Alerts

```python
from src.mlops import send_drift_alert

send_drift_alert(
    classifier_type="fp",
    drift_score=0.15,
    threshold=0.10,
    details={"reference_size": 1000, "current_size": 250}
)
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `MLFLOW_ENABLED` | Enable MLflow experiment tracking | `false` |
| `MLFLOW_TRACKING_URI` | MLflow server URI or local path | `sqlite:///mlruns.db` |
| `MLFLOW_EXPERIMENT_PREFIX` | Prefix for experiment names | `esg-classifier` |
| `EVIDENTLY_ENABLED` | Enable Evidently drift detection | `false` |
| `EVIDENTLY_REPORTS_DIR` | Directory for HTML reports | `reports/monitoring` |
| `DRIFT_THRESHOLD` | Drift score threshold for alerts | `0.1` |
| `REFERENCE_DATA_DIR` | Directory for reference datasets | `data/reference` |
| `REFERENCE_WINDOW_DAYS` | Days of data for reference | `30` |
| `AGENT_EP_DRIFT_ENABLED` | Run the EP classifier drift check. Off while EP is on hold (see the EP paragraph above) | `false` |
| `AGENT_EP_DRIFT_SKIP_REASON` | Reason recorded when the EP check is skipped | (see `src/agent/config.py`) |
| `ALERT_WEBHOOK_URL` | Slack/Discord webhook URL | - |
| `ALERT_ON_DRIFT` | Send alert on drift detection | `true` |
| `ALERT_ON_TRAINING` | Send alert after training | `false` |
