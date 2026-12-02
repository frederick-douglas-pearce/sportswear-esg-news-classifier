"""`pages-sync` refuses a non-dry-run run from a ref other than `main` (#310).

The refusal has two halves, and each can break while the other stays green:

* **The bash half** -- the guard step's `run:` script compares `GITHUB_REF` with
  `refs/heads/main` and `DRY_RUN` with `true`. `TestGuardScript` runs that script,
  extracted from the workflow file, under `bash -e` (what Actions runs a `run:` step
  with when no `shell:` is set).
* **The Actions half** -- `DRY_RUN` is not set by bash. Actions renders it from an
  expression before the script runs, once for the guard and once for the Publish
  step. If the two expressions drift apart, the guard can see "true" while Publish
  sees "false", and a feature-branch dispatch pushes to the live site with the guard
  green. `TestWorkflowShape` pins that the two expressions are the same string, that
  pushes trigger only on `main`, and that the guard runs first and unconditionally.

**What no test here covers.** This guard does not bound which refs may *dispatch* the
workflow, and dispatching reaches the `PAGES_SYNC_TOKEN` secret. The boundary for that
is the `pages-sync` environment's deployment-branch restriction to `main`, a repository
setting this repo's tests cannot read (posts/README.md -> Owner setup).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

_WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "pages-sync.yml"
_GUARD_NAME = "Guard — only main may publish"
_PUBLISH_NAME = "Publish to Pages"
_DRY_RUN_EXPR = "${{ github.event_name == 'workflow_dispatch' && inputs.dry_run }}"


def _workflow() -> dict:
    return yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))


def _steps() -> list[dict]:
    jobs = _workflow()["jobs"]
    assert list(jobs) == ["sync"], f"expected one job named sync, got {list(jobs)}"
    return jobs["sync"]["steps"]


def _step(name: str) -> dict:
    matches = [s for s in _steps() if s.get("name") == name]
    assert len(matches) == 1, f"expected exactly one step named {name!r}, got {len(matches)}"
    return matches[0]


def _run_guard(ref: str, dry_run: str) -> subprocess.CompletedProcess:
    script = _step(_GUARD_NAME)["run"]
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GITHUB_REF": ref, "DRY_RUN": dry_run}
    return subprocess.run(
        ["bash", "-e", "-c", script], env=env, capture_output=True, text=True, timeout=30
    )


class TestGuardScript:
    """The guard's bash, as committed, decides by ref and dry-run flag."""

    def test_a_feature_branch_without_dry_run_is_refused(self) -> None:
        result = _run_guard("refs/heads/feature/x", "false")
        assert result.returncode != 0
        assert "Refusing to publish from refs/heads/feature/x" in result.stdout

    def test_a_tag_without_dry_run_is_refused(self) -> None:
        assert _run_guard("refs/tags/v1.0.0", "false").returncode != 0

    def test_an_unrendered_dry_run_is_refused(self) -> None:
        # On a push event the expression renders "false"; anything that is not
        # exactly "true" must not open the gate.
        assert _run_guard("refs/heads/feature/x", "").returncode != 0

    def test_a_feature_branch_with_dry_run_passes(self) -> None:
        assert _run_guard("refs/heads/feature/x", "true").returncode == 0

    @pytest.mark.parametrize("dry_run", ["false", "true"])
    def test_main_passes(self, dry_run: str) -> None:
        assert _run_guard("refs/heads/main", dry_run).returncode == 0


class TestWorkflowShape:
    """What Actions evaluates before the bash runs."""

    def test_guard_and_publish_render_dry_run_from_the_same_expression(self) -> None:
        guard = _step(_GUARD_NAME)["env"]["DRY_RUN"]
        publish = _step(_PUBLISH_NAME)["env"]["DRY_RUN"]
        assert guard == _DRY_RUN_EXPR
        assert publish == guard

    def test_pushes_trigger_only_on_main(self) -> None:
        # PyYAML reads the bare key `on` as the boolean True.
        triggers = _workflow()[True]
        assert triggers["push"]["branches"] == ["main"]
        assert set(triggers) == {"push", "workflow_dispatch"}

    def test_the_guard_runs_first_and_unconditionally(self) -> None:
        steps = _steps()
        guard = steps[0]
        assert guard.get("name") == _GUARD_NAME
        assert "if" not in guard
        assert "continue-on-error" not in guard
        assert "shell" not in guard  # a custom shell could drop `-e`

    def test_no_secret_is_referenced_before_the_guard(self) -> None:
        # Nothing at workflow or job level, and nothing in the guard itself, reads a
        # secret: the PAT is only reachable from steps after the guard.
        workflow = _workflow()
        before = {k: v for k, v in workflow.items() if k != "jobs"}
        job = {k: v for k, v in workflow["jobs"]["sync"].items() if k != "steps"}
        for part in (before, job, _steps()[0]):
            assert "secrets." not in yaml.safe_dump(part)
