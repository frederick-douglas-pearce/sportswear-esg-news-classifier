"""The site build check holds no write credential and cannot hide a failed build (#342, D071).

`.github/workflows/site-build-check.yml` runs on pull requests and, as `build-check`, from
`pages-sync.yml` before `sync`. Three groups of tests:

* **`TestNoCredential`** -- read off the workflow file: no `pull_request_target`, only
  `contents: read`, no environment, no secrets (none declared for callers either), no
  persisted checkout credential, and no token on the Pages checkout (AC2).
* **`TestGate`** -- `pages-sync`'s `build-check` job only calls the workflow, `sync` needs it,
  and neither job carries an `if:` (a skipped `build-check` would skip `sync` with nothing
  failed and nothing published).
* **`TestBuildStep`** -- the Build step's script, as committed, run under the shell Actions uses
  for a step with no `shell:` (``bash -e``, no pipefail) against stub ``bundle``, ``sudo`` and
  ``pip3``: a failed ``jekyll build`` piped through ``tee`` must still fail the step. The
  tripwire script runs the same way against a stand-in for the site's ``deploy.yml``.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
from pathlib import Path

import pytest
import yaml

_WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
_CHECK = _WORKFLOWS / "site-build-check.yml"
_SYNC = _WORKFLOWS / "pages-sync.yml"
_PAGES = "${{ env.PAGES_REPO }}"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _steps() -> list[dict]:
    jobs = _load(_CHECK)["jobs"]
    assert list(jobs) == ["build"], list(jobs)
    return jobs["build"]["steps"]


def _step(name: str) -> dict:
    found = [s for s in _steps() if s.get("name") == name]
    assert len(found) == 1, name
    return found[0]


def _checkouts() -> list[dict]:
    return [s for s in _steps() if str(s.get("uses", "")).startswith("actions/checkout@")]


class TestNoCredential:
    def test_triggers(self) -> None:
        triggers = _load(_CHECK)[True]  # PyYAML reads the bare key `on` as True.
        assert set(triggers) == {"pull_request", "workflow_dispatch", "workflow_call"}
        assert "posts/**" in triggers["pull_request"]["paths"]
        assert ".github/workflows/site-build-check.yml" in triggers["pull_request"]["paths"]
        # A caller cannot pass a secret the workflow does not declare.
        assert not triggers["workflow_call"]

    def test_never_pull_request_target(self) -> None:
        for path in (_CHECK, _SYNC):
            assert "pull_request_target" not in path.read_text(encoding="utf-8")

    def test_contents_read_only(self) -> None:
        workflow = _load(_CHECK)
        assert workflow["permissions"] == {"contents": "read"}
        assert "permissions" not in workflow["jobs"]["build"]

    def test_no_environment_no_secrets_no_concurrency(self) -> None:
        workflow = _load(_CHECK)
        dumped = yaml.safe_dump(workflow)
        assert not re.search(r"\bsecrets\b", dumped)
        assert "environment" not in workflow["jobs"]["build"]
        # The caller's concurrency group governs a pages-sync run.
        assert "concurrency" not in workflow

    def test_no_job_level_if(self) -> None:
        assert "if" not in _load(_CHECK)["jobs"]["build"]

    def test_no_checkout_persists_a_credential(self) -> None:
        checkouts = _checkouts()
        assert len(checkouts) == 2
        for step in checkouts:
            assert step["with"]["persist-credentials"] is False, step

    def test_the_pages_checkout_has_no_token(self) -> None:
        pages = [s for s in _checkouts() if s["with"].get("repository") == _PAGES]
        assert len(pages) == 1
        assert "token" not in pages[0]["with"]
        # The publisher's namespace guard reads history.
        assert pages[0]["with"]["fetch-depth"] == 0

    def test_the_source_repo_is_this_repo(self) -> None:
        assert _load(_CHECK)["env"]["SOURCE_REPO"] == "${{ github.event.repository.name }}"
        assert _load(_SYNC)["env"]["SOURCE_REPO"] == _load(_CHECK)["env"]["SOURCE_REPO"]

    def test_the_recipe_flags(self) -> None:
        build = _step("Build the site")
        assert build["shell"] == "bash"
        assert "set -euo pipefail" in build["run"]
        assert "export JEKYLL_ENV=production" in build["run"]
        assert "bundle exec jekyll build --future" in build["run"]
        assert "--strict_front_matter" not in build["run"]
        ruby = _step("Set up Ruby")
        assert ruby["with"]["ruby-version"] == "3.3"
        assert "bundler-cache" not in ruby["with"]
        assert _step("Install the site's dependencies")["run"].strip() == "bundle install --jobs 4"

    def test_the_checker_reads_the_build(self) -> None:
        run = _step("Check each post in the built site")["run"]
        assert "source/tooling/check-site-build.py" in run
        assert '--log "${RUNNER_TEMP}/build.log"' in run

    def test_the_built_site_is_uploaded_on_pull_requests_only(self) -> None:
        upload = _step("Upload the built site")
        assert "github.event_name == 'pull_request'" in upload["if"]


class TestGate:
    def test_build_check_only_calls_the_workflow(self) -> None:
        jobs = _load(_SYNC)["jobs"]
        # No `if`, `with`, `secrets` or `environment`: only the call.
        assert jobs["build-check"] == {"uses": "./.github/workflows/site-build-check.yml"}

    def test_sync_needs_build_check_and_has_no_if(self) -> None:
        sync = _load(_SYNC)["jobs"]["sync"]
        assert sync["needs"] == "build-check"
        assert "if" not in sync
        assert sync["environment"] == "pages-sync"


def _script(name: str) -> str:
    return _step(name)["run"]


def _stub(bindir: Path, name: str, body: str) -> None:
    path = bindir / name
    path.write_text("#!/bin/bash\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def runner(tmp_path: Path):
    """A workspace with one dated post, stub tools on PATH, and a way to run a step's script."""
    workspace = tmp_path / "ws"
    (workspace / "source" / "posts").mkdir(parents=True)
    (workspace / "source" / "posts" / "2026-12-06-test-post.md").write_text("---\n---\n", encoding="utf-8")
    pages = workspace / "pages"
    pages.mkdir()
    bindir = tmp_path / "bin"
    bindir.mkdir()
    _stub(bindir, "sudo", "exit 0\n")
    _stub(bindir, "pip3", "exit 0\n")
    temp = tmp_path / "temp"
    temp.mkdir()

    def run(script: str, bundle: str, cwd: Path = pages) -> subprocess.CompletedProcess:
        _stub(bindir, "bundle", bundle)
        env = {
            **os.environ,
            "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_WORKSPACE": str(workspace),
            "RUNNER_TEMP": str(temp),
        }
        # `bash -e`: what Actions runs a step with when no `shell:` is set, so the
        # script's own pipefail is what is tested, not the `shell: bash` template.
        return subprocess.run(["bash", "--noprofile", "--norc", "-e", "-c", script], cwd=cwd, env=env, capture_output=True, text=True)

    run.temp = temp  # type: ignore[attr-defined]
    run.workspace = workspace  # type: ignore[attr-defined]
    return run


class TestBuildStep:
    def test_a_failed_build_fails_the_step_through_tee(self, runner) -> None:
        result = runner(_script("Build the site"), 'echo "Liquid Exception: boom in _posts/2026-12-06-test-post.md"\nexit 1\n')
        assert result.returncode == 1
        assert "did not build" in result.stdout
        assert "Liquid Exception" in (runner.temp / "build.log").read_text(encoding="utf-8")
        # A log line names our post, so the site's own main is not blamed.
        assert "site's own main may be broken" not in result.stdout
        assert "never by a re-run (#320)" in result.stdout

    def test_a_failure_naming_none_of_our_posts_points_at_the_site(self, runner) -> None:
        result = runner(_script("Build the site"), 'echo "Error: a gem broke"\nexit 1\n')
        assert result.returncode == 1
        assert "site's own main may be broken" in result.stdout

    def test_a_good_build_passes_and_keeps_its_log(self, runner) -> None:
        result = runner(_script("Build the site"), 'echo "done in 1s; args: $*"\n')
        assert result.returncode == 0, result.stdout + result.stderr
        log = (runner.temp / "build.log").read_text(encoding="utf-8")
        assert "args: exec jekyll build --future" in log

    def test_the_tripwire_passes_on_the_recipe_and_fails_when_it_changes(self, runner) -> None:
        recipe = runner.workspace / "pages" / ".github" / "workflows" / "deploy.yml"
        recipe.parent.mkdir(parents=True)
        good = (
            '          ruby-version: "3.3"\n        run: bundle install --jobs 4\n'
            "          export JEKYLL_ENV=production\n          bundle exec jekyll build\n"
        )
        recipe.write_text(good, encoding="utf-8")
        script = _script("Tripwire — the site's build recipe is the one mirrored here")
        assert runner(script, "exit 0\n", cwd=runner.workspace).returncode == 0
        recipe.write_text(good.replace('"3.3"', '"3.4"'), encoding="utf-8")
        result = runner(script, "exit 0\n", cwd=runner.workspace)
        assert result.returncode == 1
        assert "build recipe changed" in result.stdout
