"""The site build check holds no write credential and cannot hide a failed build (#342, D071).

`.github/workflows/site-build-check.yml` runs on pull requests and, as `build-check`, from
`pages-sync.yml` before `sync`. Four groups of tests:

* **`TestNoCredential`** -- read off the workflow file: no `pull_request_target`, only
  `contents: read`, no environment, no secrets declared, no persisted checkout credential,
  and no `token:` input on the Pages checkout (it fetches with the job's read-only
  GITHUB_TOKEN) (AC2).
* **`TestGate`** -- `pages-sync`'s `build-check` job only calls the workflow (so it passes no
  secrets, `secrets: inherit` included), `sync` needs it, neither job carries an `if:` (a
  skipped `build-check` would skip `sync` with nothing failed and nothing published), and
  `sync` restores no cache and reads nothing from `build-check`.
* **`TestNoSilentPass`** -- nothing lets the check end green without checking: no
  `continue-on-error`, every step after Detect but the upload gated on exactly the detect
  output, and one post glob across both workflows.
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
        # No secrets declared. A caller's `secrets: inherit` would still pass repo and org
        # secrets; TestGate.test_build_check_only_calls_the_workflow refuses it.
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

    def test_the_publisher_runs_on_pages_syncs_interpreter(self) -> None:
        sync_python = [
            s for s in _load(_SYNC)["jobs"]["sync"]["steps"] if str(s.get("uses", "")).startswith("actions/setup-python@")
        ]
        assert len(sync_python) == 1
        assert _step("Set up Python")["with"]["python-version"] == sync_python[0]["with"]["python-version"]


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

    def test_sync_restores_no_cache_and_reads_nothing_from_build_check(self) -> None:
        # D071's threat statement: code the site build runs can reach this repo's cache
        # scope, so the job holding the PAT must take nothing from a cache or from it.
        # An allowlist, not a denylist: `actions/download-artifact` or a cache action would
        # each be a channel from build-check's code to the job holding the PAT.
        sync = _load(_SYNC)["jobs"]["sync"]
        dumped = yaml.safe_dump(sync)
        assert "needs.build-check" not in dumped
        for step in sync["steps"]:
            uses = str(step.get("uses", ""))
            assert not uses or uses.startswith(("actions/checkout@", "actions/setup-python@")), step
            assert "cache" not in step.get("with", {}), step


def _all_keys(node: object) -> list[str]:
    if isinstance(node, dict):
        return [str(k) for k in node] + [k for v in node.values() for k in _all_keys(v)]
    if isinstance(node, list):
        return [k for v in node for k in _all_keys(v)]
    return []


_GLOB = "posts/[0-9][0-9][0-9][0-9]-*.md"
_DETECT_IF = "${{ steps.detect.outputs.found == 'true' }}"


class TestNoSilentPass:
    @pytest.mark.parametrize("path", [_CHECK, _SYNC], ids=lambda p: p.name)
    def test_no_continue_on_error(self, path: Path) -> None:
        assert "continue-on-error" not in _all_keys(_load(path))

    def test_every_step_after_detect_is_gated_on_exactly_the_detect_output(self) -> None:
        names = [s.get("name") for s in _steps()]
        after = _steps()[names.index("Detect publishable posts") + 1 :]
        gated = [s for s in after if s.get("name") != "Upload the built site"]
        assert len(gated) == 8
        for step in gated:
            assert step.get("if") == _DETECT_IF, step.get("name")

    def test_one_post_glob_across_both_workflows(self) -> None:
        scripts = [
            _script("Detect publishable posts"),
            _script("Copy the posts into the Pages checkout"),
            _script("Check each post in the built site"),
        ]
        sync_steps = {s.get("name"): s for s in _load(_SYNC)["jobs"]["sync"]["steps"]}
        scripts += [sync_steps["Detect publishable posts"]["run"], sync_steps["Publish to Pages"]["run"]]
        for script in scripts:
            globs = re.findall(r"posts/\[[^\s)\"]*", script)
            assert globs and set(globs) == {_GLOB}, globs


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

    _RECIPE = (
        '          ruby-version: "3.3"\n        run: bundle install --jobs 4\n'
        "          export JEKYLL_ENV=production\n          bundle exec jekyll build\n"
    )

    def _tripwire(self, runner, recipe_text: str) -> subprocess.CompletedProcess:
        recipe = runner.workspace / "pages" / ".github" / "workflows" / "deploy.yml"
        recipe.parent.mkdir(parents=True, exist_ok=True)
        recipe.write_text(recipe_text, encoding="utf-8")
        script = _script("Tripwire — the site's build recipe is the one mirrored here")
        return runner(script, "exit 0\n", cwd=runner.workspace)

    def test_the_tripwire_passes_on_the_recipe(self, runner) -> None:
        assert self._tripwire(runner, self._RECIPE).returncode == 0

    @pytest.mark.parametrize(
        "line", ['ruby-version: "3.3"', "bundle install --jobs 4", "bundle exec jekyll build", "JEKYLL_ENV=production"]
    )
    def test_the_tripwire_fails_when_a_recipe_string_is_gone(self, runner, line: str) -> None:
        assert self._RECIPE.count(line) == 1
        result = self._tripwire(runner, self._RECIPE.replace(line, "changed"))
        assert result.returncode == 1
        assert "build recipe changed" in result.stdout
        assert line in result.stdout

    def test_a_long_log_naming_our_post_does_not_blame_the_site(self, runner) -> None:
        # More than a pipe buffer of other posts' lines after ours: an early-exiting
        # `grep -q` under pipefail would SIGPIPE the grep before it and blame the site.
        bundle = (
            'echo "Error: YAML Exception reading _posts/2026-12-06-test-post.md"\n'
            'for i in $(seq 1 20000); do echo "Rendering: _posts/2026-01-01-other-$i.md"; done\n'
            "exit 1\n"
        )
        result = runner(_script("Build the site"), bundle)
        assert result.returncode == 1
        assert "site's own main may be broken" not in result.stdout

    def test_a_log_naming_only_another_post_blames_the_site(self, runner) -> None:
        result = runner(_script("Build the site"), 'echo "Liquid Exception: in _posts/2026-11-01-other.md"\nexit 1\n')
        assert result.returncode == 1
        assert "site's own main may be broken" in result.stdout
