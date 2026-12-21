"""`pages-sync` refuses a non-dry-run run from a ref other than `main` (#310).

The refusal has two halves, and each can break while the other stays green:

* **The bash half** -- the guard step's `run:` script compares `GITHUB_REF` with
  `refs/heads/main` and `DRY_RUN` with `true`. `TestGuardScript` runs that script,
  extracted from the workflow file, under `bash -e` (what Actions runs a `run:` step
  with when no `shell:` is set).
* **The Actions half** -- `DRY_RUN` is not set by bash. Actions renders it from an
  expression before the script runs, once for the guard and once for the Publish
  step, and the guard opens on "true" only because Publish stops before committing
  when it sees "true". `TestWorkflowShape` pins that the two expressions are the same
  string, that Publish's dry-run exit comes before its first `git commit` and
  `git push`, that pushes trigger only on `main`, that the guard runs first and
  unconditionally under the default shell, and that no later step runs after a
  refusal.

#318 hardened the workflow (D051), and three more classes pin that:

* **`TestConcurrency`** -- the group is keyed on whether a run can publish, so a dry
  run or a refused dispatch from another ref cannot replace a pending real publish.
  The pinned expression is also evaluated over every trigger case.
* **`TestCredentialShape`** -- no checkout in the four ported workflows persists a
  credential, the secret is named only where it is needed, the Publish script copies and
  unsets it, and every workflow uses one major per action.
* **`TestPublishCredentials`** -- the Publish script, as committed, runs against a
  local bare "Pages" remote with a stub `python3` and a `git` wrapper on `PATH`, the
  first push rejected so the reconcile path runs. It checks which child processes saw
  the token or the auth header, that the header decodes to the token, that nothing
  was written to git config, and that the token never reaches the output. A file
  remote ignores an `http.https://github.com/` header, so whether GitHub accepts it is
  not tested here; its key and value are pinned instead.

#320 added a stale-run guard (D078), pinned by two classes:

* **`TestStaleRunGuard`** -- the guard step's script, as committed, runs in a full clone whose
  refs are set the way `actions/checkout` leaves them when main has moved past `github.sha`
  (local `main` and `origin/main` at the sha), against a local bare remote whose `main` is ahead.
  - It is refused behind a later commit on `posts/` or `tooling/publish-to-pages.py`, naming the
    newest such commit, and publishes behind anything else.
  - It also refuses a merge resolution `rev-list` does not list, a sha no longer on main, an
    unknown sha, a failed fetch, a failed `rev-list`, and a failing `merge-base` or `diff-tree`
    under its own message (exit 1 is an answer; another non-zero is git failing).
  - Only `DRY_RUN` exactly `true` skips it.
  - Its one fetch carries no credential.
* **`TestStaleRunGuardShape`** -- the blobless full-history source checkout, the step's place
  between detect and the PAT preflight, its condition and environment, that its comparisons name
  its own fetched ref, and that no code line names `refs/remotes` or `origin/main`.

**What no test here covers.** The stale-run guard's checkout is modeled, not run:
`_Source.checkout` is a full clone, not the blobless partial clone `filter: blob:none` makes, with
`origin/main` moved by `update-ref`. That checkout v6 resets `origin/main` to the sha is read from
its source (D078 §2). This guard does not bound which refs may *dispatch* the
workflow, and dispatching reaches the `PAGES_SYNC_TOKEN` secret. The boundary for that
is the `pages-sync` environment's deployment-branch restriction to `main`, a repository
setting this repo's tests cannot read (posts/README.md -> Owner setup).
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

_WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
_WORKFLOW = _WORKFLOWS / "pages-sync.yml"
#: The workflows #310 ported from claude-code-loop, hardened by #318.
_PORTED = ("pages-sync.yml", "og-card-guard.yml", "humanizer-guard.yml", "prettier.yml")
_GUARD_NAME = "Guard — only main may publish"
_PUBLISH_NAME = "Publish to Pages"
_DRY_RUN_EXPR = "${{ github.event_name == 'workflow_dispatch' && inputs.dry_run }}"
_DRY_RUN_CHECK = 'if [ "${DRY_RUN}" = "true" ]; then'


def _workflow() -> dict:
    return yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))


def _steps() -> list[dict]:
    jobs = _workflow()["jobs"]
    # `build-check` calls the site build check (#342, D071); tests/test_site_build_workflow.py
    # pins its shape. `sync` is the only job with steps.
    assert list(jobs) == ["build-check", "sync"], f"expected build-check and sync, got {list(jobs)}"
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

    @pytest.mark.parametrize(
        "ref",
        [
            "refs/tags/v1.0.0",
            # A prefix or suffix match on "main" would let these through.
            "refs/heads/main-wip",
            "refs/heads/mainline",
            "refs/heads/feature/main",
        ],
    )
    def test_any_other_ref_without_dry_run_is_refused(self, ref: str) -> None:
        assert _run_guard(ref, "false").returncode != 0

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
    """What Actions evaluates around the bash."""

    def test_guard_and_publish_render_dry_run_from_the_same_expression(self) -> None:
        guard = _step(_GUARD_NAME)["env"]["DRY_RUN"]
        publish = _step(_PUBLISH_NAME)["env"]["DRY_RUN"]
        assert guard == _DRY_RUN_EXPR
        assert publish == guard

    def test_publish_exits_on_dry_run_before_it_commits_or_pushes(self) -> None:
        # The guard lets a branch dispatch through on DRY_RUN == "true" only because
        # Publish stops on the same value before anything reaches the Pages repo, and
        # before the push credential is built (#318).
        lines = _step(_PUBLISH_NAME)["run"].splitlines()
        stripped = [line.strip() for line in lines]
        checks = [i for i, line in enumerate(stripped) if line == _DRY_RUN_CHECK]
        assert len(checks) == 1, f"expected one {_DRY_RUN_CHECK!r} line, got {len(checks)}"
        check = checks[0]
        # The check sits at the script's top level, not inside another block.
        assert lines[check] == stripped[check]
        block_end = stripped.index("fi", check)
        assert "exit 0" in stripped[check + 1 : block_end]

        def first(needle: str) -> int:
            hits = [
                i
                for i, line in enumerate(stripped)
                if needle in line and not line.startswith("#")
            ]
            assert hits, f"no script line contains {needle!r}"
            return hits[0]

        assert block_end < first("git commit")
        assert block_end < first("git_remote push")
        assert block_end < first("git_remote fetch")
        assert block_end < first("base64")
        assert block_end < first("::add-mask::")

    def test_pushes_trigger_only_on_main(self) -> None:
        # PyYAML reads the bare key `on` as the boolean True.
        triggers = _workflow()[True]
        assert set(triggers) == {"push", "workflow_dispatch"}
        assert set(triggers["push"]) == {"branches", "paths"}
        assert triggers["push"]["branches"] == ["main"]

    def test_the_guard_runs_first_and_unconditionally(self) -> None:
        guard = _steps()[0]
        assert guard.get("name") == _GUARD_NAME
        assert "if" not in guard
        assert "continue-on-error" not in guard
        # A custom shell template can discard the guard's exit status; that includes
        # one set as a workflow- or job-level default.
        assert "shell" not in guard
        assert "defaults" not in _workflow()
        assert "defaults" not in _workflow()["jobs"]["sync"]
        assert "continue-on-error" not in _workflow()["jobs"]["sync"]

    def test_no_later_step_runs_after_a_refusal(self) -> None:
        # Every later step relies on the implicit success() condition, which Actions
        # adds only when an `if:` names no status function. Any status function in
        # it, success() included (`success() || ...`), could run it after a refusal.
        for step in _steps()[1:]:
            condition = str(step.get("if", ""))
            assert not re.search(
                r"\b(success|always|failure|cancelled)\s*\(", condition, re.IGNORECASE
            ), step.get("name")

    def test_no_secret_is_referenced_before_or_in_the_guard(self) -> None:
        # Nothing at workflow or job level, and nothing in the guard itself, names
        # the secrets context, including `toJSON(secrets)` and `secrets['...']`.
        # (The job's environment makes the secret available to every step; what this
        # pins is that none before the guard references it.)
        workflow = _workflow()
        before = {k: v for k, v in workflow.items() if k != "jobs"}
        job = {k: v for k, v in workflow["jobs"]["sync"].items() if k != "steps"}
        for part in (before, job, _steps()[0]):
            assert not re.search(r"\bsecrets\b", yaml.safe_dump(part))


_GROUP_EXPR = (
    "pages-sync-${{ github.ref == 'refs/heads/main' && "
    "!(github.event_name == 'workflow_dispatch' && inputs.dry_run) && "
    "'publish' || 'dry-run' }}"
)


class _ActionsStr(str):
    """A string that compares as Actions' `==` does: ignoring case."""

    def __eq__(self, other: object) -> bool:
        return isinstance(other, str) and self.casefold() == other.casefold()

    def __ne__(self, other: object) -> bool:
        return not self == other

    __hash__ = str.__hash__


def _evaluate_group(ref: str, event: str, dry_run: bool | None) -> str:
    """Evaluate the committed group expression for one trigger.

    Actions' `&&`, `||` and `!` short-circuit and return operands the way Python's
    `and`, `or` and `not` do, and `!` binds tighter than `&&` as `not` binds tighter
    than `and`, so the operators are translated one for one. Actions' `==` ignores
    case, which the context values model (`_ActionsStr`). On a push event
    `inputs.dry_run` is null (`None`).
    """
    group = _workflow()["concurrency"]["group"]
    prefix, _, rest = group.partition("${{")
    body, _, suffix = rest.rpartition("}}")
    assert prefix == "pages-sync-" and suffix == "", group
    py = (
        body.replace("&&", " and ")
        .replace("||", " or ")
        .replace("!(", " not (")
        .replace("github.ref", "ref")
        .replace("github.event_name", "event")
        .replace("inputs.dry_run", "dry_run")
    )
    assert "!" not in py.replace("!=", ""), py
    return prefix + eval(py, {"__builtins__": {}}, {"ref": _ActionsStr(ref), "event": _ActionsStr(event), "dry_run": dry_run})  # noqa: S307


class TestConcurrency:
    """A run that cannot publish never shares a group with one that can (#318)."""

    def test_the_group_is_the_pinned_expression_and_never_cancels_in_progress(self) -> None:
        concurrency = _workflow()["concurrency"]
        assert concurrency == {"group": _GROUP_EXPR, "cancel-in-progress": False}

    @pytest.mark.parametrize(
        ("ref", "event", "dry_run", "expected"),
        [
            ("refs/heads/main", "push", None, "pages-sync-publish"),
            ("refs/heads/main", "workflow_dispatch", False, "pages-sync-publish"),
            ("refs/heads/main", "workflow_dispatch", True, "pages-sync-dry-run"),
            # Refused by the guard, but the group is assigned before the guard runs.
            ("refs/heads/feature/x", "workflow_dispatch", False, "pages-sync-dry-run"),
            ("refs/heads/feature/x", "workflow_dispatch", True, "pages-sync-dry-run"),
            ("refs/heads/main-wip", "workflow_dispatch", False, "pages-sync-dry-run"),
            # Accepted gap (D051): Actions' `==` ignores case and the expression
            # language has no case-sensitive comparison, so a branch named `Main`
            # lands in the publish group. The guard step still refuses the run.
            ("refs/heads/Main", "workflow_dispatch", False, "pages-sync-publish"),
        ],
    )
    def test_only_a_run_that_can_publish_is_in_the_publish_group(
        self, ref: str, event: str, dry_run: bool | None, expected: str
    ) -> None:
        assert _evaluate_group(ref, event, dry_run) == expected


def _ported(name: str) -> dict:
    return yaml.safe_load((_WORKFLOWS / name).read_text(encoding="utf-8"))


def _all_steps(workflow: dict) -> list[dict]:
    return [step for job in workflow["jobs"].values() for step in job.get("steps", [])]


def _code_lines(script: str) -> list[str]:
    """The script's non-blank, non-comment lines, stripped."""
    return [
        line.strip() for line in script.splitlines() if line.strip() and not line.strip().startswith("#")
    ]


_MAJOR = re.compile(r"v(\d+)(?:\.\d+)*")


class TestCredentialShape:
    """Where the token may and may not be, read off the workflow files (#318)."""

    @pytest.mark.parametrize("name", _PORTED)
    def test_no_checkout_persists_a_credential(self, name: str) -> None:
        checkouts = [
            s
            for s in _all_steps(_ported(name))
            if str(s.get("uses", "")).casefold().startswith("actions/checkout@")
        ]
        assert checkouts, name
        for step in checkouts:
            # YAML `false`, not the string "false" (which Actions would also read as
            # false, but a quoted "true" typo would then look the same).
            assert step.get("with", {}).get("persist-credentials") is False, step

    def test_the_secret_is_named_only_where_it_is_needed(self) -> None:
        workflow = _workflow()
        assert not re.search(r"\bsecrets\b", yaml.safe_dump({k: v for k, v in workflow.items() if k != "jobs"}))
        job = {k: v for k, v in workflow["jobs"]["sync"].items() if k != "steps"}
        assert not re.search(r"\bsecrets\b", yaml.safe_dump(job))
        expected = "${{ secrets.PAGES_SYNC_TOKEN }}"
        named = {s["name"] for s in _steps() if re.search(r"\bsecrets\b", yaml.safe_dump(s))}
        assert named == {"Preflight — require the Pages PAT", "Checkout Pages repo", _PUBLISH_NAME}
        assert _step("Preflight — require the Pages PAT")["env"] == {"PAGES_SYNC_TOKEN": expected}
        assert _step("Checkout Pages repo")["with"]["token"] == expected
        publish = _step(_PUBLISH_NAME)
        assert publish["env"]["PAGES_SYNC_TOKEN"] == expected
        assert "secrets" not in publish["run"]

    def test_publish_copies_then_unsets_the_token(self) -> None:
        code = [
            line.strip()
            for line in _step(_PUBLISH_NAME)["run"].splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        assert code[:2] == ['pages_token="${PAGES_SYNC_TOKEN-}"', "unset PAGES_SYNC_TOKEN"]
        # After those two lines the name appears only where it is stripped again.
        later = [line for line in code[2:] if "PAGES_SYNC_TOKEN" in line]
        assert later and all("env -u PAGES_SYNC_TOKEN python3" in line for line in later), later

    def test_nothing_in_publish_is_exported(self) -> None:
        # `export`, `declare -x` or allexport would hand pages_token or auth_b64 to
        # every child process the way the step env would have.
        for line in _code_lines(_step(_PUBLISH_NAME)["run"]):
            assert not re.search(r"\bexport\b|\bdeclare\s+-\w*x|\bset\s+-\w*a|allexport", line), line

    def test_git_remote_runs_only_push_and_fetch(self) -> None:
        calls = [
            m.group(1)
            for line in _code_lines(_step(_PUBLISH_NAME)["run"])
            for m in re.finditer(r"\bgit_remote\s+(\S+)", line)
        ]
        assert calls and set(calls) == {"push", "fetch"}, calls

    def test_the_header_is_masked_before_its_first_use(self) -> None:
        code = _code_lines(_step(_PUBLISH_NAME)["run"])
        build = next(i for i, line in enumerate(code) if line.startswith("auth_b64="))
        mask = next(i for i, line in enumerate(code) if line.startswith('echo "::add-mask::'))
        first_use = next(i for i, line in enumerate(code) if re.search(r"\bgit_remote\s+\w", line))
        assert build < mask < first_use

    def test_no_script_line_reaches_the_remote_without_git_remote(self) -> None:
        for line in _step(_PUBLISH_NAME)["run"].splitlines():
            if line.strip().startswith("#"):
                continue
            assert not re.search(r"\bgit\s+(push|fetch|pull|ls-remote|clone)\b", line), line

    def test_every_workflow_uses_one_major_per_action(self) -> None:
        # Every `uses` value, read from the parsed YAML (job-level reusable-workflow
        # calls and steps), so flow style and quoted keys cannot hide one.
        majors: dict[str, set[str]] = {}
        paths = sorted([*_WORKFLOWS.glob("*.yml"), *_WORKFLOWS.glob("*.yaml")])
        for path in paths:
            workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
            uses = [job.get("uses") for job in workflow["jobs"].values()]
            uses += [step.get("uses") for step in _all_steps(workflow)]
            for value in (str(u) for u in uses if u is not None):
                target, _, ref = value.partition("@")
                parts = target.casefold().split("/")
                if parts[0] != "actions":
                    continue
                # Keyed on owner/repo, so a subpath action counts against its repo.
                action = "/".join(parts[:2])
                # Fail closed: a ref this test cannot read a major from (a SHA pin,
                # a branch, none at all) is a failure, never a value it skips.
                version = _MAJOR.fullmatch(ref)
                assert version, f"{path.name}: cannot read a major from {value!r}"
                majors.setdefault(action, set()).add(version.group(1))
        assert {"actions/checkout", "actions/setup-python", "actions/setup-node"} <= set(majors)
        mixed = {action: sorted(found) for action, found in majors.items() if len(found) > 1}
        assert not mixed, mixed


# A fine-grained PAT is ~93 characters; with "x-access-token:" that is long enough
# for GNU base64 to wrap at 76 columns unless told not to.
_FAKE_TOKEN = "github_pat_" + "A1b2C3d4E5" * 9 + "xyz"
_PAGES_ENV = {
    "PAGES_REPO": "example/example.github.io",
    "PAGES_BRANCH": "main",
    "PAGES_POSTS_DIR": "_posts",
    "PAGES_ASSETS_DIR": "assets/img",
    "MAX_PUSH_ATTEMPTS": "5",
    "SOURCE_REPO": "sportswear-esg-news-classifier",
    "GITHUB_SHA": "abcdef1234567890",
}

_RECORDER = '''#!{python}
import json, os, sys
with open({log!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"tool": {tool!r}, "argv": sys.argv[1:], "env": dict(os.environ)}}) + "\\n")
'''

_PYTHON_STUB = _RECORDER + '''
# Stand-in for the publisher: write one post under --posts-dir, different each call.
args = sys.argv[1:]
posts_dir = args[args.index("--posts-dir") + 1]
os.makedirs(posts_dir, exist_ok=True)
calls = sum(1 for _ in open({log!r}, encoding="utf-8"))
with open(os.path.join(posts_dir, "2026-12-01-launch.md"), "w", encoding="utf-8") as fh:
    fh.write("call %d\\n" % calls)
'''

_GIT_WRAPPER = _RECORDER + '''
os.execv({real_git!r}, [{real_git!r}] + sys.argv[1:])
'''


def _git(*args: str, cwd: Path | None = None) -> str:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_AUTHOR_NAME": "seed",
        "GIT_AUTHOR_EMAIL": "seed@example.invalid",
        "GIT_COMMITTER_NAME": "seed",
        "GIT_COMMITTER_EMAIL": "seed@example.invalid",
    }
    return subprocess.run(
        ["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True
    ).stdout


def _commit_file(repo: Path, rel: str, text: str, message: str) -> None:
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    _git("add", rel, cwd=repo)
    _git("commit", "-q", "-m", message, cwd=repo)


class _Run:
    def __init__(self, tmp_path: Path, dry_run: str, race: bool) -> None:
        real_git = shutil.which("git")
        assert real_git
        self.bare = tmp_path / "pages.git"
        _git("init", "-q", "--bare", "-b", "main", str(self.bare))
        seed = tmp_path / "seed"
        _git("clone", "-q", str(self.bare), str(seed))
        _commit_file(seed, "assets/img/.keep", "", "seed")
        _git("push", "-q", "origin", "HEAD:main", cwd=seed)

        workspace = tmp_path / "ws"
        _git("clone", "-q", str(self.bare), str(workspace / "pages"))
        self.pages = workspace / "pages"
        post = workspace / "source" / "posts" / "2026-12-01-launch.md"
        post.parent.mkdir(parents=True)
        post.write_text("---\ntitle: x\n---\n", encoding="utf-8")

        if race:
            # Another writer lands on Pages main after our clone: the first push is
            # rejected and the reconcile path (fetch, reset, re-transform) runs.
            _commit_file(seed, "_data/feed.json", "{}", "Update ESG news feed")
            _git("push", "-q", "origin", "HEAD:main", cwd=seed)

        self.log = tmp_path / "calls.jsonl"
        self.log.touch()
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        fmt = {"python": sys.executable, "log": str(self.log), "real_git": real_git}
        for name, source in (
            ("python3", _PYTHON_STUB.format(tool="python3", **fmt)),
            ("git", _GIT_WRAPPER.format(tool="git", **fmt)),
            ("sleep", "#!/bin/sh\nexit 0\n"),
        ):
            (bin_dir / name).write_text(source, encoding="utf-8")
            (bin_dir / name).chmod(0o755)

        home = tmp_path / "home"
        home.mkdir()
        self.global_config = home / ".gitconfig"
        env = {
            "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "HOME": str(home),
            "GIT_CONFIG_GLOBAL": str(self.global_config),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GITHUB_WORKSPACE": str(workspace),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
            "DRY_RUN": dry_run,
            "PAGES_SYNC_TOKEN": _FAKE_TOKEN,
            **_PAGES_ENV,
        }
        self.result = subprocess.run(
            ["bash", "-e", "-c", _step(_PUBLISH_NAME)["run"]],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.calls = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]

    def git_calls(self, subcommand: str) -> list[dict]:
        return [c for c in self.calls if c["tool"] == "git" and c["argv"][:1] == [subcommand]]


_HEADER_PREFIX = "AUTHORIZATION: basic "
_REMOTE_COMMANDS = {"push", "fetch"}


class TestPublishCredentials:
    """The token reaches `git push` and `git fetch` and nothing else (#318)."""

    def test_a_publish_with_a_rejected_first_push_keeps_the_token_to_push_and_fetch(
        self, tmp_path: Path
    ) -> None:
        run = _Run(tmp_path, dry_run="false", race=True)
        assert run.result.returncode == 0, run.result.stdout + run.result.stderr

        # The reconcile path ran: two pushes, one fetch, the publisher twice.
        assert len(run.git_calls("push")) == 2
        assert len(run.git_calls("fetch")) == 1
        publisher = [c for c in run.calls if c["tool"] == "python3"]
        assert len(publisher) == 2

        expected_b64 = base64.b64encode(f"x-access-token:{_FAKE_TOKEN}".encode()).decode()
        for call in run.calls:
            env = call["env"]
            # The token is in no child's environment under any name.
            assert "PAGES_SYNC_TOKEN" not in env, call["argv"]
            assert not any(_FAKE_TOKEN in value for value in env.values()), call["argv"]
            authed = "GIT_CONFIG_VALUE_0" in env
            is_remote = call["tool"] == "git" and call["argv"][:1] and call["argv"][0] in _REMOTE_COMMANDS
            assert authed == bool(is_remote), (call["tool"], call["argv"])
            if authed:
                assert env["GIT_CONFIG_COUNT"] == "1"
                assert env["GIT_CONFIG_KEY_0"] == "http.https://github.com/.extraheader"
                value = env["GIT_CONFIG_VALUE_0"]
                assert value == _HEADER_PREFIX + expected_b64
                assert "\n" not in value
                assert base64.b64decode(value.removeprefix(_HEADER_PREFIX)).decode() == (
                    f"x-access-token:{_FAKE_TOKEN}"
                )
            # Nor its encoding, outside the one variable push and fetch are handed.
            leaked = [k for k, v in env.items() if expected_b64 in v and not (authed and k == "GIT_CONFIG_VALUE_0")]
            assert not leaked, (call["tool"], call["argv"], leaked)
            # The header is passed in environment, never on a command line.
            assert not any(expected_b64 in arg for arg in call["argv"]), call["argv"]

        # The retry landed on top of the other writer's commit.
        subjects = _git("--git-dir", str(run.bare), "log", "--format=%s", "main").splitlines()
        assert subjects[:2] == [
            "chore(sync): publish posts from sportswear-esg-news-classifier@abcdef1",
            "Update ESG news feed",
        ]

        # Nothing persisted: no header in the checkout's config or the global one.
        local = (run.pages / ".git" / "config").read_text(encoding="utf-8")
        assert "extraheader" not in local.lower()
        assert not run.global_config.exists() or "extraheader" not in run.global_config.read_text(
            encoding="utf-8"
        ).lower()

        # The output masks the encoded header and never prints the token.
        output = run.result.stdout + run.result.stderr
        assert _FAKE_TOKEN not in output
        assert f"::add-mask::{expected_b64}" in run.result.stdout.splitlines()

    def test_a_dry_run_builds_no_credential_and_reaches_no_remote(self, tmp_path: Path) -> None:
        run = _Run(tmp_path, dry_run="true", race=False)
        assert run.result.returncode == 0, run.result.stdout + run.result.stderr
        assert [c for c in run.calls if c["tool"] == "python3"]
        for call in run.calls:
            assert "PAGES_SYNC_TOKEN" not in call["env"], call["argv"]
            assert "GIT_CONFIG_VALUE_0" not in call["env"], call["argv"]
            if call["tool"] == "git":
                assert call["argv"][:1] != ["push"] and call["argv"][:1] != ["fetch"]
        assert "::add-mask::" not in run.result.stdout
        assert _FAKE_TOKEN not in run.result.stdout + run.result.stderr
        subjects = _git("--git-dir", str(run.bare), "log", "--format=%s", "main").splitlines()
        assert subjects == ["seed"]


# --- #320, D078: the stale-run guard -------------------------------------------------

_STALE_NAME = "Guard — refuse a run behind a later posts/ change"

_FAILING_GIT = _RECORDER + '''
if sys.argv[1:2] == [{fail!r}]:
    sys.exit(128)
os.execv({real_git!r}, [{real_git!r}] + sys.argv[1:])
'''
_SOURCE_CHECKOUT_NAME = "Checkout source (this repo)"
_DETECT_IF = "${{ steps.detect.outputs.found == 'true' }}"


class _Source:
    """A bare "source" remote, and the checkout `actions/checkout` leaves for a sha.

    The checkout is a full clone (not the blobless partial clone the workflow's
    `filter: blob:none` makes) whose refs are set the way checkout v6 leaves them with
    `fetch-depth: 0` when main has moved past `github.sha`: main's newer commits present
    but unreferenced, `refs/remotes/origin/main` and local `main` at the sha. So only the
    guard's own fetch can see main's tip.
    """

    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.bare = tmp_path / "source.git"
        _git("init", "-q", "--bare", "-b", "main", str(self.bare))
        _git("--git-dir", str(self.bare), "config", "uploadpack.allowFilter", "true")
        self.seed = tmp_path / "seed"
        _git("clone", "-q", str(self.bare), str(self.seed))
        _commit_file(self.seed, "posts/2026-12-01-launch.md", "v1\n", "Add the launch post")
        _commit_file(self.seed, "tooling/publish-to-pages.py", "# v1\n", "Add the publisher")
        self.push()

        self.log = tmp_path / "calls.jsonl"
        self.log.touch()
        real_git = shutil.which("git")
        assert real_git
        self.bin = tmp_path / "bin"
        self.bin.mkdir()
        self.real_git = real_git
        self._write_git_wrapper(fail=None)

    def _write_git_wrapper(self, fail: str | None) -> None:
        fmt = {"tool": "git", "python": sys.executable, "log": str(self.log), "real_git": self.real_git}
        source = (_FAILING_GIT if fail else _GIT_WRAPPER).format(fail=fail, **fmt)
        wrapper = self.bin / "git"
        wrapper.write_text(source, encoding="utf-8")
        wrapper.chmod(0o755)

    def commit(self, rel: str, text: str, message: str) -> str:
        _commit_file(self.seed, rel, text, message)
        return self.head()

    def head(self) -> str:
        return _git("rev-parse", "HEAD", cwd=self.seed).strip()

    def push(self, *, force: bool = False) -> None:
        _git("push", "-q", *(["--force"] if force else []), "origin", "HEAD:main", cwd=self.seed)

    def checkout(self, sha: str) -> Path:
        clone = self.tmp / "ws" / "source"
        _git("clone", "-q", "--no-checkout", str(self.bare), str(clone))
        _git("update-ref", "refs/remotes/origin/main", sha, cwd=clone)
        _git("checkout", "-q", "-B", "main", sha, cwd=clone)
        assert _git("rev-parse", "refs/remotes/origin/main", cwd=clone).strip() == sha
        return clone

    def run(
        self, clone: Path, sha: str, dry_run: str = "false", fail: str | None = None
    ) -> subprocess.CompletedProcess:
        # `fail`: a git subcommand the wrapper makes exit 128, as a failing git would.
        self._write_git_wrapper(fail=fail)
        step = _step(_STALE_NAME)
        static_env = {k: v for k, v in step["env"].items() if k != "DRY_RUN"}
        home = self.tmp / "home"
        home.mkdir(exist_ok=True)
        env = {
            "PATH": f"{self.bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "HOME": str(home),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GITHUB_SHA": sha,
            "DRY_RUN": dry_run,
            **static_env,
        }
        return subprocess.run(
            ["bash", "-e", "-c", step["run"]],
            cwd=clone,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def git_calls(self) -> list[dict]:
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]


def _refused(result: subprocess.CompletedProcess) -> bool:
    output = result.stdout + result.stderr
    return result.returncode != 0 and "POST NOT PUBLISHED" in output


class TestStaleRunGuard:
    """A publishing run behind a later commit on the publisher's inputs is refused (#320)."""

    def test_a_run_behind_a_later_posts_change_is_refused_naming_it(self, tmp_path: Path) -> None:
        src = _Source(tmp_path)
        sha = src.head()
        newer = src.commit("posts/2026-12-01-launch.md", "v2\n", "Edit the launch post")
        src.push()
        clone = src.checkout(sha)
        result = src.run(clone, sha)
        assert _refused(result), result.stdout + result.stderr
        assert f"the newest is {newer[:7]} (Edit the launch post)" in result.stdout
        assert "1 later commit(s)" in result.stdout

    def test_several_later_changes_name_the_newest_and_the_count(self, tmp_path: Path) -> None:
        src = _Source(tmp_path)
        sha = src.head()
        src.commit("posts/2026-12-01-launch.md", "v2\n", "Edit once")
        src.commit("src/unrelated.py", "x = 1\n", "Unrelated")
        newest = src.commit("posts/2026-12-01-launch.md", "v3\n", "Edit twice")
        src.push()
        result = src.run(src.checkout(sha), sha)
        assert _refused(result)
        assert "2 later commit(s)" in result.stdout
        assert f"the newest is {newest[:7]} (Edit twice)" in result.stdout

    @pytest.mark.parametrize(
        "rel", ["posts/images/launch/og-card.png", "posts/2026-12-15-second.md", "tooling/publish-to-pages.py"]
    )
    def test_every_publisher_input_is_guarded(self, tmp_path: Path, rel: str) -> None:
        src = _Source(tmp_path)
        sha = src.head()
        src.commit(rel, "later\n", "Change a publisher input")
        src.push()
        assert _refused(src.run(src.checkout(sha), sha))

    @pytest.mark.parametrize(
        "rel", ["src/digest/pack.py", "tooling/check-og-cards.py", "docs/notes.md", "postsx/a.md"]
    )
    def test_a_run_behind_only_other_commits_publishes(self, tmp_path: Path, rel: str) -> None:
        src = _Source(tmp_path)
        sha = src.head()
        src.commit(rel, "later\n", "Change something else")
        src.push()
        result = src.run(src.checkout(sha), sha)
        assert result.returncode == 0, result.stdout + result.stderr
        assert f"publishing {sha[:7]}" in result.stdout

    def test_a_run_at_mains_tip_publishes(self, tmp_path: Path) -> None:
        src = _Source(tmp_path)
        sha = src.head()
        result = src.run(src.checkout(sha), sha)
        assert result.returncode == 0, result.stdout + result.stderr

    def test_only_a_dry_run_is_exempt(self, tmp_path: Path) -> None:
        src = _Source(tmp_path)
        sha = src.head()
        src.commit("posts/2026-12-01-launch.md", "v2\n", "Edit the launch post")
        src.push()
        clone = src.checkout(sha)
        assert src.run(clone, sha, dry_run="true").returncode == 0
        # Anything else Actions could render, including an empty string, checks.
        for value in ("false", "", "True", "1"):
            assert _refused(src.run(clone, sha, dry_run=value)), value

    def test_a_failed_fetch_fails_the_step(self, tmp_path: Path) -> None:
        src = _Source(tmp_path)
        sha = src.head()
        clone = src.checkout(sha)
        _git("remote", "set-url", "origin", str(tmp_path / "missing.git"), cwd=clone)
        result = src.run(clone, sha)
        assert result.returncode != 0
        assert "publishing" not in result.stdout
        # The fetch's own failure stops the step: no later check runs and refuses
        # in its place (a `fetch || true` would be refused as "no longer on main").
        assert "no longer on main" not in result.stdout
        assert "is not in the checkout" not in result.stdout
        assert src.git_calls()[-1]["argv"][:1] == ["fetch"]

    def test_a_failed_rev_list_fails_the_step(self, tmp_path: Path) -> None:
        # A rev-list that fails must not read as "nothing newer" (an assignment
        # from a failed command substitution exits under set -e; a process
        # substitution would not).
        src = _Source(tmp_path)
        sha = src.head()
        clone = src.checkout(sha)
        result = src.run(clone, sha, fail="rev-list")
        assert result.returncode != 0
        assert "publishing" not in result.stdout
        assert any(c["argv"][:1] == ["rev-list"] for c in src.git_calls())

    @pytest.mark.parametrize(
        ("subcommand", "cause", "not_cause"),
        [
            ("merge-base", "could not test whether", "is no longer on main"),
            ("diff-tree", "could not compare", "a merge resolution"),
        ],
    )
    def test_a_failing_comparison_is_refused_under_its_own_cause(
        self, tmp_path: Path, subcommand: str, cause: str, not_cause: str
    ) -> None:
        # Exit 1 from these commands is an answer; any other non-zero is git
        # failing, which refuses without claiming the answer.
        src = _Source(tmp_path)
        sha = src.head()
        clone = src.checkout(sha)
        result = src.run(clone, sha, fail=subcommand)
        assert _refused(result), result.stdout + result.stderr
        assert cause in result.stdout
        assert "exited 128" in result.stdout
        assert not_cause not in result.stdout

    def test_a_merge_resolution_rev_list_does_not_list_is_refused(self, tmp_path: Path) -> None:
        # main's merge takes the side parent's posts/ (dropping a post the sha
        # added); history simplification leaves it out of rev-list, so only the
        # tree comparison sees it.
        src = _Source(tmp_path)
        base = src.head()
        sha = src.commit("posts/2026-12-15-second.md", "second\n", "Add a second post")
        src.push()
        clone = src.checkout(sha)
        _git("checkout", "-q", "-b", "side", base, cwd=src.seed)
        src.commit("src/unrelated.py", "x = 1\n", "Unrelated")
        _git("checkout", "-q", "main", cwd=src.seed)
        _git("merge", "-q", "--no-ff", "--no-commit", "side", cwd=src.seed)
        _git("rm", "-q", "posts/2026-12-15-second.md", cwd=src.seed)
        _git("commit", "-q", "-m", "Merge side, taking its posts/", cwd=src.seed)
        src.push()
        listed = _git("rev-list", f"{sha}..origin/main", "--", "posts/", "tooling/publish-to-pages.py", cwd=src.seed)
        assert listed == ""
        result = src.run(clone, sha)
        assert _refused(result), result.stdout + result.stderr
        assert "a merge resolution" in result.stdout

    def test_an_unknown_sha_is_refused(self, tmp_path: Path) -> None:
        src = _Source(tmp_path)
        sha = src.head()
        clone = src.checkout(sha)
        result = src.run(clone, "0" * 40)
        assert _refused(result)
        assert "is not in the checkout" in result.stdout

    def test_a_sha_no_longer_on_main_is_refused(self, tmp_path: Path) -> None:
        src = _Source(tmp_path)
        base = src.head()
        sha = src.commit("posts/2026-12-01-launch.md", "unreviewed\n", "Edit the launch post")
        src.push()
        clone = src.checkout(sha)
        # main is rewritten past the sha, by a commit touching nothing guarded.
        _git("reset", "-q", "--hard", base, cwd=src.seed)
        src.commit("src/unrelated.py", "x = 1\n", "Unrelated")
        src.push(force=True)
        result = src.run(clone, sha)
        assert _refused(result)
        assert "is no longer on main" in result.stdout

    def test_a_merge_bringing_in_an_older_branchs_posts_change_is_refused(self, tmp_path: Path) -> None:
        src = _Source(tmp_path)
        _git("checkout", "-q", "-b", "side", cwd=src.seed)
        side = src.commit("posts/2026-12-01-launch.md", "from side\n", "Edit on a side branch")
        _git("checkout", "-q", "main", cwd=src.seed)
        sha = src.commit("src/unrelated.py", "x = 1\n", "Unrelated")
        src.push()
        clone = src.checkout(sha)
        _git("merge", "-q", "--no-ff", "-m", "Merge side", "side", cwd=src.seed)
        src.push()
        result = src.run(clone, sha)
        assert _refused(result)
        assert side[:7] in result.stdout

    def test_a_change_and_its_revert_are_refused(self, tmp_path: Path) -> None:
        # rev-list semantics (D078): the net tree is unchanged, and the run is
        # still refused. Loud and rare; a dispatch from main publishes.
        src = _Source(tmp_path)
        sha = src.head()
        src.commit("posts/2026-12-01-launch.md", "v2\n", "Edit the launch post")
        _git("revert", "--no-edit", "HEAD", cwd=src.seed)
        src.push()
        assert _refused(src.run(src.checkout(sha), sha))

    def test_the_guard_reads_its_own_fetch_of_main_anonymously(self, tmp_path: Path) -> None:
        src = _Source(tmp_path)
        sha = src.head()
        src.commit("posts/2026-12-01-launch.md", "v2\n", "Edit the launch post")
        src.push()
        clone = src.checkout(sha)
        assert _refused(src.run(clone, sha))
        fetches = [c for c in src.git_calls() if c["argv"][:1] == ["fetch"]]
        assert len(fetches) == 1
        assert "+refs/heads/main:refs/pages-sync/main" in fetches[0]["argv"]
        for call in src.git_calls():
            assert not any(k.startswith("GIT_CONFIG_") and k not in {"GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM"}
                           for k in call["env"]), call["argv"]
            assert not any("extraheader" in a.lower() for a in call["argv"]), call["argv"]
            assert "PAGES_SYNC_TOKEN" not in call["env"]


class TestStaleRunGuardShape:
    """Where the stale-run guard sits and what it reads, off the workflow file (#320)."""

    def test_the_source_checkout_fetches_blobless_history_and_persists_nothing(self) -> None:
        with_ = _step(_SOURCE_CHECKOUT_NAME)["with"]
        assert with_["fetch-depth"] == 0
        assert with_["filter"] == "blob:none"
        assert with_["persist-credentials"] is False
        assert "ref" not in with_

    def test_it_runs_after_detect_and_before_the_token_the_clone_and_publish(self) -> None:
        names = [s.get("name") for s in _steps()]
        order = [
            _GUARD_NAME,
            _SOURCE_CHECKOUT_NAME,
            "Detect publishable posts",
            _STALE_NAME,
            "Preflight — require the Pages PAT",
            "Checkout Pages repo",
            _PUBLISH_NAME,
        ]
        assert [n for n in names if n in order] == order

    def test_its_condition_env_and_shell(self) -> None:
        step = _step(_STALE_NAME)
        assert step["if"] == _DETECT_IF
        assert step["env"] == {"DRY_RUN": _DRY_RUN_EXPR, "GIT_TERMINAL_PROMPT": "0"}
        assert step["working-directory"] == "source"
        for key in ("shell", "continue-on-error", "uses"):
            assert key not in step
        assert not re.search(r"\bsecrets\b", yaml.safe_dump(step))

    def test_it_compares_against_its_own_ref_never_a_remote_tracking_one(self) -> None:
        code = _code_lines(_step(_STALE_NAME)["run"])
        assert any("+refs/heads/main:refs/pages-sync/main" in line for line in code)
        assert not any("refs/remotes" in line or "origin/main" in line for line in code)
        # Every comparison names the guard's own ref.
        for command in ("merge-base --is-ancestor", "rev-list", "diff-tree -r --quiet"):
            lines = [line for line in code if f"git {command}" in line]
            assert lines and all("refs/pages-sync/main" in line for line in lines), command
        remote = [line for line in code if re.search(r"\bgit\s+(push|fetch|pull|ls-remote|clone)\b", line)]
        assert len(remote) == 1 and remote[0].startswith("git fetch ")
