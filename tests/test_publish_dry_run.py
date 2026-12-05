"""`pages-sync`'s `detect` step on an empty `posts/`, and `publish-to-pages.py --dry-run` on a fixture post (#310).

Two different things run, so two different checks:

* **Empty `posts/`.** The publisher takes one or more posts on its command line, so on
  an empty `posts/` it is never called: the workflow's `detect` step finds no dated
  post, and every later step is gated on what it found. `TestDetectStep` runs that
  step's script, as committed, against a `posts/` holding only `README.md` and against
  one holding a dated post, and pins the gate on every later step.
* **A fixture post.** `TestPublisherCli` runs the publisher's own `--dry-run` flag as a
  subprocess on the frontmatter contract's control post
  (`tests/test_posts_frontmatter.py`'s `_GOOD`) with its OG card, and checks that it
  plans the post and the card and writes nothing. `TestEnableMathReachesTheSite` checks
  that the planned post keeps `enable_math: false` (#344). The `pages-sync` workflow does not
  use this flag: its dry run transforms into the Pages checkout and stops before
  committing, which `tests/test_pages_sync_guard.py`'s
  `test_publish_exits_on_dry_run_before_it_commits_or_pushes` pins.

The publisher resolves `og_card_source` against the directory above its own
`tooling/`, so the CLI test copies the script's bytes into a throwaway tree rather
than writing a fixture post into this repository.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "pages-sync.yml"
_PUBLISHER = _REPO_ROOT / "tooling" / "publish-to-pages.py"

_spec = importlib.util.spec_from_file_location(
    "posts_contract_for_dry_run", _REPO_ROOT / "tests" / "test_posts_frontmatter.py"
)
assert _spec is not None and _spec.loader is not None
_contract = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_contract)

_POST = _contract._GOOD
_STEM = _contract._GOOD_STEM
_CARD_REL = "posts/images/sustainability-review-launch/og-card.png"


_FOUND = "${{ steps.detect.outputs.found == 'true' }}"


def _steps() -> list[dict]:
    return yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["sync"]["steps"]


def _detect_script() -> str:
    matches = [s for s in _steps() if s.get("id") == "detect"]
    assert len(matches) == 1
    return matches[0]["run"]


def _run_detect(source: Path, tmp_path: Path) -> tuple[subprocess.CompletedProcess, str]:
    output = tmp_path / "github_output"
    output.write_text("")
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "GITHUB_OUTPUT": str(output)}
    result = subprocess.run(
        ["bash", "-e", "-c", _detect_script()],
        cwd=source, env=env, capture_output=True, text=True, timeout=30,
    )
    return result, output.read_text()


class TestDetectStep:
    def test_an_empty_posts_dir_finds_nothing_and_passes(self, tmp_path: Path) -> None:
        source = tmp_path / "source"
        (source / "posts").mkdir(parents=True)
        (source / "posts" / "README.md").write_text("# not a post\n")
        result, output = _run_detect(source, tmp_path)
        assert result.returncode == 0, result.stderr
        assert output.strip() == "found=false"

    def test_a_dated_post_is_found(self, tmp_path: Path) -> None:
        source = tmp_path / "source"
        (source / "posts").mkdir(parents=True)
        (source / "posts" / f"{_STEM}.md").write_text(_POST)
        result, output = _run_detect(source, tmp_path)
        assert result.returncode == 0, result.stderr
        assert output.strip() == "found=true"

    def test_every_step_after_detect_is_gated_on_a_found_post(self) -> None:
        # With no dated post nothing after `detect` runs: not the PAT preflight, not
        # the Pages checkout, not the publish. An ungated preflight would turn main
        # red on a push that only touched posts/README.md.
        steps = _steps()
        index = next(i for i, s in enumerate(steps) if s.get("id") == "detect")
        later = steps[index + 1 :]
        assert later, "expected steps after detect"
        for step in later:
            assert step.get("if") == _FOUND, step.get("name")


class TestPublisherCli:
    def _tree(self, tmp_path: Path) -> tuple[Path, Path, Path, Path]:
        source = tmp_path / "source"
        (source / "tooling").mkdir(parents=True)
        shutil.copyfile(_PUBLISHER, source / "tooling" / "publish-to-pages.py")
        post = source / "posts" / f"{_STEM}.md"
        post.parent.mkdir(parents=True)
        post.write_text(_POST)
        card = source / _CARD_REL
        card.parent.mkdir(parents=True)
        card.write_bytes(b"\x89PNG\r\n\x1a\nfixture")
        pages = tmp_path / "pages"
        posts_dir, assets_dir = pages / "_posts", pages / "assets" / "img"
        posts_dir.mkdir(parents=True)
        assets_dir.mkdir(parents=True)
        return source, post, posts_dir, assets_dir

    def test_dry_run_plans_the_post_and_card_and_writes_nothing(self, tmp_path: Path) -> None:
        source, post, posts_dir, assets_dir = self._tree(tmp_path)
        assert f"og_card_source: {_CARD_REL}" in _POST  # fixture and card agree
        result = subprocess.run(
            [
                sys.executable, str(source / "tooling" / "publish-to-pages.py"), str(post),
                "--posts-dir", str(posts_dir), "--assets-dir", str(assets_dir),
                "--source-repo", "sportswear-esg-news-classifier", "--dry-run",
            ],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 0, result.stderr
        assert "[dry-run]" in result.stdout
        assert f"{_STEM}.md" in result.stdout
        assert "sustainability-review-launch-og.png" in result.stdout
        assert list(posts_dir.iterdir()) == []
        assert list(assets_dir.iterdir()) == []


# The bytes the site should receive for the fixture post (#344, D059): the post minus the
# three fields stripped on publish, written out here rather than derived from DROP_FIELDS or
# transform_bytes, so the check does not restate the code under test. `enable_math: false`
# must survive: it is what keeps MathJax off on the site.
_STRIPPED_ON_PUBLISH = (
    f"og_card_source: {_CARD_REL}\n",
    "humanizer_pass: v3.0.0\n",
    "claims_verified: 2026-12-15\n",
)


def _expected_published() -> str:
    out = _POST
    for line in _STRIPPED_ON_PUBLISH:
        assert line in out, f"fixture drifted; {line!r} no longer present"
        out = out.replace(line, "", 1)
    return out


class TestEnableMathReachesTheSite:
    """The publisher carries `enable_math: false` through to the site (#344)."""

    _tree = TestPublisherCli._tree

    def test_dry_run_reports_the_post_unchanged_against_bytes_with_the_field(
        self, tmp_path: Path
    ) -> None:
        # `--dry-run` compares the planned bytes with the target byte for byte, so a seeded
        # target holding the expected bytes reads `unchanged` only if the publisher planned
        # exactly those bytes, `enable_math: false` included.
        source, post, posts_dir, assets_dir = self._tree(tmp_path)
        expected = _expected_published()
        assert "\nenable_math: false\n" in expected
        dest = posts_dir / f"{_STEM}.md"
        dest.write_text(expected)
        result = subprocess.run(
            [
                sys.executable, str(source / "tooling" / "publish-to-pages.py"), str(post),
                "--posts-dir", str(posts_dir), "--assets-dir", str(assets_dir),
                "--source-repo", "sportswear-esg-news-classifier", "--dry-run",
            ],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 0, result.stderr
        assert f"[dry-run] post  unchanged {dest}" in result.stdout, result.stdout
        assert dest.read_text() == expected
        assert list(assets_dir.iterdir()) == []

    def test_a_target_without_the_field_reads_changed(self, tmp_path, capsys) -> None:
        # The negative control for the test above: the comparison must see the field. Run
        # in-process, from the copy in the throwaway tree (the publisher resolves the card
        # against its own location), because on the CLI a differing seed reaches the
        # shared-namespace guard, which needs a git checkout of the Pages repo.
        source, post, posts_dir, assets_dir = self._tree(tmp_path)
        spec = importlib.util.spec_from_file_location(
            "publisher_in_tree", source / "tooling" / "publish-to-pages.py"
        )
        assert spec is not None and spec.loader is not None
        publisher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(publisher)
        expected = _expected_published()
        dest = posts_dir / f"{_STEM}.md"
        dest.write_text(expected.replace("enable_math: false\n", "", 1))
        assert dest.read_text() != expected
        rc = publisher.run(
            [post], posts_dir, assets_dir, dry_run=True,
            source_repo="sportswear-esg-news-classifier",
            pages_owner=lambda _dest: "sportswear-esg-news-classifier",
        )
        assert rc == 0
        assert f"[dry-run] post  CHANGED   {dest}" in capsys.readouterr().out
        assert "enable_math" not in dest.read_text()
