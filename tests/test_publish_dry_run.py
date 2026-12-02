"""A `pages-sync` dry run works on an empty `posts/` and on a fixture post (#310).

Two different things run, so two different checks:

* **Empty `posts/`.** The publisher takes one or more posts on its command line, so on
  an empty `posts/` it is never called: the workflow's `detect` step finds no dated
  post and every later step is skipped. `TestDetectStep` runs that step's script, as
  committed, against a `posts/` holding only `README.md` and against one holding a
  dated post.
* **A fixture post.** `TestPublisherCli` runs `tooling/publish-to-pages.py --dry-run`
  as a subprocess, the way the workflow does, on the frontmatter contract's own
  control post (`tests/test_posts_frontmatter.py`'s `_GOOD`) with its OG card, and
  checks that it plans the post and the card and writes nothing.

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


def _detect_script() -> str:
    steps = yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))["jobs"]["sync"]["steps"]
    matches = [s for s in steps if s.get("id") == "detect"]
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

    def test_this_repos_posts_dir_has_no_dated_post_yet(self) -> None:
        # #310 ships the machinery with no post: pages-sync stays inert on merge.
        # Delete this test with the first dated post.
        assert sorted((_REPO_ROOT / "posts").glob("[0-9][0-9][0-9][0-9]-*.md")) == []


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
