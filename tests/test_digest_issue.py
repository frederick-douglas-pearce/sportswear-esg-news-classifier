"""scripts/digest_issue.py: the predecessor pack from origin/main and the draft check (#313, D056)."""

import importlib.util
import json
import subprocess
from datetime import date
from pathlib import Path

import pytest

from src.digest.changes import DigestInputError
from src.digest.pack import render_pack, window_start
from tests.test_digest_changes import make_pack, rehash
from tests.test_draft_digest import NOW, _client, draft_digest

ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


digest_issue = _load("digest_issue")
build_digest_pack = _load("build_digest_pack")

BLOB = "100644 blob 0123456789abcdef0123456789abcdef01234567"


def _listing(*entries):
    return "".join(f"{meta}\t{path}\n" for meta, path in entries)


def _done(stdout=b"", returncode=0, stderr=b""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


class FakeGit:
    """Answers fetch, ls-tree and show from a dict of path -> bytes on main."""

    def __init__(self, files, fetch_ok=True, modes=None):
        self.files, self.fetch_ok, self.modes, self.calls = files, fetch_ok, modes or {}, []

    def __call__(self, args):
        self.calls.append(args)
        if args[0] == "fetch":
            return _done(returncode=0 if self.fetch_ok else 128, stderr=b"fatal: could not read from remote\n")
        if args[0] == "ls-tree":
            lines = [
                (f"{self.modes.get(p, '100644')} blob 0123456789abcdef0123456789abcdef01234567", p)
                for p in self.files
            ]
            lines.append(("040000 tree 0123456789abcdef0123456789abcdef01234567", "data/digest_packs/drafts"))
            return _done(_listing(*lines).encode())
        if args[0] == "show":
            return _done(self.files[args[1].split(":", 1)[1]])
        raise AssertionError(args)


def _published(end, start):
    return render_pack(make_pack(start=start, end=end)).encode("utf-8")


class TestSelectPredecessor:
    def test_latest_by_window_end_and_subtrees_ignored(self):
        listing = _listing(
            (BLOB, "data/digest_packs/2026-11-18.json"),
            (BLOB, "data/digest_packs/2026-12-02.json"),
            ("040000 tree 0123456789abcdef0123456789abcdef01234567", "data/digest_packs/drafts"),
            (BLOB, "data/digest_packs/README.md"),
        )
        assert digest_issue.select_predecessor(listing) == ("data/digest_packs/2026-12-02.json", "2026-12-02")

    def test_none_when_main_has_no_pack(self):
        assert digest_issue.select_predecessor("") is None

    def test_a_symlink_is_refused(self):
        listing = _listing(("120000 blob 0123456789abcdef0123456789abcdef01234567", "data/digest_packs/2026-12-02.json"))
        with pytest.raises(DigestInputError, match="not a regular file"):
            digest_issue.select_predecessor(listing)

    def test_a_badly_named_pack_is_refused(self):
        with pytest.raises(DigestInputError, match="not named"):
            digest_issue.select_predecessor(_listing((BLOB, "data/digest_packs/latest.json")))


class TestWindowStart:
    def test_the_pack_script_uses_the_shared_window_arithmetic(self):
        args = build_digest_pack.parse_args(["--end", "2026-11-14", "--days", "14"], now=NOW)
        assert args.start == window_start(date(2026, 11, 14), 14) == date(2026, 11, 1)


class TestPredecessor:
    def test_copies_the_latest_pack_and_reports_its_settings(self, tmp_path):
        data = _published("2026-12-02", "2026-11-19")
        git = FakeGit({"data/digest_packs/2026-11-18.json": _published("2026-11-18", "2026-11-05"),
                       "data/digest_packs/2026-12-02.json": data})
        found = digest_issue.predecessor(date(2026, 12, 16), 14, git=git, drafts_dir=tmp_path)
        assert found["path"] == tmp_path / "main-2026-12-02.json"
        assert found["path"].read_bytes() == data
        assert found["min_n"] == 3 and found["trend_days"] == [90]
        assert found["new_window_start"] == "2026-12-03"
        # An explicit refspec updates origin/main whatever the remote's configured refspec is
        assert git.calls[0] == ["fetch", "origin", "+refs/heads/main:refs/remotes/origin/main"]
        assert git.calls[1] == ["ls-tree", "origin/main", "data/digest_packs/"]

    def test_a_failed_fetch_refuses(self, tmp_path):
        git = FakeGit({"data/digest_packs/2026-12-02.json": _published("2026-12-02", "2026-11-19")}, fetch_ok=False)
        with pytest.raises(DigestInputError, match="fetch origin main failed: fatal"):
            digest_issue.predecessor(date(2026, 12, 16), 14, git=git, drafts_dir=tmp_path)
        assert [c[0] for c in git.calls] == ["fetch"]

    def test_an_overlapping_window_refuses(self, tmp_path):
        git = FakeGit({"data/digest_packs/2026-12-02.json": _published("2026-12-02", "2026-11-19")})
        with pytest.raises(DigestInputError, match="not before the current window's start 2026-12-02"):
            digest_issue.predecessor(date(2026, 12, 15), 14, git=git, drafts_dir=tmp_path)
        assert not list(tmp_path.iterdir())

    def test_a_pack_whose_window_disagrees_with_its_name_refuses(self, tmp_path):
        git = FakeGit({"data/digest_packs/2026-12-02.json": _published("2026-12-01", "2026-11-18")})
        with pytest.raises(DigestInputError, match="has window end '2026-12-01'"):
            digest_issue.predecessor(date(2026, 12, 16), 14, git=git, drafts_dir=tmp_path)

    def test_a_pack_failing_its_hash_refuses(self, tmp_path):
        pack = json.loads(_published("2026-12-02", "2026-11-19"))
        pack["funnel"]["collected"] += 1  # body changed, content_sha256 kept
        bad = json.dumps(pack).encode("utf-8")
        git = FakeGit({"data/digest_packs/2026-12-02.json": bad})
        with pytest.raises(DigestInputError, match="content_sha256"):
            digest_issue.predecessor(date(2026, 12, 16), 14, git=git, drafts_dir=tmp_path)

    def test_none_on_an_empty_main(self, tmp_path):
        assert digest_issue.predecessor(date(2026, 12, 16), 14, git=FakeGit({}), drafts_dir=tmp_path) is None

    def test_an_existing_copy_with_other_bytes_is_not_replaced(self, tmp_path):
        (tmp_path / "main-2026-12-02.json").write_bytes(b"{}")
        git = FakeGit({"data/digest_packs/2026-12-02.json": _published("2026-12-02", "2026-11-19")})
        with pytest.raises(DigestInputError, match="exists with other bytes"):
            digest_issue.predecessor(date(2026, 12, 16), 14, git=git, drafts_dir=tmp_path)
        assert (tmp_path / "main-2026-12-02.json").read_bytes() == b"{}"

    def test_cli_exit_codes(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setattr(digest_issue, "DRAFTS_DIR", tmp_path)
        assert digest_issue.main(["predecessor", "--end", "2026-12-16"], git=FakeGit({})) == 0
        assert "none" in capsys.readouterr().out
        assert digest_issue.main(["predecessor", "--end", "2026-12-16"], git=FakeGit({}, fetch_ok=False)) == 2


ARTICLE_URL = "https://example.com/nike"
OTHER_URL = "https://example.com/nike-ohio"


def _pack_with_article(start="2026-11-19", end="2026-12-02"):
    pack = make_pack(start=start, end=end)
    pack["articles"] = [{
        "id": "a1", "url": ARTICLE_URL, "title": "t", "source": "s",
        "brands": {"Nike": {"social": {"excerpts": ["Nike said it will cut 1,000 jobs"], "label_rows": 1, "sentiment": "negative"}}},
    }]
    return rehash(pack)


@pytest.fixture
def raw_draft(tmp_path):
    """A raw draft written by draft_digest.py over a pack with one article, quoting a body."""
    pack_path = tmp_path / "pack.json"
    pack_path.write_text(render_pack(_pack_with_article()), encoding="utf-8")

    def make(body, version="v0.2.3"):
        # A view-3 version: the pack predates schema 1.2, which view 4 (production, #361) refuses
        out = tmp_path / "draft.raw.md"
        out.unlink(missing_ok=True)
        code = draft_digest.main(
            ["--pack", str(pack_path), "--max-cost", "5", "-o", str(out), "--version", version],
            client_factory=lambda: _client(_response(body)), now=NOW, credentials=lambda: True,
        )
        assert code == 0
        return out, pack_path

    return make


def _response(text):
    from tests.test_draft_digest import _response as response
    return response(text)


class TestCheck:
    def test_clean_draft_exits_0(self, raw_draft, capsys):
        draft, _ = raw_draft(f'[Reuters reported]({ARTICLE_URL}) that Nike "will cut 1,000 jobs".')
        assert digest_issue.main(["check", "--draft", str(draft)]) == 0
        assert "Layout:" not in capsys.readouterr().out  # the tail check is view 4's (#335)

    def test_findings_exit_1(self, raw_draft, capsys):
        draft, _ = raw_draft(f'[Reuters reported]({ARTICLE_URL}) that the company "will cut 1,000 jobs".')
        assert digest_issue.main(["check", "--draft", str(draft)]) == 1
        assert "1 quote finding(s)" in capsys.readouterr().out

    def test_a_pack_other_than_the_recorded_one_is_refused(self, raw_draft, tmp_path):
        draft, _ = raw_draft("Body.")
        other = tmp_path / "other.json"
        other.write_text(render_pack(_pack_with_article(start="2026-11-20")), encoding="utf-8")
        assert digest_issue.main(["check", "--draft", str(draft), "--pack", str(other)]) == 2

    def _post(self, tmp_path, sha, body=None, crlf=False):
        body = body or f'[A]({ARTICLE_URL}) said Nike "will cut 1,000 jobs".'
        lines = ["---", "layout: post", 'title: "T"']
        if sha is not None:
            lines.append(f'digest_pack_sha256: "{sha}"')
        text = "\n".join(lines) + "\n---\n\n" + body + "\n"
        post = tmp_path / "post.md"
        post.write_bytes(text.replace("\n", "\r\n").encode() if crlf else text.encode())
        return post

    def test_a_post_with_yaml_frontmatter_needs_pack(self, raw_draft, tmp_path):
        _, pack_path = raw_draft("Body.")
        sha = json.loads(pack_path.read_text())["content_sha256"]
        post = self._post(tmp_path, sha)
        assert digest_issue.main(["check", "--draft", str(post)]) == 2
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 0

    def test_a_post_whose_recorded_hash_differs_from_the_pack_is_refused(self, raw_draft, tmp_path, capsys):
        _, pack_path = raw_draft("Body.")
        post = self._post(tmp_path, "0" * 64)
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 2
        assert "records digest_pack_sha256 " + "0" * 64 in capsys.readouterr().err

    def test_a_post_that_records_no_hash_is_refused(self, raw_draft, tmp_path, capsys):
        _, pack_path = raw_draft("Body.")
        post = self._post(tmp_path, None)
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 2
        assert "records no digest_pack_sha256" in capsys.readouterr().err

    def test_a_post_recording_the_hash_twice_is_refused(self, raw_draft, tmp_path, capsys):
        _, pack_path = raw_draft("Body.")
        sha = json.loads(pack_path.read_text())["content_sha256"]
        post = self._post(tmp_path, sha)
        text = post.read_text().replace("---\n\n", f'digest_pack_sha256: "{"0" * 64}"\n---\n\n', 1)
        post.write_text(text)
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 2
        assert "appears 2 times" in capsys.readouterr().err

    def test_a_crlf_raw_draft_is_read_like_lf(self, raw_draft, tmp_path):
        draft, _ = raw_draft(f'[Reuters reported]({ARTICLE_URL}) that Nike "will cut 1,000 jobs".')
        crlf = tmp_path / "crlf.raw.md"
        crlf.write_bytes(draft.read_text(encoding="utf-8").replace("\n", "\r\n").encode())
        assert digest_issue.main(["check", "--draft", str(crlf)]) == 0

    def test_a_post_with_liquid_in_its_body_is_a_finding(self, raw_draft, tmp_path, capsys):
        _, pack_path = raw_draft("Body.")
        sha = json.loads(pack_path.read_text())["content_sha256"]
        post = self._post(tmp_path, sha, body="Nike cut jobs {% include x.html %} this year.")
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 1
        out = capsys.readouterr().out
        assert "1 Jekyll syntax" in out and "SYNTAX (line 7) Liquid tag {%" in out

    def test_liquid_only_in_an_html_comment_is_a_finding(self, raw_draft, tmp_path, capsys):
        _, pack_path = raw_draft("Body.")
        sha = json.loads(pack_path.read_text())["content_sha256"]
        post = self._post(tmp_path, sha, body="<!-- {% include x.html %} -->\n\nNike cut jobs.")
        assert digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path)]) == 1
        assert "SYNTAX (line 7) Liquid tag {%" in capsys.readouterr().out

    def test_a_crlf_post_is_read_like_lf(self, raw_draft, tmp_path):
        _, pack_path = raw_draft("Body.")
        sha = json.loads(pack_path.read_text())["content_sha256"]
        assert digest_issue.main(["check", "--draft", str(self._post(tmp_path, sha, crlf=True)), "--pack", str(pack_path)]) == 0
        bad = self._post(tmp_path, "0" * 64, crlf=True)
        assert digest_issue.main(["check", "--draft", str(bad), "--pack", str(pack_path)]) == 2

    def test_write_input_writes_the_request_the_draft_was_made_from(self, raw_draft, tmp_path):
        draft, pack_path = raw_draft("Body.")
        target = tmp_path / "input.txt"
        assert digest_issue.main(["check", "--draft", str(draft), "--write-input", str(target)]) == 0
        text = target.read_text(encoding="utf-8")
        assert ARTICLE_URL in text and "2026-11-19" in text

    def test_write_input_carries_the_recorded_versions_system_prompt_and_user_message(self, raw_draft, tmp_path):
        # The claim-check reader needs the rules to tell wording they require from a claim, and the
        # rules are the draft's recorded version's, not production's (v0.2.2 is not production)
        from src.digest.changes import load_pack
        from src.digest.draft import build_request, load_prompt

        draft, pack_path = raw_draft("Body.", version="v0.2.2")
        target = tmp_path / "input.txt"
        assert digest_issue.main(["check", "--draft", str(draft), "--write-input", str(target)]) == 0
        text = target.read_text(encoding="utf-8")
        recorded, production = load_prompt("v0.2.2"), load_prompt()
        assert recorded.version != production.version
        assert recorded.system_template != production.system_template
        request = build_request(recorded, load_pack(pack_path), None, 90)
        assert text == (
            f"<system_prompt>\n{recorded.system_template}\n</system_prompt>\n\n"
            f"<user_message>\n{request['messages'][0]['content']}\n</user_message>\n"
        )
        assert production.system_template not in text

    def test_write_input_of_a_view_3_draft_carries_the_excerpt_marks(self, raw_draft, tmp_path):
        draft, _ = raw_draft("Body.", version="v0.2.2")
        target = tmp_path / "input.txt"
        assert digest_issue.main(["check", "--draft", str(draft), "--write-input", str(target)]) == 0
        text = target.read_text(encoding="utf-8")
        assert '"names_brand":true' in text.replace(" ", "")

    def test_write_input_refuses_when_the_draft_no_longer_regenerates(self, raw_draft, tmp_path):
        draft, _ = raw_draft("Body.")
        text = draft.read_text(encoding="utf-8")
        assert 'digest_request_sha256: "' in text
        tampered = tmp_path / "tampered.raw.md"
        tampered.write_text(text.replace('digest_request_sha256: "', 'digest_request_sha256: "0'), encoding="utf-8")
        assert digest_issue.main(["check", "--draft", str(tampered), "--write-input", str(tmp_path / "x.txt")]) == 2
        assert not (tmp_path / "x.txt").exists()

    def test_context_reads_nothing_when_no_quote_is_flagged(self, raw_draft, capsys):
        draft, _ = raw_draft(f'[Reuters reported]({ARTICLE_URL}) that Nike "will cut 1,000 jobs".')
        calls = []

        def fetch(ids):
            calls.append(ids)
            return {}

        assert digest_issue.check(draft, None, None, context=True, fetch=fetch) == 0
        assert calls == []
        assert "(none)" in capsys.readouterr().out

    def test_context_reads_the_article_of_each_flagged_quote(self, tmp_path, capsys):
        pack = _pack_with_article()
        pack["articles"][0]["brands"]["Nike"]["social"]["excerpts"] = ["The company will cut 1,000 jobs"]
        pack = rehash(pack)
        pack_path = tmp_path / "flagged.json"
        pack_path.write_text(render_pack(pack), encoding="utf-8")
        post = self._post(tmp_path, pack["content_sha256"])
        calls = []

        def fetch(ids):
            calls.append(ids)
            return {"a1": "Nike reported results.\n\nThe company will cut 1,000 jobs."}

        assert digest_issue.check(post, pack_path, None, context=True, fetch=fetch) == 1
        out = capsys.readouterr().out
        assert calls == [["a1"]]
        assert "nearest mention of Nike: 'Nike'" in out and "another paragraph" in out

    def _two_article_pack(self, tmp_path):
        pack = _pack_with_article()
        pack["articles"].append({
            "id": "a2", "url": OTHER_URL, "title": "t", "source": "s",
            "brands": {"Nike": {"social": {"excerpts": ["Nike will open four new stores in Ohio"], "label_rows": 1, "sentiment": "positive"}}},
        })
        pack = rehash(pack)
        path = tmp_path / "two.json"
        path.write_text(render_pack(pack), encoding="utf-8")
        return pack, path

    def test_context_also_covers_a_quote_matched_only_in_an_unlinked_article(self, tmp_path, capsys):
        pack, pack_path = self._two_article_pack(tmp_path)
        post = self._post(tmp_path, pack["content_sha256"], body=f'[A]({ARTICLE_URL}) said Nike "will open four new stores in Ohio".')
        calls = []

        def fetch(ids):
            calls.append(ids)
            return {"a2": "Nike will open four new stores in Ohio."}

        assert digest_issue.check(post, pack_path, None, context=True, fetch=fetch) == 1
        assert calls == [["a2"]]
        assert "nearest mention of Nike" in capsys.readouterr().out

    def test_context_shows_nothing_for_an_unmatched_quote(self, tmp_path, capsys):
        pack, pack_path = self._two_article_pack(tmp_path)
        post = self._post(tmp_path, pack["content_sha256"], body=f'[A]({ARTICLE_URL}) said Nike "plans a new campus in Texas soon".')
        calls = []
        assert digest_issue.check(post, pack_path, None, context=True, fetch=lambda ids: calls.append(ids) or {}) == 1
        assert calls == []

    def test_a_database_error_under_context_is_a_refusal(self, raw_draft, tmp_path, monkeypatch, capsys):
        from sqlalchemy.exc import OperationalError

        pack = _pack_with_article()
        pack["articles"][0]["brands"]["Nike"]["social"]["excerpts"] = ["The company will cut 1,000 jobs"]
        pack = rehash(pack)
        pack_path = tmp_path / "flagged.json"
        pack_path.write_text(render_pack(pack), encoding="utf-8")
        post = self._post(tmp_path, pack["content_sha256"])

        def broken(ids):
            raise OperationalError("SELECT", {}, Exception("connection refused"))

        monkeypatch.setattr(digest_issue, "fetch_article_text", broken)
        code = digest_issue.main(["check", "--draft", str(post), "--pack", str(pack_path), "--context"])
        assert code == digest_issue.EXIT_REFUSED != digest_issue.EXIT_FINDINGS
        assert "connection refused" in capsys.readouterr().err

    def test_write_input_never_replaces_an_existing_file(self, raw_draft, tmp_path):
        draft, _ = raw_draft("Body.")
        before = draft.read_bytes()
        assert digest_issue.main(["check", "--draft", str(draft), "--write-input", str(draft)]) == 2
        assert draft.read_bytes() == before
        other = tmp_path / "existing.txt"
        other.write_text("keep")
        assert digest_issue.main(["check", "--draft", str(draft), "--write-input", str(other)]) == 2
        assert other.read_text() == "keep"
