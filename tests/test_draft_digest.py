"""Tests for the digest prompts and scripts/draft_digest.py (#312, D053, D054). No network."""

import importlib.util
import json
import string
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import anthropic

import src.digest.draft as draft_module
from src.digest.changes import DigestInputError
from src.digest.draft import (
    FRONTMATTER_KEYS,
    DigestPrompt,
    build_request,
    check_regeneration,
    load_prompt,
    read_frontmatter,
    reply_problem,
    request_sha256,
    resolve_recorded_path,
    worst_case_cost,
)
from src.labeling.config import worst_case_call_cost_usd
from src.digest.pack import render_pack
from src.labeling.config import labeling_model_spec
from src.labeling.messages import ApiReply, messages_request
from tests.test_digest_changes import make_pack

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("draft_digest", ROOT / "scripts" / "draft_digest.py")
draft_digest = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(draft_digest)

# The v0.1.0 text the owner approved for the back-issues; an in-place edit changes these and
# must be a new version instead (D053)
V0_1_0_SYSTEM_HASH = "5ee7d071bf4c"
V0_1_0_USER_HASH = "f47357c6ab9b"
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
# The last view-3 version. These tests build packs before schema 1.2, which view 4 (production
# from v0.3.1, #361, D067) refuses, so they name it rather than draft under production.
VIEW3 = "v0.2.3"


def _response(text="## This fortnight in numbers\n\nBody.", stop_reason="end_turn", category=None):
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=12000, output_tokens=3000),
        stop_reason=stop_reason,
        stop_details={"category": category} if category else None,
    )


def _client(response=None):
    client = mock.Mock()
    client.messages.create.return_value = response or _response()
    return client


@pytest.fixture
def packs(tmp_path):
    previous = make_pack(start="2026-11-05", end="2026-11-18")
    current = make_pack(start="2026-11-19", end="2026-12-02")
    prev_path, cur_path = tmp_path / "prev.json", tmp_path / "cur.json"
    prev_path.write_text(render_pack(previous), encoding="utf-8")
    cur_path.write_text(render_pack(current), encoding="utf-8")
    return prev_path, cur_path


def run(argv, client=None):
    """draft_digest.main under VIEW3 unless the call names a version or regenerates a draft."""
    if "--version" not in argv and "--from-draft" not in argv:
        argv = [*argv, "--version", VIEW3]
    client = client or _client()
    code = draft_digest.main(argv, client_factory=lambda: client, now=NOW, credentials=lambda: True)
    return code, client


class TestPromptV010:
    def test_v0_1_0_hashes_are_pinned(self):
        prompt = load_prompt("v0.1.0")
        assert (prompt.system_hash, prompt.user_hash) == (V0_1_0_SYSTEM_HASH, V0_1_0_USER_HASH)

    def test_the_version_pins_the_request_surface(self):
        prompt = load_prompt("v0.1.0")
        assert (prompt.model, prompt.max_tokens, prompt.effort) == ("claude-sonnet-5-5", 16000, "medium")

    def test_the_model_is_pinned_once(self):
        registry = json.loads((ROOT / "prompts" / "digest" / "registry.json").read_text())
        for entry in registry["versions"].values():
            assert "model_recommendations" not in entry

    def test_production_is_v0_3_1(self):
        # Promoted by the owner on the brand-section claim check's run over its drafts (#361, D067)
        assert load_prompt().version == "v0.3.1"

    def test_template_placeholders_are_the_declared_variables(self):
        prompt = load_prompt("v0.1.0")
        fields = {name for _, name, _, _ in string.Formatter().parse(prompt.user_template) if name}
        assert fields == set(prompt.user_variables)
        assert not [name for _, name, _, _ in string.Formatter().parse(prompt.system_template) if name]


class TestBuildRequest:
    def test_request_reads_the_prompts_pinned_surface_not_constants(self):
        # A prompt pinning another model, max_tokens and effort must reach the request as is
        base = load_prompt(VIEW3)
        other = DigestPrompt(**{**base.__dict__, "model": "claude-haiku-5-5", "max_tokens": 1234, "effort": "low"})
        request = build_request(other, make_pack(), None, 90)
        assert (request["model"], request["max_tokens"]) == ("claude-haiku-5-5", 1234)
        assert request["extra_body"] == {"output_config": {"effort": "low"}}

    @pytest.mark.parametrize(
        "declared",
        [("window_start", "window_end", "pack_json"), ("window_start", "window_end", "pack_json", "trend_changes_json", "extra")],
    )
    def test_declared_variables_must_be_exactly_the_supplied_ones(self, declared):
        prompt = DigestPrompt(**{**load_prompt(VIEW3).__dict__, "user_variables": declared})
        with pytest.raises(DigestInputError, match="declares user variables"):
            build_request(prompt, make_pack(), None, 90)

    def test_a_config_without_max_tokens_is_refused(self, tmp_path):
        (tmp_path / "v0.0.1").mkdir()
        (tmp_path / "registry.json").write_text(json.dumps({"production": "v0.0.1", "versions": {"v0.0.1": {}}}))
        (tmp_path / "v0.0.1" / "system.txt").write_text("s")
        (tmp_path / "v0.0.1" / "user.txt").write_text("u")
        (tmp_path / "v0.0.1" / "config.json").write_text(json.dumps({
            "system_prompt_file": "system.txt", "user_prompt_file": "user.txt",
            "model_config": {"model": "claude-sonnet-5-5"},
        }))
        with pytest.raises(DigestInputError, match="max_tokens"):
            load_prompt("v0.0.1", prompts_dir=tmp_path)

    def test_worst_case_is_the_full_output_bound(self):
        request = build_request(load_prompt(VIEW3), make_pack(), None, 90)
        chars = len(request["system"]) + len(request["messages"][0]["content"])
        assert worst_case_cost(request) == worst_case_call_cost_usd(chars, 0, 16000, "claude-sonnet-5-5")
        # Each extra output token is priced at the output rate ($10 per million on Sonnet 5.5)
        more = {**request, "max_tokens": 26000}
        assert worst_case_cost(more) - worst_case_cost(request) == pytest.approx(10000 * 10 / 1_000_000)

    def test_request_carries_the_pinned_surface_and_no_temperature(self):
        request = build_request(load_prompt(VIEW3), make_pack(), None, 90)
        assert request["model"] == "claude-sonnet-5-5"
        assert request["max_tokens"] == 16000
        assert request["extra_body"] == {"output_config": {"effort": "medium"}}
        assert "temperature" not in request

    def test_user_message_carries_the_prompt_view_and_changes(self):
        request = build_request(load_prompt("v0.1.0"), make_pack(), None, 90)
        user = request["messages"][0]["content"]
        assert "removed_pairs" not in user and "row_counts" not in user
        assert '"previous":null' in user
        assert "2026-11-05 to 2026-11-18" in user

    def test_the_request_hash_is_stable_and_input_sensitive(self):
        prompt = load_prompt(VIEW3)
        a = request_sha256(build_request(prompt, make_pack(), None, 90))
        assert a == request_sha256(build_request(prompt, make_pack(), None, 90))
        assert a != request_sha256(build_request(prompt, make_pack(min_n=4), None, 90))


class TestSharedRequestBuilder:
    """`messages_request`'s model-dependent surface (#312). The labeler's and the daily analysis's
    requests, which it now builds, are pinned in test_labeler.py, test_content_type.py and
    test_agent_llm_current_policy.py."""

    def test_a_sampling_model_gets_temperature_and_no_effort(self):
        params = messages_request(
            spec=labeling_model_spec("claude-haiku-4-5"), model="claude-haiku-4-5", max_tokens=10,
            system="s", user="u", temperature=0.0, effort="medium",
        )
        assert params == {
            "model": "claude-haiku-4-5", "max_tokens": 10, "system": "s",
            "messages": [{"role": "user", "content": "u"}], "temperature": 0.0,
        }

    def test_an_effort_model_gets_effort_and_schema_and_no_temperature(self):
        params = messages_request(
            spec=labeling_model_spec("claude-haiku-5-5"), model="claude-haiku-5-5", max_tokens=10,
            system="s", user="u", temperature=0.0, effort="low", reply_schema={"type": "object"},
        )
        assert "temperature" not in params
        assert params["extra_body"] == {
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}}}
        }


class TestReplyProblem:
    @pytest.mark.parametrize(
        "reply, needle",
        [
            (ApiReply("text", 1, 1, "max_tokens"), "max_tokens"),
            (ApiReply("", 1, 1, "refusal", "cyber"), "refused (category cyber)"),
            (ApiReply("partial", 1, 1, "refusal", "bio"), "refused"),
            (ApiReply("  \n", 1, 1, "end_turn"), "no text"),
        ],
    )
    def test_unusable_replies_are_named(self, reply, needle):
        assert needle in reply_problem(reply)

    def test_a_finished_reply_is_usable(self):
        assert reply_problem(ApiReply("body", 1, 1, "end_turn")) is None


class TestCli:
    def test_max_cost_is_required_for_a_paid_run(self, packs):
        with pytest.raises(SystemExit):
            draft_digest.parse_args(["--pack", str(packs[1])])
        with pytest.raises(SystemExit):
            draft_digest.parse_args(["--pack", str(packs[1]), "--max-cost", "0"])
        assert draft_digest.parse_args(["--pack", str(packs[1]), "--dry-run"]).dry_run

    def test_from_draft_takes_no_inputs_of_its_own(self, tmp_path):
        with pytest.raises(SystemExit):
            draft_digest.parse_args(["--from-draft", str(tmp_path / "d.md"), "--version", "v0.1.0", "--dry-run"])

    def test_dry_run_calls_nothing_and_writes_nothing(self, packs, tmp_path):
        out = tmp_path / "draft.raw.md"
        code, client = run(["--pack", str(packs[1]), "--dry-run", "-o", str(out)])
        assert code == 0
        client.messages.create.assert_not_called()
        assert not out.exists()

    def test_worst_case_over_the_cap_is_refused_before_any_call(self, packs, tmp_path):
        out = tmp_path / "draft.raw.md"
        code, client = run(["--pack", str(packs[1]), "--max-cost", "0.0001", "-o", str(out)])
        assert code == 1
        client.messages.create.assert_not_called()
        assert not out.exists()

    def test_a_draft_is_written_with_its_provenance(self, packs, tmp_path):
        prev, cur = packs
        out = tmp_path / "draft.raw.md"
        code, client = run(["--pack", str(cur), "--previous-pack", str(prev), "--max-cost", "1", "-o", str(out)])
        assert code == 0
        text = out.read_text()
        fields = read_frontmatter(text)
        assert list(fields) == list(FRONTMATTER_KEYS)
        cur_pack = json.loads(cur.read_text())
        assert fields["digest_pack_sha256"] == cur_pack["content_sha256"]
        assert fields["digest_previous_pack_sha256"] == json.loads(prev.read_text())["content_sha256"]
        assert fields["digest_model"] == "claude-sonnet-5-5"
        assert fields["digest_request_sha256"] == request_sha256(client.messages.create.call_args.kwargs)
        assert "## This fortnight in numbers" in text
        assert "*Methods.*" in text and "v0.2.3" in text.split("*Methods.*")[1]

    @pytest.mark.parametrize(
        "response",
        [_response(stop_reason="max_tokens"), _response(text="Partial body.", stop_reason="refusal", category="bio"), _response(text=" ")],
    )
    def test_an_unusable_reply_writes_nothing(self, packs, tmp_path, response):
        out = tmp_path / "draft.raw.md"
        code, _ = run(["--pack", str(packs[1]), "--max-cost", "1", "-o", str(out)], _client(response))
        assert code == 2
        assert not out.exists()

    def test_dry_run_reports_the_refusals_a_real_run_would_make(self, packs, tmp_path):
        out = tmp_path / "draft.raw.md"
        code, client = run(["--pack", str(packs[1]), "--dry-run", "--max-cost", "0.0001", "-o", str(out)])
        assert code == 1
        out.write_text("keep")
        code, _ = run(["--pack", str(packs[1]), "--dry-run", "-o", str(out)])
        assert code == 1 and out.read_text() == "keep"
        client.messages.create.assert_not_called()

    def test_a_missing_api_key_is_refused_before_the_call_and_in_a_dry_run(self, packs, tmp_path, capsys):
        out = tmp_path / "draft.raw.md"
        for extra in ([], ["--dry-run"]):
            client = _client()
            code = draft_digest.main(
                ["--pack", str(packs[1]), "--version", VIEW3, "--max-cost", "1", "-o", str(out), *extra],
                client_factory=lambda: client, now=NOW, credentials=lambda: False,
            )
            assert code == 1
            assert "no API key" in capsys.readouterr().err
            client.messages.create.assert_not_called()
            assert not out.exists()

    def test_the_credential_check_reads_the_key_setting(self, monkeypatch):
        import src.labeling.config as labeling_config

        # The settings object is frozen, so the module attribute is replaced
        monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
        monkeypatch.setattr(labeling_config, "labeling_settings", SimpleNamespace(anthropic_api_key=""))
        assert draft_digest.has_api_key() is False
        monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "token")
        assert draft_digest.has_api_key() is True
        monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN")
        monkeypatch.setattr(labeling_config, "labeling_settings", SimpleNamespace(anthropic_api_key="sk-test"))
        assert draft_digest.has_api_key() is True

    def test_an_api_error_has_its_own_exit_code_and_writes_nothing(self, packs, tmp_path):
        out = tmp_path / "draft.raw.md"
        client = _client()
        client.messages.create.side_effect = anthropic.RateLimitError("Rate limited", response=mock.MagicMock(), body={})
        code, _ = run(["--pack", str(packs[1]), "--max-cost", "1", "-o", str(out)], client)
        assert code == 3
        assert not out.exists()

    def test_a_failed_write_keeps_the_paid_reply_on_stderr(self, packs, tmp_path, capsys):
        out = tmp_path / "draft.raw.md"
        real = Path.write_text

        def failing(self, *a, **kw):
            if self == out:
                raise OSError("disk full")
            return real(self, *a, **kw)

        with mock.patch.object(Path, "write_text", failing):
            code, client = run(["--pack", str(packs[1]), "--max-cost", "1", "-o", str(out)])
        assert code == 4
        client.messages.create.assert_called_once()
        assert "Body." in capsys.readouterr().err

    def test_malformed_frontmatter_is_refused_not_a_traceback(self, packs, tmp_path):
        draft, _ = TestRegeneration().first_draft(packs, tmp_path)
        text = draft.read_text()
        bad = tmp_path / "bad.raw.md"
        bad.write_text(text.replace('digest_trend_days: 90', 'digest_trend_days: null'))
        code, client = run(["--from-draft", str(bad), "--max-cost", "1", "-o", str(tmp_path / "r.md")])
        assert code == 1
        client.messages.create.assert_not_called()

    @pytest.mark.parametrize("extra", [(), ("--dry-run",)])
    def test_a_footer_failure_is_refused_before_the_paid_call(self, packs, tmp_path, capsys, extra):
        # A pack the footer cannot be written from is refused before the call, so no reply is lost,
        # and a dry run reports it (the footer is written in the pre-call checks, #420, D080 §5)
        from tests.test_digest_changes import rehash

        pack = json.loads(packs[1].read_text())
        del pack["funnel"]["collected"]
        bad = tmp_path / "bad.json"
        bad.write_text(render_pack(rehash(pack)))
        client = _client()
        code, _ = run(["--pack", str(bad), "--max-cost", "1", "-o", str(tmp_path / "d.md"), *extra], client)
        assert code == 1 and not (tmp_path / "d.md").exists()
        client.messages.create.assert_not_called()
        assert "Refused: 'collected'" in capsys.readouterr().err

    def test_an_output_directory_that_cannot_be_made_is_refused_before_the_call(self, packs, tmp_path):
        blocker = tmp_path / "file"
        blocker.write_text("not a directory")
        code, client = run(["--pack", str(packs[1]), "--max-cost", "1", "-o", str(blocker / "sub" / "d.md")])
        assert code == 1
        client.messages.create.assert_not_called()

    def test_a_missing_output_directory_is_created(self, packs, tmp_path):
        out = tmp_path / "social" / "drafts" / "d.raw.md"
        code, _ = run(["--pack", str(packs[1]), "--max-cost", "1", "-o", str(out)])
        assert code == 0 and out.exists()

    def test_an_existing_draft_is_not_overwritten_without_force(self, packs, tmp_path):
        out = tmp_path / "draft.raw.md"
        out.write_text("keep")
        code, client = run(["--pack", str(packs[1]), "--max-cost", "1", "-o", str(out)])
        assert code == 1 and out.read_text() == "keep"
        client.messages.create.assert_not_called()


class TestRegeneration:
    """AC1: a draft regenerates from its frontmatter (same pack, version, model)."""

    def first_draft(self, packs, tmp_path):
        prev, cur = packs
        out = tmp_path / "draft.raw.md"
        code, client = run(["--pack", str(cur), "--previous-pack", str(prev), "--max-cost", "1", "-o", str(out)])
        assert code == 0
        return out, client.messages.create.call_args.kwargs

    def test_from_draft_sends_the_identical_request(self, packs, tmp_path):
        draft, first = self.first_draft(packs, tmp_path)
        regen = tmp_path / "regen.raw.md"
        code, client = run(["--from-draft", str(draft), "--max-cost", "1", "-o", str(regen)])
        assert code == 0
        assert client.messages.create.call_args.kwargs == first
        assert read_frontmatter(regen.read_text())["digest_request_sha256"] == request_sha256(first)

    def test_a_recorded_relative_path_resolves_against_the_repo_not_the_cwd(self):
        assert resolve_recorded_path("data/x.json") == draft_module.PROJECT_ROOT / "data" / "x.json"
        assert resolve_recorded_path("/abs/x.json") == Path("/abs/x.json")

    def test_packs_inside_the_repo_round_trip_from_another_cwd(self, tmp_path, monkeypatch):
        # Published packs live under the repo (data/digest_packs/), so the draft records them
        # repo-relative; regeneration must resolve them against the repo, whatever the cwd
        root = tmp_path / "repo"
        (root / "data").mkdir(parents=True)
        monkeypatch.setattr(draft_module, "PROJECT_ROOT", root)
        prev, cur = root / "data" / "prev.json", root / "data" / "cur.json"
        prev.write_text(render_pack(make_pack(start="2026-11-05", end="2026-11-18")))
        cur.write_text(render_pack(make_pack(start="2026-11-19", end="2026-12-02")))
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        out = tmp_path / "draft.raw.md"
        code, first = run(["--pack", str(cur), "--previous-pack", str(prev), "--max-cost", "1", "-o", str(out)])
        assert code == 0
        fields = read_frontmatter(out.read_text())
        assert (fields["digest_pack"], fields["digest_previous_pack"]) == ("data/cur.json", "data/prev.json")
        code, again = run(["--from-draft", str(out), "--max-cost", "1", "-o", str(tmp_path / "regen.md")])
        assert code == 0
        assert again.messages.create.call_args.kwargs == first.messages.create.call_args.kwargs

    def test_a_pack_rebuilt_with_other_data_is_refused(self, packs, tmp_path):
        draft, _ = self.first_draft(packs, tmp_path)
        packs[1].write_text(render_pack(make_pack(start="2026-11-19", end="2026-12-02", min_n=3,
                                                  brands={"Puma": {}})), encoding="utf-8")
        code, client = run(["--from-draft", str(draft), "--max-cost", "1", "-o", str(tmp_path / "r.md")])
        assert code == 1
        client.messages.create.assert_not_called()

    def test_a_prompt_edited_in_place_is_refused(self, packs, tmp_path):
        draft, request = self.first_draft(packs, tmp_path)
        fields = read_frontmatter(draft.read_text())
        prompt = load_prompt(VIEW3)
        edited = type(prompt)(**{**prompt.__dict__, "system_hash": "000000000000"})
        pack = json.loads(packs[1].read_text())
        previous = json.loads(packs[0].read_text())
        with pytest.raises(DigestInputError, match="digest_system_prompt_hash"):
            check_regeneration(fields, edited, pack, previous, request)

    def test_a_changed_request_is_refused_even_with_matching_hashes(self, packs, tmp_path):
        draft, request = self.first_draft(packs, tmp_path)
        fields = read_frontmatter(draft.read_text())
        pack = json.loads(packs[1].read_text())
        previous = json.loads(packs[0].read_text())
        with pytest.raises(DigestInputError, match="digest_request_sha256"):
            check_regeneration(fields, load_prompt(VIEW3), pack, previous, {**request, "max_tokens": 1})
