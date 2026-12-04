"""Tests for the digest prompt v0.1.0 and scripts/draft_digest.py (#312, D053). No network."""

import importlib.util
import json
import string
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from src.digest.changes import DigestInputError
from src.digest.draft import (
    FRONTMATTER_KEYS,
    build_request,
    check_regeneration,
    load_prompt,
    read_frontmatter,
    reply_problem,
    request_sha256,
)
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
V0_1_0_SYSTEM_HASH = "c9ffd3c56547"
V0_1_0_USER_HASH = "f47357c6ab9b"
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)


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
    client = client or _client()
    code = draft_digest.main(argv, client_factory=lambda: client, now=NOW)
    return code, client


class TestPromptV010:
    def test_the_registry_production_is_v0_1_0_with_hashes_pinned(self):
        prompt = load_prompt()
        assert prompt.version == "v0.1.0"
        assert (prompt.system_hash, prompt.user_hash) == (V0_1_0_SYSTEM_HASH, V0_1_0_USER_HASH)

    def test_the_version_pins_the_request_surface(self):
        prompt = load_prompt("v0.1.0")
        assert (prompt.model, prompt.max_tokens, prompt.effort) == ("claude-sonnet-5-5", 16000, "medium")

    def test_the_model_is_pinned_once(self):
        registry = json.loads((ROOT / "prompts" / "digest" / "registry.json").read_text())
        assert "model_recommendations" not in registry["versions"]["v0.1.0"]

    def test_template_placeholders_are_the_declared_variables(self):
        prompt = load_prompt("v0.1.0")
        fields = {name for _, name, _, _ in string.Formatter().parse(prompt.user_template) if name}
        assert fields == set(prompt.user_variables)
        assert not [name for _, name, _, _ in string.Formatter().parse(prompt.system_template) if name]


class TestBuildRequest:
    def test_request_carries_the_pinned_surface_and_no_temperature(self):
        request = build_request(load_prompt(), make_pack(), None, 90)
        assert request["model"] == "claude-sonnet-5-5"
        assert request["max_tokens"] == 16000
        assert request["extra_body"] == {"output_config": {"effort": "medium"}}
        assert "temperature" not in request

    def test_user_message_carries_the_prompt_view_and_changes(self):
        request = build_request(load_prompt(), make_pack(), None, 90)
        user = request["messages"][0]["content"]
        assert "removed_pairs" not in user and "row_counts" not in user
        assert '"previous":null' in user
        assert "2026-11-05 to 2026-11-18" in user

    def test_the_request_hash_is_stable_and_input_sensitive(self):
        prompt = load_prompt()
        a = request_sha256(build_request(prompt, make_pack(), None, 90))
        assert a == request_sha256(build_request(prompt, make_pack(), None, 90))
        assert a != request_sha256(build_request(prompt, make_pack(min_n=4), None, 90))


class TestSharedRequestBuilder:
    """The labeler's and the analysis's requests are built by the same function (#312)."""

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
        assert "*Methods.*" in text and "v0.1.0" in text.split("*Methods.*")[1]

    @pytest.mark.parametrize(
        "response",
        [_response(stop_reason="max_tokens"), _response(text="", stop_reason="refusal", category="bio"), _response(text=" ")],
    )
    def test_an_unusable_reply_writes_nothing(self, packs, tmp_path, response):
        out = tmp_path / "draft.raw.md"
        code, _ = run(["--pack", str(packs[1]), "--max-cost", "1", "-o", str(out)], _client(response))
        assert code == 2
        assert not out.exists()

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
        prompt = load_prompt()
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
            check_regeneration(fields, load_prompt(), pack, previous, {**request, "max_tokens": 1})
