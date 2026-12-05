"""Draft one Sportswear Sustainability Review issue from its pack with a pinned prompt (#312, D053).

A digest prompt version pins its model, max_tokens and effort in its ``config.json``; the draft
cannot override them, so a version names one request surface. It also selects the view the
request is built from (``"view"`` in its ``config.json``, D054): the trend changes since the
previous issue (view 1, v0.1.0), the trend window's current levels (view 2), or those levels with
each excerpt marked by whether it names its brand (view 3, v0.2.2). The request's sha256
(``digest_request_sha256``) is recorded in the draft's frontmatter beside the version, the model
and both packs' ``content_sha256``. Regenerating a draft rebuilds the request from that
frontmatter and refuses any hash that no longer matches: a pack rebuilt with other data, or a
prompt file edited in place.

Everything here is pure except ``load_prompt`` (reads the prompt files) and the file helpers;
the API call is the script's (``scripts/draft_digest.py``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.digest.changes import (
    DigestInputError,
    prompt_view,
    prompt_view_v2,
    prompt_view_v3,
    trend_changes,
    trend_levels,
)
from src.digest.pack import canonical_json
from src.labeling.config import labeling_model_spec, worst_case_call_cost_usd
from src.labeling.messages import ApiReply, messages_request
from src.labeling.prompt_manager import PromptManager, PromptVersion

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DIGEST_PROMPTS_DIR = PROJECT_ROOT / "prompts" / "digest"
DRAFTS_DIR = PROJECT_ROOT / "social" / "drafts"

ESG_NEWS_URL = "https://frederick-douglas-pearce.github.io/esg-news/"
REPO_URL = "https://github.com/frederick-douglas-pearce/sportswear-esg-news-classifier"

# The frontmatter keys a raw draft carries, in the order they are written
FRONTMATTER_KEYS = (
    "digest_prompt_version",
    "digest_model",
    "digest_pack",
    "digest_pack_sha256",
    "digest_previous_pack",
    "digest_previous_pack_sha256",
    "digest_trend_days",
    "digest_min_n",
    "digest_system_prompt_hash",
    "digest_user_prompt_hash",
    "digest_request_sha256",
    "generated_at",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "stop_reason",
)
NONE = "none"


@dataclass(frozen=True)
class DigestPrompt:
    version: str
    system_template: str
    user_template: str
    system_hash: str
    user_hash: str
    model: str
    max_tokens: int
    effort: str | None
    user_variables: tuple[str, ...]
    # What the version reads from the packs (D054, D057): 1 = trend changes (v0.1.0), 2 = trend
    # levels, 3 = trend levels with excerpts marked by whether they name their brand
    view: int = 1
    # Views 2 and 3: the labeled articles a brand needs for its ESG share to be stated
    share_min_labeled: int | None = None


def load_prompt(version: str | None = None, prompts_dir: Path = DIGEST_PROMPTS_DIR) -> DigestPrompt:
    """A digest prompt version, with the request surface its ``config.json`` pins."""
    manager = PromptManager(prompts_dir=prompts_dir)
    loaded: PromptVersion = manager.load_version(version)
    config = json.loads((prompts_dir / loaded.version / "config.json").read_text(encoding="utf-8"))
    model_config = loaded.model_config
    for key in ("model", "max_tokens"):
        if key not in model_config:
            raise DigestInputError(f"digest prompt {loaded.version} pins no {key} in config.json")
    view = config.get("view", 1)
    if type(view) is not int or view not in VIEWS:
        raise DigestInputError(
            f"digest prompt {loaded.version} declares view {view!r}; this draft reads {sorted(VIEWS)}"
        )
    share_min_labeled = config.get("share_min_labeled")
    if view in (2, 3) and (
        isinstance(share_min_labeled, bool) or not isinstance(share_min_labeled, int) or share_min_labeled < 1
    ):
        raise DigestInputError(
            f"digest prompt {loaded.version} (view {view}) needs a positive integer share_min_labeled in config.json"
        )
    return DigestPrompt(
        version=loaded.version,
        system_template=loaded.system_prompt,
        user_template=loaded.user_prompt,
        system_hash=loaded.system_prompt_hash,
        user_hash=loaded.user_prompt_hash,
        model=model_config["model"],
        max_tokens=int(model_config["max_tokens"]),
        effort=model_config.get("effort"),
        user_variables=tuple(config.get("variables", {}).get("user", [])),
        view=view,
        share_min_labeled=share_min_labeled,
    )


def build_request(
    prompt: DigestPrompt,
    pack: dict[str, Any],
    previous: dict[str, Any] | None,
    trend_days: int,
) -> dict[str, Any]:
    """The Messages API request for one draft: the prompt over the values its view supplies."""
    values = VIEWS[prompt.view](prompt, pack, previous, trend_days)
    if set(values) != set(prompt.user_variables):
        raise DigestInputError(
            f"digest prompt {prompt.version} declares user variables {sorted(prompt.user_variables)}, "
            f"the draft supplies {sorted(values)}"
        )
    return messages_request(
        spec=labeling_model_spec(prompt.model),
        model=prompt.model,
        max_tokens=prompt.max_tokens,
        system=prompt.system_template,
        user=prompt.user_template.format(**values),
        effort=prompt.effort,
    )


def _view_1_values(
    prompt: DigestPrompt, pack: dict[str, Any], previous: dict[str, Any] | None, trend_days: int
) -> dict[str, str]:
    """View 1 (v0.1.0): the pack view and the trend changes since the previous issue (D053)."""
    changes = trend_changes(previous, pack, trend_days)
    return {
        "window_start": pack["window"]["start"],
        "window_end": pack["window"]["end"],
        "pack_json": canonical_json(prompt_view(pack, trend_days)),
        "trend_changes_json": canonical_json(changes),
    }


def _view_2_values(
    prompt: DigestPrompt, pack: dict[str, Any], previous: dict[str, Any] | None, trend_days: int
) -> dict[str, str]:
    """View 2: the pack view without raw trend counts, and the trend window's levels (D054)."""
    levels = trend_levels(previous, pack, trend_days, prompt.share_min_labeled)
    return {
        "window_start": pack["window"]["start"],
        "window_end": pack["window"]["end"],
        "pack_json": canonical_json(prompt_view_v2(pack, trend_days)),
        "trend_levels_json": canonical_json(levels),
    }


def _view_3_values(
    prompt: DigestPrompt, pack: dict[str, Any], previous: dict[str, Any] | None, trend_days: int
) -> dict[str, str]:
    """View 3: view 2 with each excerpt marked by whether it names its brand (D057)."""
    levels = trend_levels(previous, pack, trend_days, prompt.share_min_labeled)
    return {
        "window_start": pack["window"]["start"],
        "window_end": pack["window"]["end"],
        "pack_json": canonical_json(prompt_view_v3(pack, trend_days)),
        "trend_levels_json": canonical_json(levels),
    }


# Each view supplies every value its versions' user template reads (D054); a version selects
# one with "view" in its config.json (absent = 1)
VIEWS = {1: _view_1_values, 2: _view_2_values, 3: _view_3_values}


def request_sha256(request: dict[str, Any]) -> str:
    """The sha256 of the request in canonical form (sorted keys, no whitespace)."""
    text = json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def worst_case_cost(request: dict[str, Any]) -> float:
    """An upper bound on the request's cost: every input character at the model's fewest
    characters per token, and a full ``max_tokens`` of output."""
    prompt_chars = len(request["system"]) + sum(len(m["content"]) for m in request["messages"])
    return worst_case_call_cost_usd(prompt_chars, 0, request["max_tokens"], request["model"])


def reply_problem(reply: ApiReply) -> str | None:
    """Why a reply cannot be written as a draft, or None when it can."""
    if reply.stop_reason == "refusal":
        return f"the model refused (category {reply.refusal_category or 'unknown'})"
    if reply.stop_reason == "max_tokens":
        return "the reply was cut off at max_tokens"
    if not reply.text.strip():
        return f"the reply has no text (stop_reason {reply.stop_reason})"
    return None


def _versions_text(versions: list[str]) -> str:
    return ", ".join(versions) if versions else "no recorded version"


def methods_footer(pack: dict[str, Any], prompt: DigestPrompt, trend_days: int) -> str:
    """The methods footer, written from the pack rather than by the model.

    It names the labeling prompt versions behind the issue's window and, separately, behind the
    trend table in use, since the longer window's labels can span more versions (D054).
    """
    window = pack["window"]
    versions = pack.get("provenance", {}).get("prompt_versions", {}).get("versions", [])
    labeling = _versions_text(versions)
    trend = pack["trends"][str(trend_days)]
    trend_labeling = _versions_text((trend.get("prompt_versions") or {}).get("versions") or [])
    return (
        "---\n\n"
        f"*Methods.* This issue covers articles published {window['start']} to {window['end']} "
        f"(UTC). The pipeline collected {pack['funnel']['collected']} articles that mention a "
        f"tracked brand and labeled {pack['dedup']['after']} as ESG news after removing "
        "near-duplicate stories. Collection uses GDELT and NewsData.io with brand-name queries, "
        "so this is a sample of the coverage, not all of it. Categories and sentiment are labels "
        f"a language model assigned (labeling prompt {labeling} in this window; {trend_labeling} "
        f"across the {trend['days']}-day trend window), not judgments of the brands. "
        f"This draft was written by {prompt.model} under digest prompt {prompt.version} from data "
        f"pack `{pack['content_sha256'][:12]}`. "
        f"[Live feed]({ESG_NEWS_URL}) · [Source]({REPO_URL})\n"
    )


def _frontmatter_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def render_draft(frontmatter: dict[str, Any], body: str, footer: str) -> str:
    """The raw draft file: upstream-only frontmatter, the model's text verbatim, the footer."""
    missing = [k for k in FRONTMATTER_KEYS if k not in frontmatter]
    if missing:
        raise ValueError(f"draft frontmatter is missing {missing}")
    lines = [f"{key}: {_frontmatter_value(frontmatter[key])}" for key in FRONTMATTER_KEYS]
    return "---\n" + "\n".join(lines) + "\n---\n\n" + body.rstrip() + "\n\n" + footer


def read_frontmatter(text: str) -> dict[str, Any]:
    """The frontmatter ``render_draft`` wrote (JSON scalars, one per line)."""
    if not text.startswith("---\n"):
        raise DigestInputError("draft has no frontmatter")
    end = text.find("\n---\n", 4)
    if end < 0:
        raise DigestInputError("draft frontmatter is not closed")
    fields: dict[str, Any] = {}
    for line in text[4:end].splitlines():
        key, sep, raw = line.partition(":")
        if not sep:
            raise DigestInputError(f"malformed frontmatter line {line!r}")
        try:
            fields[key.strip()] = json.loads(raw.strip())
        except json.JSONDecodeError as e:
            raise DigestInputError(f"frontmatter {key.strip()!r} is not a JSON scalar") from e
    return fields


def display_path(path: Path) -> str:
    """A path as the frontmatter records it: repo-relative when inside the repository."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def resolve_recorded_path(recorded: str) -> Path:
    path = Path(recorded)
    return path if path.is_absolute() else PROJECT_ROOT / path


def check_regeneration(
    fields: dict[str, Any],
    prompt: DigestPrompt,
    pack: dict[str, Any],
    previous: dict[str, Any] | None,
    request: dict[str, Any],
) -> None:
    """Refuse to regenerate when anything the draft was made from has changed."""
    checks = [
        ("digest_model", prompt.model),
        ("digest_pack_sha256", pack["content_sha256"]),
        ("digest_previous_pack_sha256", previous["content_sha256"] if previous else NONE),
        ("digest_system_prompt_hash", prompt.system_hash),
        ("digest_user_prompt_hash", prompt.user_hash),
        ("digest_request_sha256", request_sha256(request)),
    ]
    for key, actual in checks:
        if fields.get(key) != actual:
            raise DigestInputError(
                f"{key} in the draft is {fields.get(key)!r}, now {actual!r}; "
                "the draft cannot be regenerated from what it records"
            )
