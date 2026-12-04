"""The Messages API request and reply shapes shared by every caller of a labeling-table model.

The labeler, the daily LLM analysis and the digest draft (#312) each called the API with the
same model-dependent surface: temperature only for a model that takes sampling, effort (and a
reply schema) in `output_config`. This module builds that request once. It takes the model's
spec as an argument and imports nothing from `src.labeling.config`, so a caller that must not
build the labeling settings at import (the agent, #211) can use it.
"""

from dataclasses import dataclass
from typing import Any


@dataclass
class ApiReply:
    """What one Messages API call returned that the callers use."""

    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str | None
    # stop_details.category of a refusal, when the API gave one
    refusal_category: str | None = None


def messages_request(
    *,
    spec: Any,
    model: str,
    max_tokens: int,
    system: str,
    user: str,
    temperature: float | None = None,
    effort: str | None = None,
    reply_schema: dict | None = None,
) -> dict[str, Any]:
    """The `client.messages.create` keyword arguments for one single-turn request.

    ``spec`` is the model's `LabelingModelSpec`. Haiku 4.5 takes temperature and errors on
    effort; the 5.5 models return a 400 for a non-default temperature and take effort, so each
    is sent only to a model that takes it. A reply schema is sent as structured outputs (D037).
    The pinned SDK predates `output_config` as a named argument, so it goes in `extra_body`
    (#216).
    """
    params: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user}],
    }
    if spec.accepts_sampling and temperature is not None:
        params["temperature"] = temperature
    output_config: dict[str, Any] = {}
    if spec.accepts_effort and effort is not None:
        output_config["effort"] = effort
    if reply_schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": reply_schema}
    if output_config:
        params["extra_body"] = {"output_config": output_config}
    return params


def reply_from_response(response) -> ApiReply:
    """Read a response by block type: a model that thinks can start with thinking blocks."""
    text = "".join(block.text for block in response.content if block.type == "text")
    # The pinned SDK may not model stop_details, in which case it arrives as an extra dict
    stop_details = getattr(response, "stop_details", None)
    if isinstance(stop_details, dict):
        category = stop_details.get("category")
    else:
        category = getattr(stop_details, "category", None)
    return ApiReply(
        text=text,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        stop_reason=response.stop_reason,
        refusal_category=category,
    )
