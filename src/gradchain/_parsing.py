"""Reading JSON objects out of model replies."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any, cast

from gradchain.llm import LLM

_DECODER = json.JSONDecoder()


class ParseError(ValueError):
    """A model reply did not contain the expected JSON object."""


def parse_object(text: str) -> dict[str, Any]:
    """Return the first JSON object in ``text``, ignoring surrounding prose or fences."""
    start = text.find("{")
    while start != -1:
        try:
            value, _ = _DECODER.raw_decode(text, start)
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
        else:
            # Decoding from an opening brace always yields an object.
            return cast("dict[str, Any]", value)
    raise ParseError(f"no JSON object in reply: {text[:200]!r}")


def ask_json(
    llm: LLM,
    system: str,
    prompt: str,
    required: Sequence[str],
    attempts: int = 2,
) -> dict[str, Any]:
    """Call ``llm`` until it returns a JSON object whose ``required`` fields are non-empty text.

    After a malformed reply the prompt is repeated with the error appended. Raises
    ``ParseError`` once ``attempts`` are used up.
    """
    request = prompt
    for attempt in range(1, attempts + 1):
        try:
            data = parse_object(llm(system, request))
            missing = [key for key in required if not as_text(data, key)]
            if missing:
                raise ParseError(f"empty or missing fields: {', '.join(missing)}")
        except ParseError as exc:
            if attempt == attempts:
                raise
            request = (
                f"{prompt}\n\nYour previous reply was unusable ({exc}). "
                "Reply with the JSON object only."
            )
        else:
            return data
    raise AssertionError("unreachable")  # pragma: no cover


def as_text(data: dict[str, Any], key: str) -> str:
    """Read ``key`` as stripped text; non-string values are serialized as JSON."""
    value = data.get(key)
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value)


def as_number(data: dict[str, Any], key: str, default: float) -> float:
    """Read ``key`` as a finite float, falling back to ``default``."""
    value = data.get(key)
    if isinstance(value, bool):
        return default
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default
