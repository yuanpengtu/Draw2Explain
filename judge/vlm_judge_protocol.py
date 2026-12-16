"""Pure protocol helpers for the VLM diagnostic judge."""

from __future__ import annotations

import json
import re
from typing import Any


LONG_QUOTED_TEXT = re.compile(r'"[^"\n]{80,}(?:"|$)')
LONG_TOKEN = re.compile(r"\S{81,}")


def extract_json(text: str) -> dict[str, Any]:
    """Parse the first complete JSON object while rejecting truncated output.

    Decoder raw_decode cannot distinguish a genuinely complete first object
    from a prefix ending at an inner object when generation is cut off. Scan
    balanced outer braces first, ignoring braces inside JSON strings, so a
    token-limited response is retried rather than misdiagnosed as punctuation.
    Trailing prose or a duplicated second object is intentionally ignored.
    """

    cleaned = text.strip()
    start = cleaned.find("{")
    if start < 0:
        raise ValueError("judge response contains no JSON object")
    depth = 0
    in_string = False
    escaped = False
    end: int | None = None
    for offset, character in enumerate(cleaned[start:], start):
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                end = offset + 1
                break
            if depth < 0:
                raise ValueError("judge response has an unmatched closing brace")
    if end is None:
        raise ValueError(
            "judge response is truncated before the outer JSON object closes"
        )
    value = json.loads(cleaned[start:end])
    if not isinstance(value, dict):
        raise ValueError("judge response is not an object")
    return value


def sanitize_blind_observation(text: str, maximum_characters: int = 800) -> str:
    """Remove OCR-like repetition before it can prime the contract response."""

    cleaned = " ".join(text.strip().split())
    cleaned = LONG_QUOTED_TEXT.sub(
        '"[unreadable or repeated text omitted]"', cleaned
    )
    cleaned = LONG_TOKEN.sub("[unreadable-token-omitted]", cleaned)
    if len(cleaned) > maximum_characters:
        clipped = cleaned[: maximum_characters - 22].rsplit(" ", 1)[0]
        cleaned = clipped + " [observation clipped]"
    return cleaned


def expand_compact_response(
    value: dict[str, Any], prompt: dict[str, Any]
) -> dict[str, Any]:
    """Expand the minimal final fallback without semantic parser repairs.

    The final fallback deliberately asks only for global visual judgments. All
    contract-specific evidence is conservatively recorded as absent/missing.
    This is preferable to silently repairing malformed component indices into
    a superficially complete diagnostic annotation.
    """

    if "v" not in value:
        raise ValueError("compact response must contain v")
    # The fallback contract intentionally scores only global visibility. Drop
    # any unsolicited fields instead of allowing them to influence ratings or
    # contract evidence.
    expanded = {
        "v": value["v"],
        "g": value.get(
            "g",
            {
                "real_engineered_object": "no",
                "object_is_primary": "no",
                "hidden_structure_exposed": "no",
                "physical_relationships_visible": "no",
            },
        ),
    }
    summary = expanded.get("v")
    if isinstance(summary, str) and len(summary.strip()) > 240:
        expanded["v"] = summary.strip()[:240].rstrip()
    expanded.update(
        {
            "l": {
                "object_identity": 0,
                "cutaway_clarity": 0,
                "technical_plausibility": 0,
                "layout_legibility": 0,
            },
            "c": [],
            "r": [],
            "p": [],
            "a": {
                str(index): "missing"
                for index, _ in enumerate(prompt.get("required_labels", []))
            },
            "q": [],
            "f": [],
            "t": [],
            "e": [],
            "x": [],
        }
    )
    return expanded
