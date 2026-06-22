"""Utilities for structured JSON generation tasks."""

from __future__ import annotations

import json
from typing import Any


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Return the first balanced JSON object found in generated text."""
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    for index, char in enumerate(text[start:], start=start):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : index + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    return None
    return None


def has_required_keys(payload: dict[str, Any] | None, required_keys: set[str]) -> bool:
    """Return whether a parsed JSON object contains all expected top-level keys."""
    return payload is not None and required_keys.issubset(payload.keys())
