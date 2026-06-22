"""Metrics used by the receipt extraction experiment."""

from __future__ import annotations

import difflib
from collections.abc import Iterable


def sequence_similarity(predicted: str, target: str) -> float:
    """Compute normalized sequence similarity for generated receipt fields."""
    return difflib.SequenceMatcher(None, str(predicted), str(target)).ratio()


def average_similarity(predicted_values: Iterable[str], target_values: Iterable[str]) -> float:
    """Compute average string similarity across aligned receipt fields."""
    scores = [
        sequence_similarity(predicted, target)
        for predicted, target in zip(predicted_values, target_values)
    ]
    if not scores:
        return 0.0
    return sum(scores) / len(scores)
