"""Metrics used by the mathematical plot extraction experiment."""

from __future__ import annotations

import math
from collections.abc import Iterable


def mean_absolute_error(predicted: Iterable[float], target: Iterable[float]) -> float:
    """Compute mean absolute error between two numeric sequences."""
    predicted_values = list(predicted)
    target_values = list(target)
    if len(predicted_values) != len(target_values):
        raise ValueError("Predicted and target sequences must have the same length.")
    if not predicted_values:
        return 0.0
    total = sum(abs(float(p) - float(t)) for p, t in zip(predicted_values, target_values))
    return total / len(predicted_values)


def color_distance(predicted_rgb: tuple[int, int, int], target_rgb: tuple[int, int, int]) -> float:
    """Compute Euclidean distance between two RGB colors."""
    return math.sqrt(sum((int(p) - int(t)) ** 2 for p, t in zip(predicted_rgb, target_rgb)))


def hex_to_rgb(hex_code: str) -> tuple[int, int, int]:
    """Convert a hexadecimal color string to an RGB tuple."""
    normalized = hex_code.strip().lstrip("#")
    if len(normalized) != 6:
        raise ValueError("Expected a 6-character hexadecimal color code.")
    return tuple(int(normalized[index : index + 2], 16) for index in (0, 2, 4))
