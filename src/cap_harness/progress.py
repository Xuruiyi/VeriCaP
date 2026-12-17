"""Optional common progress for simulated joint references, never an arrival test."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def bounded_reference(actual: np.ndarray, target: np.ndarray, lead: float = 0.05) -> np.ndarray:
    """Scale all axes together before the per-axis clip in the simulation codecs."""
    delta = target - actual
    distance = float(np.max(np.abs(delta)))
    if distance <= lead:
        return target
    return actual + delta * (lead / distance)


def progress_index(index: int, paths: Mapping, measured: Mapping, *, band: float = 0.022) -> int:
    """Consume a waypoint only after every moving arm enters its tracking band."""
    if index < 0:
        return 0
    if all(
        index + 1 < len(path) and np.max(np.abs(path[index] - measured[arm])) <= band
        for arm, path in paths.items()
    ):
        return index + 1
    return index
