"""Public-geometry corrections for guarded drawer, rim and shelf operations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Corridor:
    offset: np.ndarray
    obstruction: float
    bound: float


def shelf_entry(mouth, load, tool, planned_center, held_offset):
    """Use the rim rather than the long handle to centre a carried pan."""
    lo, hi = np.quantile(mouth, [0.02, 0.98], axis=0)
    low, high = np.quantile(load, [0.03, 0.97], axis=0)
    width = high[0] - low[0]
    expected = tool[0] + held_offset[0]
    # Crop on both sides of the observed rim to discount a partly occluded handle.
    middle = (high[0] + low[0]) / 2
    drift = middle - expected
    if not 0.07 <= width <= 0.28 or abs(drift) > 0.055:
        drift = 0.0
    lateral = (hi[0] + lo[0]) / 2 - planned_center[0] - drift
    room = (hi[0] - lo[0] - width) / 2
    return Corridor(
        np.array((np.clip(lateral, -0.024, 0.024), 0.0, 0.0)), float(abs(drift)), float(room)
    )


def closure_correction(start, end, axis, desired, feedback_only=False):
    """Estimate unachieved travel at the last push before retracting."""
    direction = np.asarray(axis, dtype=float)
    direction = direction / np.linalg.norm(direction)
    shortfall = float(desired - np.dot(np.subtract(end, start), direction))
    side = float(np.linalg.norm(np.cross(direction, np.subtract(end, start))))
    # Only take up a small tracking deficit, never push indefinitely against a stop.
    amount = (
        0.0
        if feedback_only or side > 0.014 or not 0.003 < shortfall < 0.020
        else min(0.010, shortfall + 0.002)
    )
    return Corridor(direction * amount, shortfall, side)
