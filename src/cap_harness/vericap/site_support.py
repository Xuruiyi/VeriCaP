"""Site-relative geometry for offline support diagnostics."""

from dataclasses import dataclass

import numpy as np

BOUNDARY_TOLERANCE_M = 1e-6


def interior_test(margin_m):
    if margin_m is None or abs(margin_m) <= BOUNDARY_TOLERANCE_M:
        return None
    return bool(margin_m > 0)


def conjunction(*values):
    if False in values:
        return False
    return None if None in values else True


@dataclass(frozen=True)
class SiteFrame:
    center: np.ndarray
    rotation_base_from_site: np.ndarray
    half_lengths: np.ndarray
    basis: str

    @classmethod
    def from_archive(cls, receiver, nominal_half_lengths):
        if receiver is None:
            return None
        center = np.asarray(receiver["center"], dtype=float)
        rotation = receiver.get("rotation_base_from_site")
        half = np.asarray(receiver.get("half_lengths_m", nominal_half_lengths), dtype=float)
        if rotation is not None:
            rotation = np.asarray(rotation, dtype=float)
            return cls(center, rotation, half, "recorded_site_rotation")

        low, high = (np.asarray(receiver[key], dtype=float) for key in ("low", "high"))
        half_base = (high - low) / 2
        tolerance = BOUNDARY_TOLERANCE_M
        # For positive half lengths h, ||abs(R) h|| cannot equal ||h||
        # unless R is a signed permutation. Axis signs do not change the box.
        if (np.any(half <= 0) or not np.allclose(center, (low + high) / 2, atol=tolerance, rtol=0)
                or not np.allclose(np.sort(half_base), np.sort(half), atol=tolerance, rtol=0)
                or abs(np.linalg.norm(half_base) - np.linalg.norm(half)) > tolerance):
            return None
        return cls(center, np.eye(3), half_base, "axis_aligned_box_certified_from_archive")

    def to_site(self, points_base):
        return (np.asarray(points_base) - self.center) @ self.rotation_base_from_site

    def bounds_to_site(self, low, high):
        """Enclose the transformed base AABB without treating its corners as observed points."""
        low, high = np.asarray(low), np.asarray(high)
        center = self.to_site((low + high) / 2)
        radii = ((high - low) / 2) @ np.abs(self.rotation_base_from_site)
        return center - radii, center + radii

    def opening_axes(self):
        up_in_site = self.rotation_base_from_site[2, :]
        vertical = int(np.argmax(np.abs(up_in_site)))
        if np.count_nonzero(np.isclose(np.abs(up_in_site), abs(up_in_site[vertical]), atol=1e-6, rtol=0)) != 1:
            return None
        return [axis for axis in range(3) if axis != vertical], vertical, float(np.sign(up_in_site[vertical]))

    def floor_point_margin(self, point_base):
        axes = self.opening_axes()
        if point_base is None or axes is None:
            return None
        horizontal, _, _ = axes
        point = self.to_site(point_base)
        return float(np.min((self.half_lengths - np.abs(point))[horizontal]))


def _projected_margin(low, high, half, axes):
    return float(np.min((half - np.maximum(-low, high))[axes]))


def _outside_on_one_side(low, high, half, axes, allowance):
    return bool(np.any((np.maximum(low, -high) - half)[axes] > allowance + BOUNDARY_TOLERANCE_M))


def footprint(frame, site, allowance_m):
    axes = site.opening_axes() if site is not None else None
    item = frame.get("item")
    if axes is None or not item:
        return {"lower_inside": None, "basis": "site_pose_or_item_geometry_unresolved"}

    horizontal, vertical, up_sign = axes
    half = site.half_lengths
    item_low, item_high = site.bounds_to_site(item["low"], item["high"])
    whole_margin = _projected_margin(item_low, item_high, half, horizontal)
    lower = frame.get("lower_sample") or {}
    lower_margin = None
    if lower.get("low_site") is not None and lower.get("high_site") is not None and site.basis == "recorded_site_rotation":
        low, high = np.asarray(lower["low_site"]), np.asarray(lower["high_site"])
        lower_margin = _projected_margin(low, high, half, horizontal)
        lower_inside = interior_test(lower_margin + allowance_m)
        basis = "recorded_lower_section_in_site"
    else:
        bounds = lower.get("low_base"), lower.get("high_base")
        low, high = site.bounds_to_site(*bounds) if all(value is not None for value in bounds) else (item_low, item_high)
        conservative_margin = _projected_margin(low, high, half, horizontal)
        if interior_test(conservative_margin + allowance_m) is True:
            lower_margin, lower_inside = conservative_margin, True
        elif _outside_on_one_side(low, high, half, horizontal, allowance_m):
            lower_inside = False
        elif bounds[0] is not None and np.allclose(np.abs(site.rotation_base_from_site).max(axis=0), 1, atol=1e-8, rtol=0):
            lower_margin = conservative_margin
            lower_inside = interior_test(lower_margin + allowance_m)
        else:
            lower_inside = None
        basis = "archived_base_lower_envelope" if bounds[0] is not None else "conservative_full_envelope"

    # The full transformed envelope can prove every point is above the lip. A
    # recorded point bound or an exact single-axis projection is needed to prove descent.
    min_height = float(item_low[vertical] if up_sign > 0 else -item_high[vertical])
    lower_height = float(low[vertical] if up_sign > 0 else -high[vertical])
    lip_margin = float(half[vertical] - min_height)
    if interior_test(lip_margin) is False:
        below_lip = False
    elif abs(abs(site.rotation_base_from_site[2, vertical]) - 1) <= 1e-8:
        below_lip = interior_test(lip_margin)
    elif basis == "recorded_lower_section_in_site":
        below_lip = True if interior_test(float(half[vertical] - lower_height)) is True else None
    else:
        below_lip = None
    max_height = float(item_high[vertical] if up_sign > 0 else -item_low[vertical])
    exact_vertical = bool(abs(abs(site.rotation_base_from_site[2, vertical]) - 1) <= 1e-8)
    return {
        "lower_inside": conjunction(lower_inside, below_lip),
        "lower_margin_m": lower_margin,
        "basis": basis,
        "position_below_site_lip": below_lip,
        "whole_xy_envelope_margin_m": whole_margin,
        "upper_protrusion_bound_m": max(0.0, max_height - float(half[vertical])),
        "upper_protrusion_exact": exact_vertical,
    }
