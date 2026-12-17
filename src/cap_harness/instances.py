"""Single-frame instance matching from public RGB-D evidence."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cap_harness.contracts import CameraObservation, PointCloud, Segmentation, SegmentationSet


@dataclass
class CandidateFrame:
    """Retain one camera's public masks and projections for local checks at the same tick."""

    camera: CameraObservation
    prompts: dict[str, SegmentationSet] = field(default_factory=dict)
    clouds: list[tuple[Segmentation, PointCloud]] = field(default_factory=list)

    def matches(self, camera: CameraObservation) -> bool:
        old = self.camera
        return old is camera or (
            old.timestamp_s is not None
            and old.timestamp_s == camera.timestamp_s
            and old.frame == camera.frame
            and old.camera_pose.frame == camera.camera_pose.frame
            and np.array_equal(old.camera_pose.as_matrix(), camera.camera_pose.as_matrix())
            and np.array_equal(old.intrinsics, camera.intrinsics)
            and np.array_equal(old.depth_m, camera.depth_m)
            and np.array_equal(old.rgb, camera.rgb)
        )

    def find(self, mask: Segmentation, target_frame: str) -> PointCloud | None:
        for previous, cloud in self.clouds:
            if cloud.frame == target_frame and previous.frame == mask.frame and (
                previous is mask or np.array_equal(previous.mask, mask.mask)
            ):
                return cloud
        return None


def validate_query(query, negative_query, appearance_anchor, anchor_radius_m, min_margin, max_candidates):
    for prompt in (query,) if negative_query is None else (query, negative_query):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("each prompt must be a nonempty string")
    if negative_query is not None and query.strip().casefold() == negative_query.strip().casefold():
        raise ValueError("the target and distractor prompts must differ")
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    if not np.isfinite(min_margin) or not 0 < min_margin <= 1:
        raise ValueError("min_margin must lie in (0, 1]")
    if not np.isfinite(anchor_radius_m) or anchor_radius_m <= 0:
        raise ValueError("anchor_radius_m must be positive and finite")
    if appearance_anchor is None:
        return None
    anchor = np.asarray(appearance_anchor, dtype=float)
    if anchor.shape != (3,) or not np.isfinite(anchor).all():
        raise ValueError("appearance_anchor must be a finite base-frame XYZ position")
    return anchor


def merge_instances(rows, anchor):
    """Keep the strongest target mask and one score per prompt for each physical instance."""
    instances = []
    # Positive rows precede negative rows. Each set is sorted in descending score.
    for source, localization in rows:
        points = localization.point_cloud.points
        center = np.median(points, axis=0)
        distances = [float(np.linalg.norm(center - item["center"])) for item in instances]
        if distances and min(distances) < 0.025:
            item = instances[distances.index(min(distances))]
        else:
            center.setflags(write=False)
            item = {
                "center": center,
                "localization": localization,
                "positive_score": None,
                "negative_score": None,
                "anchor_distance_m": None if anchor is None else float(np.linalg.norm(center - anchor)),
                "sources": [],
            }
            instances.append(item)
        key = source["role"] + "_score"
        if item[key] is None:
            item[key] = source["score"]
        item["sources"].append(source)
    for item in instances:
        item["sources"] = tuple(item["sources"])
        item["margin"] = (item["positive_score"] or 0.) - (item["negative_score"] or 0.)
    return instances


def choose_instance(instances, *, anchor, radius, margin, negative_failed):
    """Return a unique positive identity, or abstain before any display truncation."""
    instances.sort(key=lambda item: item["margin"], reverse=True)
    if anchor is not None:
        instances.sort(key=lambda item: item["anchor_distance_m"])
    targets = [item for item in instances if item["positive_score"] is not None]
    if not targets:
        return None, "no_target_geometry"
    if anchor is not None:
        nearby = [item for item in instances if item["anchor_distance_m"] <= radius]
        if not nearby or (len(nearby) == 1 and nearby[0]["positive_score"] is None):
            return None, "no_target_at_anchor"
        if len(nearby) != 1:
            return None, "ambiguous_anchor"
        return nearby[0], "unique_appearance_anchor"
    if negative_failed:
        return None, "distractor_unavailable"
    first = targets[0]
    if first["margin"] < margin:
        return None, "insufficient_target_margin"
    if len(targets) == 1:
        return first, "unique_target"
    if not any(item["negative_score"] is not None for item in targets):
        return None, "ambiguous_instance"
    if first["margin"] - targets[1]["margin"] < margin:
        return None, "ambiguous_instance"
    return first, "contrastive_margin"
