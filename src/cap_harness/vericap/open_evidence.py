"""Public RGB-D witnesses at caller-declared open-policy checkpoints."""

from dataclasses import dataclass

import numpy as np

from cap_harness.geometry import invert_transform

from .evidence import point_bounds


@dataclass(frozen=True)
class Sample:
    low: np.ndarray
    center: np.ndarray
    high: np.ndarray
    wrist: np.ndarray
    jaw: float

    @property
    def relative(self):
        transform = invert_transform(self.wrist)
        return transform[:3, :3] @ self.center + transform[:3, 3]


class OpenEvidence:
    def __init__(self, tools, step, *, track_holding=False):
        self.tools = tools
        self.step = step
        self.track_holding = track_holding
        self.anchors = {}
        self.events = []

    def sample(self, label, camera, state, *, near=None):
        masks = self.tools['segment_text'](camera, label)
        if not masks.ok or not masks.segmentations:
            return None, 'label_unavailable'
        candidates = []
        best = max(mask.score for mask in masks.segmentations)
        for mask in masks.segmentations:
            if mask.score < .5 * best:
                continue
            try:
                cloud = self.tools['mask_to_point_cloud'](mask, camera_name=camera, target_frame=state.base_frame)
            except ValueError:
                continue
            bounds = point_bounds(cloud)
            if bounds is None or any(np.linalg.norm(bounds[1] - item[1]) < .025 for item in candidates):
                continue
            candidates.append(bounds)
        if near is not None:
            expected = np.asarray(near, dtype=float)
            if expected.shape != (3,) or not np.isfinite(expected).all():
                raise ValueError("near must be an observed finite xyz point")
            ranked = sorted(((float(np.linalg.norm(item[1]-expected)), i)
                             for i, item in enumerate(candidates)))
            # Keep ambiguous instances unresolved rather than forcing the closest one.
            if not ranked or ranked[0][0] > .095:
                return None, "no_instance_in_neighborhood"
            if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < .022:
                return None, "ambiguous_instance"
            candidates = [candidates[ranked[0][1]]]
        if len(candidates) != 1:
            return None, 'ambiguous_instance' if candidates else 'insufficient_visible_depth'
        return Sample(*candidates[0], state.end_effector_poses['primary'].as_matrix(),
                      state.gripper_positions['primary']), None

    def check(self, kind, label, *, camera='agentview', receiver=None, near=None):
        """Measure anchor, holding, released, preserved, or contained from public observations."""
        if kind not in {'anchor', 'holding', 'released', 'preserved', 'contained'}:
            raise ValueError(f'unknown public check: {kind!r}')
        if (kind == 'contained') != bool(receiver):
            raise ValueError('contained checks require a visually described receiver')
        state = self.tools['get_robot_state']()
        sample, error = (self.sample(label, camera, state) if near is None else
                         self.sample(label, camera, state, near=near))
        verdict, reason, metrics = None, error, {}
        key = (label, camera)
        event_id = len(self.events) + 1
        anchor_id = None
        if kind == 'anchor':
            self.anchors[key] = (event_id, sample)
            if sample is not None:
                verdict, reason = True, 'unique_visible_reference'
        elif kind == 'contained':
            region = None
            if sample is not None:
                region, reason = self.sample(receiver, camera, state)
            if sample is not None and region is not None:
                gap = float(np.max(np.maximum(region.low[:2] - sample.high[:2], sample.low[:2] - region.high[:2])))
                metrics = {'horizontal_separation_m': gap}
                if gap > .03:
                    verdict, reason = False, 'outside_visible_receiver'
                else:
                    reason = 'interior_boundary_unresolved'
        else:
            anchor_id, anchor = self.anchors.get(key, (None, None))
            if sample is not None and anchor is None:
                reason = 'missing_visible_reference'
            elif sample is not None:
                verdict, reason, metrics = self.compare(kind, anchor, sample)
                if kind == 'holding' and self.track_holding:
                    verdict, reason = self.track_lift(anchor, sample, verdict, reason, metrics)
        event = {'step': self.step(), 'check': kind, 'label': label, 'camera': camera, 'receiver': receiver,
                 'event_id': event_id, 'anchor_event_id': anchor_id,
                 'verdict': verdict, 'reason': reason, 'metrics': metrics}
        if near is not None:
            event['near'] = list(map(float,near))
        self.events.append(event)
        return event.copy() | {'metrics': metrics.copy()}

    @staticmethod
    def track_lift(anchor, sample, verdict, reason, metrics):
        """A distant mask after a lift may be a different object. Keep that case unresolved."""
        metrics['jaw_change_normalized'] = abs(sample.jaw - anchor.jaw)
        # Test both plausible hypotheses in the base frame: stationary or carried.
        if min(metrics['object_displacement_m'], metrics['wrist_relative_change_m']) > .045:
            return None, 'identity_discontinuous'
        if metrics['wrist_displacement_m'] < .045:
            return None, 'motion_or_geometric_margin_insufficient'
        if verdict is True and (min(anchor.jaw, sample.jaw) > .02
                                and max(anchor.jaw, sample.jaw) < .8
                                and metrics['jaw_change_normalized'] <= .10):
            return True, reason
        if (metrics['object_displacement_m'] <= .018 and metrics['wrist_relative_change_m'] >= .04
                and sample.jaw <= .02):
            return False, 'stationary_object_and_empty_jaw'
        return None, 'holding_evidence_inconclusive'

    @staticmethod
    def compare(kind, anchor, sample):
        displacement = float(np.linalg.norm(sample.center - anchor.center))
        relative = float(np.linalg.norm(sample.relative - anchor.relative))
        travel = float(np.linalg.norm(sample.wrist[:3, 3] - anchor.wrist[:3, 3]))
        nearest = np.maximum(np.maximum(sample.low - sample.wrist[:3, 3], sample.wrist[:3, 3] - sample.high), 0.)
        clearance = float(np.linalg.norm(nearest))
        metrics = {'object_displacement_m': displacement, 'wrist_displacement_m': travel,
                   'wrist_relative_change_m': relative, 'observed_wrist_clearance_m': clearance,
                   'gripper_width_normalized': sample.jaw}
        if kind == 'preserved':
            if displacement > .045:
                return False, 'object_displaced', metrics
            if displacement <= .012:
                return True, 'endpoint_position_consistent', metrics
        elif kind == 'holding' and travel >= .045:
            if relative <= .022 and displacement >= .030 and sample.jaw < .8 and clearance <= .14:
                return True, 'object_comoved_with_wrist', metrics
            if (displacement <= .018 and relative >= .04) or clearance >= .20:
                return False, 'object_separated_from_wrist', metrics
        elif kind == 'released' and travel >= .045:
            if displacement <= .018 and clearance >= .16 and sample.jaw >= .8:
                return True, 'object_stationary_after_wrist_retreated', metrics
            if relative <= .015 and displacement >= .040 and clearance <= .14:
                return False, 'object_followed_withdrawing_wrist', metrics
        return None, 'motion_or_geometric_margin_insufficient', metrics

    def report(self):
        observations = [event for event in self.events if event['check'] != 'anchor']
        counterexample = next((event for event in observations if event['verdict'] is False), None)
        return {'checks': self.events, 'first_counterexample': counterexample,
                'terminal': None, 'check_scope': 'local'}


def match_open_checkpoints(public, independent):
    """Join each public event to at most one independent witness."""
    legacy_key = ('step', 'check', 'label', 'receiver')
    event_key = (*legacy_key, 'camera', 'anchor_event_id')

    def legacy_match(check, witness):
        return (
            'event_id' not in check and all(witness.get(name) == check.get(name) for name in legacy_key)
            and ('camera' not in witness or witness['camera'] == check.get('camera'))
        )

    for check in public:
        event_id = check.get('event_id')
        if 'event_id' not in check:
            # Old independent rows lack camera and event IDs. A shared key
            # is usable only when unique on both sides.
            matches = [
                row for row in independent if 'event_id' not in row and legacy_match(check, row)
            ]
            unique = len(matches) == 1 and sum(legacy_match(row, matches[0]) for row in public) == 1
            yield check, matches[0] if unique else None
            continue
        if type(event_id) is not int or event_id < 1:
            yield check, None
            continue
        matches = [row for row in independent if row.get('event_id') == event_id]
        unique = sum(row.get('event_id') == event_id for row in public) == 1
        if not unique or len(matches) != 1 or not all(
            name in check and name in matches[0] and matches[0][name] == check[name] for name in event_key
        ) or type(matches[0]['event_id']) is not int:
            yield check, None
            continue
        anchor_id = check['anchor_event_id']
        if anchor_id is not None:
            anchors = [
                [row for row in records if row.get('event_id') == anchor_id]
                for records in (public, independent)
            ]
            if type(anchor_id) is not int or not 0 < anchor_id < event_id or any(
                len(rows) != 1 or rows[0].get('check') != 'anchor'
                or any(rows[0].get(name) != check[name] for name in ('label', 'camera'))
                for rows in anchors
            ) or any(anchors[0][0].get(name) != anchors[1][0].get(name) for name in event_key):
                yield check, None
                continue
        yield check, matches[0]


def public_symptoms(result, checks, steps, native_stop):
    """Separate recovered errors, ambiguous anchors and actionable execution stops."""
    failures = [c for c in result.get("calls", []) if c.get("failure_code")]
    reasons = [{"check": c["check"], "reason": c.get("reason"), "step": c.get("step")}
               for c in checks if c.get("verdict") is not True]
    errors = [{"tool": c.get("tool"), "failure_code": c["failure_code"]} for c in failures]
    kind = ("zero_actions" if steps == 0 else "native_stop" if native_stop is True
            else "tracking" if any(e["failure_code"] in ("controller_failed", "timeout") for e in errors)
            else "ambiguous" if reasons else "unresolved")
    return {"kind": kind, "steps": steps, "native_stop": native_stop,
            "errors": errors, "checks": reasons, "anchor_count": sum(c["check"] == "anchor" for c in checks)}
