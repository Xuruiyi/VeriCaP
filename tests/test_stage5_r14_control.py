"""Focused Stage 5 R14 tests for occlusion, packing, cavity fit, barriers, and visibility ranking."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from cap_harness.vericap.libero40.kitchen_vision import BottleProfile, CupProfile
from cap_harness.vericap.libero40.motion import down
from cap_harness.vericap.programs import carried_planner, geometry, insertion
from cap_harness.vericap.programs.capabilities import libero_panda_capability
from cap_harness.vericap.programs.contact_state import ContactPhase, ContactStateMachine
from cap_harness.vericap.programs.geometry import Route
from cap_harness.vericap.programs.semantics import compile_program, rule_baseline_v5
from cap_harness.vericap.programs.solver_v5 import SolverBlocked, SolverV5


def _projected_frame(xyz, depth, rgb, origin):
    return NS(xyz=xyz.copy(), depth=depth.copy(), rgb=rgb.copy(), camera_origin=origin.copy())


def _apply_ray_depth(xyz0, dep0, origin, mask, delta_d):
    dep = dep0.copy()
    dep[mask] = dep0[mask] + delta_d
    xyz = origin + (xyz0 - origin) * (dep / dep0)[..., None]
    return xyz, dep


def _make_bottle_scene():
    origin = np.array([1.2, 0.0, 0.50], dtype=float)
    h, w = 50, 50
    yy, xx = np.mgrid[0:h, 0:w]
    xyz = np.zeros((h, w, 3), dtype=float)
    xyz[:, :, 0] = 0.50
    xyz[:, :, 1] = (xx - 25) * 0.0012
    xyz[:, :, 2] = 0.20 - yy * 0.003
    depth = np.linalg.norm(xyz - origin, axis=2)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 1] = 22
    f0 = _projected_frame(xyz, depth, rgb, origin)
    bp = BottleProfile.bind(f0, np.array([0.50, 0.0, 0.20], dtype=float))
    assert bp is not None and len(bp.samples) == 4
    return bp, f0, origin


def _make_cup_scene():
    origin = np.array([1.1, 0.0, 0.54], dtype=float)
    h, w = 40, 40
    yy, xx = np.mgrid[0:h, 0:w]
    xyz = np.zeros((h, w, 3), dtype=float)
    xyz[:, :, 0] = 0.30
    xyz[:, :, 1] = (xx - 20) * 0.0025
    xyz[:, :, 2] = 0.16 - yy * 0.003
    depth = np.linalg.norm(xyz - origin, axis=2)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 0] = 180
    f0 = _projected_frame(xyz, depth, rgb, origin)
    cup = NS(xy=np.array([0.30, 0.0]), z=0.16, radius=0.045)
    cp = CupProfile.bind(f0, cup)
    assert cp is not None and len(cp.samples) == 4 and len(cp.rim) == 2
    return cp, f0, origin


# ---------------------------------------------------------------------------
# P0-1: BottleProfile & CupProfile strict foreground occlusion vs adversarial faults
# ---------------------------------------------------------------------------


def test_r14_bottle_partial_foreground_occlusion_passes():
    bp, f0, origin = _make_bottle_scene()
    iy, ix = bp.samples[2][0]
    mask = np.zeros(f0.depth.shape, dtype=bool)
    mask[iy[:3], ix[:3]] = True
    xyz, dep = _apply_ray_depth(f0.xyz, f0.depth, origin, mask, -0.060)
    f = _projected_frame(xyz, dep, f0.rgb, origin)
    disp = bp.displacement(f)
    assert disp is not None and np.linalg.norm(disp) < 1e-6


@pytest.mark.parametrize("shift_m", [0.003, 0.005, 0.010, 0.015, 0.025])
def test_r14_bottle_real_displacement_rejected(shift_m):
    bp, f0, origin = _make_bottle_scene()
    # Keep ray consistent? Even if depth stays or shifts by exact ray, real displacement >= 3 mm must fail.
    f = _projected_frame(f0.xyz + np.array([shift_m, 0.0, 0.0]), f0.depth, f0.rgb, origin)
    assert bp.displacement(f) is None


def test_r14_bottle_adversarial_counterexamples_rejected():
    bp, f0, origin = _make_bottle_scene()

    # Full occlusion on one band
    iy0, ix0 = bp.samples[0][0]
    full_mask = np.zeros(f0.depth.shape, dtype=bool)
    full_mask[iy0, ix0] = True
    xyz_full, dep_full = _apply_ray_depth(f0.xyz, f0.depth, origin, full_mask, -0.060)
    assert bp.displacement(_projected_frame(xyz_full, dep_full, f0.rgb, origin)) is None

    # Wrong color
    rgb_wrong = f0.rgb.copy()
    rgb_wrong[..., 0] = 200
    assert bp.displacement(_projected_frame(f0.xyz, f0.depth, rgb_wrong, origin)) is None

    # Missing depth / NaN depth
    assert bp.displacement(NS(xyz=f0.xyz, depth=None, rgb=f0.rgb, camera_origin=origin)) is None
    dep_nan = f0.depth.copy()
    dep_nan[iy0[0], ix0[0]] = np.nan
    assert bp.displacement(_projected_frame(f0.xyz, dep_nan, f0.rgb, origin)) is None

    # Vacated pixel (even a single pixel)
    vac_mask = np.zeros(f0.depth.shape, dtype=bool)
    vac_mask[iy0[0], ix0[0]] = True
    xyz_vac, dep_vac = _apply_ray_depth(f0.xyz, f0.depth, origin, vac_mask, +0.010)
    assert bp.displacement(_projected_frame(xyz_vac, dep_vac, f0.rgb, origin)) is None

    # Desynced depth/xyz (depth changed -60 mm, xyz stayed stale)
    dep_desync = f0.depth.copy()
    dep_desync[iy0[0], ix0[0]] -= 0.060
    assert bp.displacement(_projected_frame(f0.xyz, dep_desync, f0.rgb, origin)) is None

    # Camera translation
    moved_origin = origin + np.array([0.002, 0.0, 0.0])
    assert bp.displacement(_projected_frame(f0.xyz, f0.depth, f0.rgb, moved_origin)) is None

    # Ambiguous nearer shift (10 mm ray-consistent, within 0.004..0.025)
    amb_mask = np.zeros(f0.depth.shape, dtype=bool)
    amb_mask[iy0[0], ix0[0]] = True
    xyz_amb, dep_amb = _apply_ray_depth(f0.xyz, f0.depth, origin, amb_mask, -0.010)
    assert bp.displacement(_projected_frame(xyz_amb, dep_amb, f0.rgb, origin)) is None


def test_r14_cup_partial_foreground_occlusion_passes_and_preserves_offset():
    cp, f0, origin = _make_cup_scene()
    # Occlude 30% of lower-right, 30% of mid-right, and 4 pixels of rim-right with ray-consistent foreground.
    mask = np.zeros(f0.depth.shape, dtype=bool)
    for patch_idx, count in ((1, len(cp.samples[1][0][0]) // 3), (3, len(cp.samples[3][0][0]) // 3)):
        iy, ix = cp.samples[patch_idx][0]
        mask[iy[:count], ix[:count]] = True
    ry, rx = cp.rim[1][0]
    mask[ry[:4], rx[:4]] = True
    xyz, dep = _apply_ray_depth(f0.xyz, f0.depth, origin, mask, -0.060)
    disp = cp.visible_upper_wall(_projected_frame(xyz, dep, f0.rgb, origin))
    assert disp is not None and np.linalg.norm(disp) < 1e-6


@pytest.mark.parametrize("shift_m", [0.003, 0.005, 0.010, 0.015, 0.025])
def test_r14_cup_real_displacement_rejected(shift_m):
    cp, f0, origin = _make_cup_scene()
    mask = np.zeros(f0.depth.shape, dtype=bool)
    iy, ix = cp.samples[1][0]
    mask[iy[:30], ix[:30]] = True
    xyz, dep = _apply_ray_depth(f0.xyz, f0.depth, origin, mask, -0.060)
    xyz = xyz + np.array([shift_m, 0.0, 0.0])
    assert cp.visible_upper_wall(_projected_frame(xyz, dep, f0.rgb, origin)) is None


def test_r14_cup_adversarial_counterexamples_rejected():
    cp, f0, origin = _make_cup_scene()
    # Base valid partial foreground occlusion on lower patch
    base_mask = np.zeros(f0.depth.shape, dtype=bool)
    iy1, ix1 = cp.samples[1][0]
    base_mask[iy1[:30], ix1[:30]] = True
    xyz0, dep0 = _apply_ray_depth(f0.xyz, f0.depth, origin, base_mask, -0.060)

    # Full occlusion on BOTH rim patches (rim_matched == 0) MUST be rejected
    rim_mask = base_mask.copy()
    for r_ix, _, _ in cp.rim:
        rim_mask[r_ix[0], r_ix[1]] = True
    xyz_r, dep_r = _apply_ray_depth(f0.xyz, f0.depth, origin, rim_mask, -0.060)
    assert cp.visible_upper_wall(_projected_frame(xyz_r, dep_r, f0.rgb, origin)) is None

    # One rim patch crossed by foreground while 5/6 patches (both sides, >=2 elevs, >=55% global vis, >=95% exact) match -> accepted
    one_rim_mask = base_mask.copy()
    ry1, rx1 = cp.rim[1][0]
    one_rim_mask[ry1, rx1] = True
    xyz_1r, dep_1r = _apply_ray_depth(f0.xyz, f0.depth, origin, one_rim_mask, -0.060)
    disp_1r = cp.visible_upper_wall(_projected_frame(xyz_1r, dep_1r, f0.rgb, origin))
    assert disp_1r is not None and np.linalg.norm(disp_1r) < 1e-3

    # Partial rim shift (+3.9mm ray-away) + wrong color on 14% of BOTH rims MUST be rejected (R2 C1)
    xyz_c1 = xyz0.copy()
    dep_c1 = dep0.copy()
    rgb_c1 = f0.rgb.copy()
    for (r_ix, r_xyz, _), r_dep in zip(cp.rim, cp._rim_depth, strict=True):
        n_m = max(1, int(0.14 * len(r_dep)))
        for k in range(n_m):
            rr, cc = r_ix[0][k], r_ix[1][k]
            nd = r_dep[k] + 0.0039
            dep_c1[rr, cc] = nd
            xyz_c1[rr, cc] = origin + (r_xyz[k] - origin) * (nd / r_dep[k])
            rgb_c1[rr, cc] = np.array([0, 0, 255], dtype=np.uint8)
    assert cp.visible_upper_wall(_projected_frame(xyz_c1, dep_c1, rgb_c1, origin)) is None

    # Total visible fraction below 55% MUST be rejected even if remaining patches match
    low_vis_mask = np.zeros(f0.depth.shape, dtype=bool)
    for patch in cp.samples[:3]:
        low_vis_mask[patch[0][0], patch[0][1]] = True
    xyz_lv, dep_lv = _apply_ray_depth(f0.xyz, f0.depth, origin, low_vis_mask, -0.060)
    assert cp.visible_upper_wall(_projected_frame(xyz_lv, dep_lv, f0.rgb, origin)) is None

    # Full occlusion across all lower/mid patches
    all_occ = np.ones(f0.depth.shape, dtype=bool)
    xyz_all, dep_all = _apply_ray_depth(f0.xyz, f0.depth, origin, all_occ, -0.060)
    assert cp.visible_upper_wall(_projected_frame(xyz_all, dep_all, f0.rgb, origin)) is None

    # Wrong color
    rgb_wrong = f0.rgb.copy()
    rgb_wrong[..., 0] = 0
    rgb_wrong[..., 1] = 220
    assert cp.visible_upper_wall(_projected_frame(xyz0, dep0, rgb_wrong, origin)) is None

    # Missing depth / NaN
    assert cp.visible_upper_wall(NS(xyz=xyz0, depth=None, rgb=f0.rgb, camera_origin=origin)) is None
    dep_nan = dep0.copy()
    dep_nan[ry1[0], rx1[0]] = np.nan
    assert cp.visible_upper_wall(_projected_frame(xyz0, dep_nan, f0.rgb, origin)) is None

    # Vacated pixel on rim
    vac_mask = np.zeros(f0.depth.shape, dtype=bool)
    vac_mask[ry1[0], rx1[0]] = True
    xyz_vac, dep_vac = _apply_ray_depth(xyz0, dep0, origin, vac_mask, +0.010)
    assert cp.visible_upper_wall(_projected_frame(xyz_vac, dep_vac, f0.rgb, origin)) is None

    # Desynced depth/xyz on rim
    dep_desync = dep0.copy()
    dep_desync[ry1[0], rx1[0]] -= 0.060
    assert cp.visible_upper_wall(_projected_frame(xyz0, dep_desync, f0.rgb, origin)) is None

    # Camera translation
    assert cp.visible_upper_wall(_projected_frame(xyz0, dep0, f0.rgb, origin + [0.002, 0.0, 0.0])) is None

    # Ambiguous nearer shift (10 mm) on rim
    amb_mask = np.zeros(f0.depth.shape, dtype=bool)
    amb_mask[ry1[0], rx1[0]] = True
    xyz_amb, dep_amb = _apply_ray_depth(xyz0, dep0, origin, amb_mask, -0.010)
    assert cp.visible_upper_wall(_projected_frame(xyz_amb, dep_amb, f0.rgb, origin)) is None


# ---------------------------------------------------------------------------
# P0-2: Asymmetric unequal-half-extent packing solver (6 mm margin preserved)
# ---------------------------------------------------------------------------


def test_r14_general_footprints_asymmetric_box_and_can():
    basket = NS(span=np.array([0.156, 0.168], dtype=float))
    box = NS(name="cream_cheese", kind="box", span=np.array([0.078, 0.041], dtype=float))
    can = NS(name="tomato_sauce", kind="can", span=np.array([0.069, 0.069], dtype=float))
    cands = list(geometry.general_footprints(basket, [box, can], [], balance_walls=True))
    assert cands
    (p_box, p_can), best_m = max(cands, key=lambda x: x[1])
    assert best_m > 0.0095
    # Verify asymmetric split beats symmetric placement and equalizes the three Y gaps.
    inner_y = basket.span[1] / 2 - 0.014
    e_box_y = box.span[1] / 2
    e_can_y = can.span[1] / 2
    g_north = inner_y - (abs(p_box[1]) + e_box_y)
    g_south = inner_y - (abs(p_can[1]) + e_can_y)
    g_mid = abs(p_box[1] - p_can[1]) - (e_box_y + e_can_y)
    assert g_north == pytest.approx(g_south, abs=1e-4)
    assert g_north == pytest.approx(g_mid, abs=1e-4)


def test_r14_general_footprints_box_balance_walls_and_oversize_rejection():
    basket = NS(span=np.array([0.156, 0.168], dtype=float))
    box = NS(name="butter", kind="box", span=np.array([0.070, 0.040], dtype=float))
    # Existing can placed near +Y wall; second item is a BOX (not a can).
    occupied = [(np.array([0.0, 0.032]), 0.030)]
    cands = list(geometry.general_footprints(basket, [box], occupied, balance_walls=True))
    assert cands
    (loc,), best_m = max(cands, key=lambda x: x[1])
    assert loc[1] < -0.025 and best_m > 0.006

    # Oversized pair still gets rejected when margin < -0.006.
    huge_a = NS(name="a", kind="box", span=np.array([0.140, 0.100], dtype=float))
    huge_b = NS(name="b", kind="box", span=np.array([0.140, 0.100], dtype=float))
    assert list(geometry.general_footprints(basket, [huge_a, huge_b], [], balance_walls=True)) == []


# ---------------------------------------------------------------------------
# P1-3: insertion.fit_cavity dy withdrawal search & safety invariants
# ---------------------------------------------------------------------------


def test_r14_fit_cavity_dy_search_and_tray_edge_guard(monkeypatch):
    oven = NS(shelf=np.array([0.60, 0.344, 0.032]), hinge=np.array([0.46, 0.240]), top=0.195)
    cup = NS(xy=np.array([0.57, -0.26]), z=0.10, radius=0.046)
    move = insertion.Insertion(
        part="handle",
        pick=np.array([0.57, -0.19, 0.066]),
        jaw=down(),
        lift=np.array([0.57, -0.19, 0.137]),
        entry=np.array([0.60, 0.119, 0.137]),
        release=np.array([0.60, 0.292, 0.122]),
        final=down(),
        approach=0.09,
        tolerance=0.01,
        exit_speed=0.004,
        fixture=oven,
        color_key="white",
        mid_rot=down(),
        closure_depth=0.013,
    )
    cloud = np.array([[0.60, 0.35, 0.10]])
    seen_dy = []

    def fake_sweep(trial, *_a, **_k):
        dy = round(float(trial.release[1] - move.release[1]), 4)
        seen_dy.append(dy)
        if dy > -0.008:
            return [{"palm": 100, "jaws": 0, "cup": 0}]
        return [{"palm": 0, "jaws": 0, "cup": 0}]

    monkeypatch.setattr(insertion, "cavity_sweep", fake_sweep)
    monkeypatch.setattr(insertion.Insertion, "predict", lambda *_: None)
    bot = NS(event=lambda *a, **k: None)
    chosen = insertion.fit_cavity(bot, move, cloud, cup, 0.07, [], 600)
    assert round(float(chosen.release[1] - move.release[1]), 4) == -0.009
    assert np.isclose(chosen.entry[1], move.entry[1])
    assert 0.0 in seen_dy and -0.009 in seen_dy

    # Swing margin 25 mm guard remains intact.
    assert insertion.swing_margin(np.array([0.10, -0.10]), 0.04, 0.14, -1.5) < 0.0


def test_r14_fit_cavity_rejects_dy_past_tray_edge(monkeypatch):
    oven = NS(shelf=np.array([0.60, 0.344, 0.032]), hinge=np.array([0.46, 0.240]), top=0.195)
    cup = NS(xy=np.array([0.57, -0.26]), z=0.10, radius=0.046)
    move = insertion.Insertion(
        part="handle",
        pick=np.array([0.57, -0.19, 0.066]),
        jaw=down(),
        lift=np.array([0.57, -0.19, 0.137]),
        entry=np.array([0.60, 0.119, 0.137]),
        release=np.array([0.60, 0.273, 0.122]),  # only 4 mm before -0.075 limit
        final=down(),
        approach=0.09,
        tolerance=0.01,
        exit_speed=0.004,
        fixture=oven,
        color_key="white",
    )
    cloud = np.array([[0.60, 0.35, 0.10]])
    monkeypatch.setattr(insertion, "cavity_sweep", lambda *a, **k: [{"palm": 10, "jaws": 0, "cup": 0}])
    monkeypatch.setattr(insertion.Insertion, "predict", lambda *_: None)
    events = []
    bot = NS(event=lambda name, **kw: events.append((name, kw)))
    with pytest.raises(insertion.Unresolved):
        insertion.fit_cavity(bot, move, cloud, cup, 0.07, [], 0)
    assert any(kw.get("reason") == "tray_or_panel_margin" for name, kw in events if name == "cavity_rejected")


# ---------------------------------------------------------------------------
# P1-4: recovery_barrier attribution fixes (Bug 1 & Bug 2)
# ---------------------------------------------------------------------------


def test_r14_recovery_barrier_drawer_push_vs_closed_hold():
    plan = compile_program(rule_baseline_v5("close the top drawer"), "close the top drawer")
    for phase in (
        ContactPhase.CONTACT_ADVANCING,
        ContactPhase.STALLED_OR_BLOCKED,
        ContactPhase.PENDING_UNLOAD,
    ):
        sm = ContactStateMachine(phase=phase, target_role="top_drawer")
        bot = NS(
            p=np.zeros(3), R=down(), steps=0,
            grip=0.0, width=0.0, release_unconfirmed=False, release_pending=False,
            event=lambda *a, **k: None,
        )
        solver = SolverV5(bot, plan, NS(), contact_state=sm)
        assert solver.recovery_barrier() == f"contact:{phase.value}"
        assert solver.contact_state.blocks_blind_recovery() is True

    # Non-push closed gripper must still report payload_unresolved.
    for phase in (ContactPhase.EMPTY_HAND, ContactPhase.POSSIBLE_HOLD, ContactPhase.VERIFIED_HOLD):
        sm = ContactStateMachine(phase=phase, target_role="white_mug")
        bot = NS(
            p=np.zeros(3), R=down(), steps=0,
            grip=0.0, width=0.2, release_unconfirmed=False, release_pending=False,
            event=lambda *a, **k: None,
        )
        solver = SolverV5(bot, plan, NS(), contact_state=sm)
        assert solver.recovery_barrier() == "payload_unresolved"


def test_r14_door_open_before_pick_not_release_unknown_but_pick_open_is(monkeypatch):
    text = "put the white mug in the microwave"
    plan = compile_program(rule_baseline_v5(text), text)

    # Case A: sweep_door opened gripper at step 266, then fit_cavity failed before pick.
    bot_a = NS(
        steps=5, limit=2000, p=np.zeros(3), R=down(), q=np.zeros(7),
        grip=1.0, width=1.0, last_open_step=-1,
        event=lambda *a, **k: None, observe=lambda *a, **k: NS(),
    )
    solver_a = SolverV5(bot_a, plan, NS())
    monkeypatch.setattr(solver_a, "_compute_scene_hints", lambda pending: {})

    def fake_door_then_fail(_cand):
        bot_a.steps = 266
        bot_a.last_open_step = 266
        solver_a._non_payload_open_step = 266
        raise SolverBlocked("no clear cavity path and withdrawal", category="geometric_conflict")

    monkeypatch.setattr(solver_a, "_dispatch_skill", fake_door_then_fail)
    with pytest.raises(SolverBlocked):
        solver_a.advance(list(plan.goals))
    assert solver_a.release_unknown is None
    assert solver_a.contact_state.phase is ContactPhase.EMPTY_HAND

    # Case B: door opened at 266, THEN mug was picked and open() commanded at 800, then interrupted.
    bot_b = NS(
        steps=5, limit=2000, p=np.zeros(3), R=down(), q=np.zeros(7),
        grip=1.0, width=1.0, last_open_step=-1,
        event=lambda *a, **k: None, observe=lambda *a, **k: NS(),
    )
    solver_b = SolverV5(bot_b, plan, NS())
    monkeypatch.setattr(solver_b, "_compute_scene_hints", lambda pending: {})

    def fake_pick_open_then_fail(_cand):
        bot_b.steps = 266
        bot_b.last_open_step = 266
        solver_b._non_payload_open_step = 266
        solver_b.contact_state.transition(ContactPhase.POSSIBLE_HOLD, step=500, target_role="white_mug")
        bot_b.steps = 800
        bot_b.last_open_step = 800
        raise SolverBlocked("retreat interrupted", category="motion_stalled")

    monkeypatch.setattr(solver_b, "_dispatch_skill", fake_pick_open_then_fail)
    with pytest.raises(SolverBlocked):
        solver_b.advance(list(plan.goals))
    assert solver_b.release_unknown == plan.goals[0].key
    assert solver_b.contact_state.phase is ContactPhase.OPEN_UNCONFIRMED


# ---------------------------------------------------------------------------
# P2-5: carry_occlusion_metrics & successor_aware visibility ranking
# ---------------------------------------------------------------------------


def test_r14_carry_occlusion_metrics_and_visibility_ranking():
    cp, f0, origin = _make_cup_scene()
    pts_high = [[0.50, -0.06, 0.50], [0.50, 0.06, 0.50]]
    pts_low = [[0.50, -0.06, 0.16], [0.50, 0.06, 0.16]]
    pts_brief = [[0.50, -0.40, 0.16], [0.50, 0.40, 0.16]]
    tool = (0.04, 0.06, 0.08)
    payload = (0.04, 0.04, 0.05)
    m_high = cp.carry_occlusion_metrics(origin, pts_high, np.eye(3), tool, payload)
    m_low = cp.carry_occlusion_metrics(origin, pts_low, np.eye(3), tool, payload)
    m_brief = cp.carry_occlusion_metrics(origin, pts_brief, np.eye(3), tool, payload)
    assert m_high[0] == 0.0
    assert m_low[1] > m_brief[1]
    assert cp.carry_occlusion(origin, pts_low, np.eye(3), tool, payload) > cp.carry_occlusion(
        origin, pts_brief, np.eye(3), tool, payload
    )

    cap = replace(
        libero_panda_capability(),
        path_planner=lambda p0, R0, q0, p, R: np.array([q0, q0 + 0.05]),
    )
    route = Route(np.zeros(3), down(), np.zeros(7), 0, cap)
    pts = (np.array([0.0, 0.0, 0.2]), np.array([0.1, 0.0, 0.2]))
    c_occluding = carried_planner.CandidateSpec(
        "occ_zero_obs", "mug_transfer", ("g",), ("mug",), "mug_rim_pinch",
        legs=((pts, down()),), ordering_score=0.0, visibility_risk=1.2,
        clearance_kind="non_metric_pixel_count", overhead_ticks=10,
        require_cloud=False,
    )
    c_clear = carried_planner.CandidateSpec(
        "clear_small_obs", "mug_transfer", ("g",), ("mug",), "mug_rim_pinch",
        legs=((pts, down()),), ordering_score=-4.0, visibility_risk=0.1,
        clearance_kind="non_metric_pixel_count", overhead_ticks=10,
        require_cloud=False,
    )
    sel_aware = carried_planner.select_candidate(
        [c_occluding, c_clear], route, None,
        caller="mug_transfer", remaining_ticks=500, ranking_mode="successor_aware",
    )
    assert sel_aware.chosen is not None and sel_aware.chosen.candidate.candidate_id == "clear_small_obs"
    sel_curr = carried_planner.select_candidate(
        [c_occluding, c_clear], route, None,
        caller="mug_transfer", remaining_ticks=500, ranking_mode="current_only",
    )
    assert sel_curr.chosen is not None and sel_curr.chosen.candidate.candidate_id == "occ_zero_obs"
    sel_base = carried_planner.select_candidate(
        [c_occluding, c_clear], route, None,
        caller="mug_transfer", remaining_ticks=500, ranking_mode="fixed_baseline",
    )
    assert sel_base.chosen is not None and sel_base.chosen.candidate.candidate_id == "occ_zero_obs"


def test_r14_v6_fit_box_uses_exposed_free_end_on_offcenter_pinch():
    from cap_harness.vericap.programs.transfer_evidence import fit_box

    part = NS(span=np.array([0.074, 0.038]))
    # Hand grips -x end (dx = -0.024) hiding [-0.037, -0.009]; free +x end face is cleanly visible
    y, z = np.mgrid[-0.019:0.019:40j, -0.019:-0.002:24j]
    end_face = np.stack((np.full_like(y, 0.0375), y, z), axis=2).reshape(-1, 3)
    top_half = np.stack(np.meshgrid(np.linspace(-0.008, 0.0375, 20), np.linspace(-0.019, 0.019, 20), indexing="ij"), axis=-1).reshape(-1, 2)
    top_pts = np.column_stack((top_half, np.full(len(top_half), -0.002)))
    pts = np.vstack((end_face, top_pts))
    fit = fit_box(NS(xyz=pts), part, np.zeros(3), np.array([-0.024, 0.0, -0.011]), "agentview")
    assert fit is not None and fit.offset[0] == pytest.approx(0.0005, abs=0.001)
    # Flat patch with no vertical extent must still be rejected
    flat = pts.copy()
    flat[:, 2] = -0.002
    assert fit_box(NS(xyz=flat), part, np.zeros(3), np.array([-0.024, 0.0, -0.011]), "agentview") is None


def test_r14_v6_semantics_idempotent_source_and_conflict_rejected():
    from cap_harness.vericap.programs.program import InvalidProgram
    from cap_harness.vericap.programs.semantics import SpatialRef, parse_program_ast

    # Same source restated in both select() and place() is idempotent
    prog = parse_program_ast(
        'b = select("bowl", "from", "table_center")\n'
        'place(b, "plate", relation="on", source="from(table_center)")'
    )
    assert len(prog.goals) == 1
    assert prog.goals[0].subject.spatial_ref == SpatialRef("from", ("table_center",))
    # Conflicting source must still be rejected
    with pytest.raises(InvalidProgram, match="conflicting spatial source"):
        parse_program_ast(
            'b = select("bowl", "from", "table_center")\n'
            'place(b, "plate", relation="on", source="on(stove)")'
        )
    # Bare anchor syntax error should hint pred(anchor) syntax
    with pytest.raises(InvalidProgram, match=r"from\(table_center\)"):
        SpatialRef.parse("table_center")


def test_r14_v6_solver_from_drawer_stove_cabinet_bindings():
    from cap_harness.vericap.programs.semantics import SpatialRef
    from cap_harness.vericap.programs.solver_v5 import SolverV5

    solver = object.__new__(SolverV5)
    cands = [
        NS(center=np.array([0.75, -0.14, 0.203]), radius=0.0548, normal=np.array([0.0, 0.0, 1.0])),
        NS(center=np.array([0.71, -0.27, 0.267]), radius=0.0548, normal=np.array([0.0, 0.0, 1.0])),
        NS(center=np.array([0.41, -0.13, 0.066]), radius=0.0548, normal=np.array([0.0, 0.0, 1.0])),
    ]
    picked_drawer = solver._select_bowl_by_spatial_ref(None, cands, None, SpatialRef("from", ("top_drawer",)))
    picked_cab = solver._select_bowl_by_spatial_ref(None, cands, None, SpatialRef("from", ("cabinet_top",)))
    picked_stove = solver._select_bowl_by_spatial_ref(None, cands, None, SpatialRef("from", ("stove",)))
    assert picked_drawer is cands[0]
    assert picked_cab is cands[1]
    assert picked_stove is cands[2]


def test_r14_v7_bowls_transfer_retries_deeper_after_empty_slip(monkeypatch):
    from cap_harness.vericap.libero40 import bowls

    depths_seen: list[float] = []
    rim = NS(center=np.array([0.41, -0.13, 0.066]), radius=0.058, normal=np.array([0.0, 0.0, 1.0]))

    def fake_plan(_bot, _frame, _rim, target, **kw):
        depths_seen.append(float(kw.get("grip_depth", -1.0)))
        grip = np.array([0.41, -0.082, 0.066 - kw.get("grip_depth", 0.009)])
        return bowls.Transfer(np.eye(3), grip, target + [0.0, 0.0, 0.05], 0.225, 0)

    class FakeBot:
        def __init__(self):
            self.width = 0.99
            self.steps = 0
            self.p = np.array([0.45, 0.0, 0.26])
            self.R = np.eye(3)
            self.q = np.zeros(7)

        def close(self):
            self.width = 0.012 if len(depths_seen) == 1 else 0.080

        def open(self):
            self.width = 0.98

        def move(self, p, _R, **_kw):
            self.p = np.asarray(p, float)
            self.steps += 10
            return True

        def hold(self):
            pass

        def observe(self):
            return NS()

        def event(self, *_a, **_kw):
            pass

    monkeypatch.setattr(bowls, "_plan", fake_plan)
    monkeypatch.setattr(bowls, "_move", lambda bot, p, R, **kw: bot.move(p, R, **kw))
    monkeypatch.setattr(bowls, "release_for_retreat", lambda bot, **_kw: (bot.open(), True)[1])
    monkeypatch.setattr(bowls, "rims", lambda _frame: [rim])
    ok = bowls.transfer(FakeBot(), NS(), rim, np.array([0.71, 0.19, 0.01]))
    assert ok is True
    assert depths_seen == [0.009, 0.013]


def test_r14_v8_rotated_cabinet_top_detected_and_clutter_rejected():
    from cap_harness.vericap.libero40 import bowls_vision as bv

    xs, ys = np.meshgrid(np.linspace(-0.125, 0.125, 50), np.linspace(-0.095, 0.095, 40))
    theta = np.radians(22.0)
    cs, sn = np.cos(theta), np.sin(theta)
    rx = cs * xs - sn * ys + 0.68
    ry = sn * xs + cs * ys - 0.29
    rz = np.full_like(rx, 0.215)
    xyz = np.zeros((100, 100, 3), dtype=float)
    xyz[:40, :50, 0] = rx
    xyz[:40, :50, 1] = ry
    xyz[:40, :50, 2] = rz
    got = bv.cabinet(NS(xyz=xyz))
    assert got is not None
    assert np.allclose(got, [0.68, -0.29, 0.215], atol=0.004)
    # Too-small elevated plane must still be rejected
    small = np.zeros((100, 100, 3), dtype=float)
    sxs, sys_ = np.meshgrid(np.linspace(-0.06, 0.06, 40), np.linspace(-0.05, 0.05, 40))
    small[:40, :40, 0] = sxs + 0.68
    small[:40, :40, 1] = sys_ - 0.29
    small[:40, :40, 2] = 0.215
    assert bv.cabinet(NS(xyz=small)) is None


def test_r14_v11_rotated_cross_rejected_by_cabinet_pca():
    from cap_harness.vericap.libero40 import bowls_vision as bv

    theta = np.radians(22.0)
    cs, sn = np.cos(theta), np.sin(theta)
    xs1, ys1 = np.meshgrid(np.linspace(-0.125, 0.125, 60), np.linspace(-0.012, 0.012, 12))
    xs2, ys2 = np.meshgrid(np.linspace(-0.012, 0.012, 12), np.linspace(-0.095, 0.095, 60))
    px = np.r_[xs1.ravel(), xs2.ravel()]
    py = np.r_[ys1.ravel(), ys2.ravel()]
    rx = cs * px - sn * py + 0.68
    ry = sn * px + cs * py - 0.29
    xyz = np.zeros((1, len(rx), 3), dtype=float)
    xyz[0, :, 0] = rx
    xyz[0, :, 1] = ry
    xyz[0, :, 2] = 0.215
    assert bv.cabinet(NS(xyz=xyz)) is None


@pytest.mark.parametrize("remaining", [10, 32])
def test_cup_sliver_requires_calibrated_geometry_and_foreground_edge(remaining):
    cp, f0, origin = _make_cup_scene()
    rows, cols = cp.samples[0][0]
    assert remaining < len(rows) * .25
    mask = np.zeros_like(f0.depth, dtype=bool)
    mask[rows[:-remaining], cols[:-remaining]] = True
    xyz, dep = _apply_ray_depth(f0.xyz, f0.depth, origin, mask, -.060)
    clean = _projected_frame(xyz, dep, f0.rgb, origin)
    assert np.allclose(cp.visible_upper_wall(clean), 0)
    visible = np.zeros_like(mask)
    visible[rows[-remaining:], cols[-remaining:]] = True
    black = f0.rgb.copy()
    black[visible] = 0
    assert cp.visible_upper_wall(_projected_frame(xyz, dep, black, origin)) is None
    shifted, moved = _apply_ray_depth(xyz, dep, origin, visible, -.003)
    assert cp.visible_upper_wall(_projected_frame(shifted, moved, f0.rgb, origin)) is None

    edge = rows[-remaining], cols[-remaining]
    assert mask[edge[0] - 1, edge[1]]
    for colour in ([0, 0, 0], [100, 80, 0]):
        changed = f0.rgb.copy()
        changed[edge] = colour
        assert cp.visible_upper_wall(_projected_frame(xyz, dep, changed, origin)) is None
    dim = f0.rgb.copy()
    dim[edge] = [105, 0, 0]
    result = cp.visible_upper_wall(_projected_frame(xyz, dep, dim, origin))
    if remaining < 25:
        assert result is None
    else:
        assert np.allclose(result, 0)
        # Edge pixels never count toward the 25 exact residuals or any offset.
        for count in (7, 8):
            boundary = f0.rgb.copy()
            boundary[rows[-remaining:][:count], cols[-remaining:][:count]] = [105, 0, 0]
            match = cp.visible_upper_wall(_projected_frame(xyz, dep, boundary, origin))
            assert (match is not None) == (remaining - count >= 25)
        dim[rows[-1], cols[-1]] = [105, 0, 0]
        assert cp.visible_upper_wall(_projected_frame(xyz, dep, dim, origin)) is None


def test_r14_v11_quota_calendar_validation_and_long_transient_retry(monkeypatch):
    import subprocess

    import vericap_author_quota as quota

    with pytest.raises(quota.QuotaUnavailable, match="invalid_reset"):
        quota.parse_agy_usage(
            "Gemini Models Weekly Limit Remaining 50% 2026-02-31 12:00 CST\n"
            "Gemini Models Five Hour Limit Remaining 90% 2026-12-24 12:00 CST\n"
        )
    with pytest.raises(quota.QuotaUnavailable, match="malformed_gemini_line"):
        quota.parse_agy_usage(
            "Gemini Models garbage line\n"
            "Gemini Models Weekly Limit Remaining 50% 2026-12-29 00:37 CST\n"
            "Gemini Models Five Hour Limit Remaining 90% 2026-12-24 12:00 CST\n"
        )

    calls = {"n": 0}
    sleeps: list[float] = []

    def fake_run(*_a, **_kw):
        calls["n"] += 1
        if calls["n"] <= 3:
            return subprocess.CompletedProcess(["agy", "usage"], 1, stdout="", stderr="transient")
        if calls["n"] == 4:
            return subprocess.CompletedProcess(["agy", "usage"], 0, stdout="", stderr="")
        return subprocess.CompletedProcess(
            ["agy", "usage"],
            0,
            stdout=(
                "Gemini Models\tWeekly Limit Remaining\t16%\t2026-12-28T16:37:31Z\n"
                "Gemini Models\tFive Hour Limit Remaining\t91%\t2026-12-24T07:53:52Z\n"
            ),
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(quota.time, "sleep", lambda s: sleeps.append(s))
    info = quota._read_agy_usage_live()
    assert info["weekly_remaining_percent"] == 16.0
    assert calls["n"] == 5
    assert sleeps == [3.0, 8.0, 15.0, 25.0]


def test_r14_v11_balance_walls_prefers_18mm_sloped_inset():
    from cap_harness.vericap.programs import geometry

    basket = NS(span=np.array([0.1681, 0.1681], dtype=float), kind="basket")
    can = NS(span=np.array([0.06824, 0.06824], dtype=float), kind="can")
    occ = [(np.array([-0.0004213, -0.0443453]), np.array([0.0395274, 0.0203640]))]
    locs = list(geometry.general_footprints(basket, [can], occ, balance_walls=True))
    best_loc, best_m = max(locs, key=lambda x: x[1])
    assert abs(float(best_loc[0][1]) - 0.021032) < 1e-4
    assert best_m >= 0.006


def test_r14_v11_verify_frozen_sources_rejects_extra_py(tmp_path, monkeypatch):
    import vericap_r12_host as host

    fake_repo = tmp_path / "repo"
    snap = tmp_path / "snap"
    pkg = fake_repo / "src/cap_harness/vericap"
    pkg.mkdir(parents=True)
    snap_pkg = snap / "src/cap_harness/vericap"
    snap_pkg.mkdir(parents=True)
    (pkg / "extra_untracked.py").write_text("X = 1\n", encoding="utf-8")
    monkeypatch.setattr(host, "REPO", fake_repo)
    monkeypatch.setattr(host, "host_manifest_files", list)
    with pytest.raises(ValueError, match="un-snapshotted source file"):
        host.verify_frozen_sources(snap)


def test_r14_v12_box_in_bin_ignores_grey_wall_and_rediscovers_bounced_box():
    from cap_harness.vericap.programs.transfer_evidence import box_in_bin

    basket = NS(top=np.array([0.5, 0.26, 0.16]), span=np.array([0.16, 0.16]))
    expected = np.array([0.0, -0.04])
    extents = np.array([0.04, 0.02])
    sig = np.array([[0.25, 0.28, 0.33], [0.30, 0.32, 0.38], [0.333, 0.336, 0.46]])
    H, W = 20, 40
    xyz = np.zeros((H, W, 3), dtype=float)
    rgb = np.full((H, W, 3), 102, dtype=np.uint8)  # uniform grey basket wall
    xs = np.linspace(-0.045, 0.045, W)
    ys = np.linspace(-0.06, 0.06, H)
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            xyz[r, c] = [0.5 + x, 0.26 + y, 0.08]
    # Grey wall only at expected -Y must NOT falsely confirm the box
    assert box_in_bin(NS(xyz=xyz, rgb=rgb), basket, expected, extents, sig) is None
    # Actual blue box rested on the opposite +Y side must be rediscovered accurately
    blue_mask = (np.abs(xs[None, :]) <= 0.035) & (np.abs(ys[:, None] - 0.036) <= 0.018)
    rgb[blue_mask] = [60, 75, 115]
    xyz[blue_mask, 2] = 0.055
    found = box_in_bin(NS(xyz=xyz, rgb=rgb), basket, expected, extents, sig)
    assert found is not None
    assert found[1] > 0.020
    assert abs(found[0]) < 0.015


def test_sightline_side_uses_observed_camera_and_source():
    origin = np.array([1., 0., .6])
    samples = ((None, np.array([[.4, -.01, .09], [.4, .01, .03]])),)
    profile = BottleProfile((1, 2, 3), samples, origin=origin)
    target = np.array([.65, .0, 0.])
    source = np.array([.61, .14, .01])
    choose = geometry.sightline_side
    np.testing.assert_allclose(choose(profile, source, target), [0., 1.])
    np.testing.assert_allclose(choose(profile, source * [1, -1, 1], target), [0., -1.])
    assert choose(None, source, target) is None
    assert choose(replace(profile, origin=None), source, target) is None
    assert choose(profile, source, target + [0., .15, 0.]) is None
    assert choose(profile, source, target - [.3, 0., 0.]) is None
    assert choose(profile, target, target) is None


def test_low_box_entry_sweeps_loaded_corner_and_low_leg():
    chain = np.array([[.56, .18, .22], [.71, .18, .22], [.71, .18, .05], [.71, 0., .05]])
    args = (chain, down(), (.036, .108, .09), np.array([.04, .08]), .02, np.array([0., -.02, .01]), .003)
    table = np.array([[.71, .06, 0.]])
    assert geometry.low_box_entry_clear(table, *args)
    for obstacle in ([.63, .18, .22], [.71, .18, .15], [.71, .08, .05], [.71, .08, .125]):
        assert not geometry.low_box_entry_clear(np.vstack([table, obstacle]), *args)
    assert not geometry.low_box_entry_clear(np.empty((0, 3)), *args)


def test_side_entry_grip_respects_end_allowance_and_direction():
    part = NS(kind="box", top=np.array([.61, .12, .008]), span=np.array([.078, .04]))
    empty = np.empty((0, 3))
    grasp = geometry.constrained_package_grasp
    original = grasp(part, empty, approach="tilted")
    farther = grasp(part, empty, approach="tilted", prefer_end=True)
    reverse = grasp(part, empty, approach="tilted", prefer_end=True, avoid_sides=("+x",))
    assert original[0][0] - part.top[0] == pytest.approx(.016)
    assert farther[0][0] - part.top[0] == pytest.approx(.023)
    assert reverse[0][0] - part.top[0] == pytest.approx(-.023)


def test_open_finger_return_can_require_extra_height():
    chain = np.array([[.71, .18, .045], [.71, 0., .045]])
    # A narrow package clears the point with closed jaws. The open jaw
    # crosses it on the return stroke, below the palm and outside the box.
    args = (down(), (.036, .108, .09), np.array([.04, .08]), .02, np.array([0., -.02, .01]), .003)
    obstacle = np.array([[.765, .08, .04]])
    assert not geometry.low_box_entry_clear(obstacle, chain, *args)
    assert geometry.low_box_entry_clear(obstacle, chain + [0, 0, .010], *args)


def test_side_landing_reserves_plate_margin_without_moving_binding():
    center = np.array([.68, 0., .004])
    span = np.array([.08, .06])
    side = np.array([0., -1.])
    for radius, shift in ((.055, 0.), (.063, .003), (.08, .008)):
        landing = geometry.side_landing(center, radius, span, side, np.array([1., -.04, .7]))
        np.testing.assert_allclose(landing, [.68, -shift, .004])
    for distance, shift in ((.001, 0.), (.005, .005), (-.006, 0.)):
        camera = np.array([1., -distance, .7])
        landing = geometry.side_landing(center, .08, span, side, camera)
        np.testing.assert_allclose(landing, [.68, -shift, .004])
    np.testing.assert_allclose(center, [.68, 0., .004])


def test_jaw_correction_is_only_applied_for_measurable_skew():
    from cap_harness.vericap.programs.solver_v5 import _skewed_jaw_basis

    for sign in (-1, 1):
        for angle in (0., .06):
            assert _skewed_jaw_basis(down(np.pi / 2 + sign * angle)) is None
        rotation = down(np.pi / 2 + sign * .22)
        basis = _skewed_jaw_basis(rotation)
        assert basis is not None
        np.testing.assert_allclose(basis.T @ rotation, down(np.pi / 2), atol=1e-12)
