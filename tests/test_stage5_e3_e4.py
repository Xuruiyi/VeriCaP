"""Stage 5E-E3/E4 and template-decoupled variant unit tests."""

from __future__ import annotations

import ast
from dataclasses import replace
import inspect
from pathlib import Path
import sys
import textwrap

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from vericap_migrate_v5 import PublicPlatformBot
from vericap_robocasa_probe import (
    OFFICIAL_ROBOCASA_TASKS,
    probe_robocasa_environment,
    validate_non_official_dev_task,
)
from vericap_variants_v5 import generate_targeted_variant

from cap_harness.vericap.programs.calibration import Possession, pick_place_plan
from cap_harness.vericap.programs.capabilities import libero_panda_capability
from cap_harness.vericap.programs.semantics import verify_program
from cap_harness.vericap.programs.skills import default_skill_registry


def test_shared_pick_place_plan_stages():
    steps = pick_place_plan(np.array([0.0, -0.14, 0.025]), np.array([0.0, -0.02, 0.025]))
    names = [s.stage for s in steps]
    assert names == [
        "approach_open",
        "descend_open",
        "close_grasp",
        "lift_carry",
        "transit_above",
        "lower_place",
        "open_release",
        "retreat_clear",
    ]
    assert steps[0].grip == 1.0 and steps[2].grip == 0.0 and steps[6].grip == 1.0
    assert steps[-1].hold_ticks == 10


def test_dual_arm_possession_rejects_unsupported_and_accepts_verified_handoff():
    own = Possession()
    assert own.acquire("primary", both_pads=True, rise=0.09, drift=0.002)
    assert not own.handoff("primary", "secondary", receiver_supported=False, giver_clear=False)
    assert not own.handoff("primary", "secondary", receiver_supported=True, giver_clear=False)
    assert own.owner == "primary"
    assert own.handoff("primary", "secondary", receiver_supported=True, giver_clear=True)
    assert own.owner == "secondary"


def test_robocasa_probe_preserves_official_20_task_boundary():
    report = probe_robocasa_environment()
    assert report["stage"] == "5E-E4"
    assert len(OFFICIAL_ROBOCASA_TASKS) == 20
    assert report["non_official_dev_policy"]["forbidden_official_tasks_count"] == 20
    assert report["status"] in ("blocked", "ready_for_dev_bringup")
    assert report["asset_bundle"]["full_compressed_gb"] > 9.0
    validate_non_official_dev_task("Kitchen")
    for official in OFFICIAL_ROBOCASA_TASKS:
        with pytest.raises(ValueError, match="official evaluation task"):
            validate_non_official_dev_task(official)


def test_e3_public_platform_bot_uses_no_ground_truth_and_checks_dual_capability():
    tree = ast.parse(textwrap.dedent(inspect.getsource(PublicPlatformBot)))
    called_attrs = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "block" not in called_attrs and "grasp" not in called_attrs

    reg = default_skill_registry()
    single_cap = libero_panda_capability()
    dual_cap = replace(
        single_cap,
        supported_primitives=(*single_cap.supported_primitives, "dual_arm"),
    )
    ver_block = verify_program(
        'place("red_block", "target_zone")',
        "Put the red block on the target zone",
        skill_checker=reg,
        capability=single_cap,
    )
    assert ver_block.ok_to_execute

    ver_dual_single = verify_program(
        'handover("red_bar", "secondary_arm")',
        "Hand over the red bar to the secondary arm",
        skill_checker=reg,
        capability=single_cap,
    )
    assert not ver_dual_single.ok_to_execute and ver_dual_single.skill_status == "missing_skill"

    ver_dual_ok = verify_program(
        'handover("red_bar", "secondary_arm")',
        "Hand over the red bar to the secondary arm",
        skill_checker=reg,
        capability=dual_cap,
    )
    assert ver_dual_ok.ok_to_execute


def test_template_decoupled_variants_for_non_can_kitchen_template(tmp_path):
    v_base = generate_targeted_variant("kitchen_cheese_receiver", (), 71, tmp_dir=tmp_path)
    assert v_base.valid and v_base.instruction == "Put the cream cheese on the bowl"

    v_plate = generate_targeted_variant(
        "kitchen_cheese_receiver", ("receiver_to_plate", "paraphrase", "position_shift"), 72, tmp_dir=tmp_path
    )
    assert v_plate.valid
    assert v_plate.declaration["native_goal"] == [["on", "cream_cheese_1", "plate_1"]]
    assert verify_program('place("cream_cheese", "plate")', v_plate.instruction).ok_to_execute

    v_bad = generate_targeted_variant("kitchen_cheese_receiver", ("unknown_transform",), 73)
    assert not v_bad.valid and "unsupported transform" in v_bad.invalid_reason


def test_r3_e3_possession_separates_visual_error_and_held_drift_without_clamping():
    """5E-E3: Possession checks visual estimation error and held-object drift separately with zero clamping."""
    own = Possession()
    assert own.acquire("primary", both_pads=True, rise=0.14, visual_error=0.01716, held_drift=0.004)
    assert own.last_visual_error_m == pytest.approx(0.01716)
    assert own.last_held_drift_m == pytest.approx(0.004)

    # Visual error exceeding 25 mm fails cleanly
    own_bad_vis = Possession()
    assert not own_bad_vis.acquire("primary", both_pads=True, rise=0.14, visual_error=0.030, held_drift=0.002)
    assert own_bad_vis.owner is None

    # Held-object drift exceeding 10 mm fails cleanly even when visual error is tiny
    own_bad_drift = Possession()
    assert not own_bad_drift.acquire("primary", both_pads=True, rise=0.14, visual_error=0.005, held_drift=0.015)
    assert own_bad_drift.owner is None


def test_r3_e3_modular_bot_has_no_monolithic_executors_or_drift_clamp():
    """5E-E3: PublicPlatformBot exposes only embodiment primitives; shared logic lives in calibration.py with no clamp."""
    import cap_harness.vericap.programs.calibration as cal_mod

    assert not hasattr(PublicPlatformBot, "execute_block_transfer")
    assert not hasattr(PublicPlatformBot, "execute_dual_arm_handover")
    assert hasattr(cal_mod, "execute_shared_block_transfer")
    assert hasattr(cal_mod, "execute_shared_dual_arm_handover")

    mig_src = (Path(__file__).resolve().parents[1] / "scripts/vericap_migrate_v5.py").read_text(encoding="utf-8")
    cal_src = inspect.getsource(cal_mod)
    assert "min(drift_pub" not in mig_src and "min(drift_pub" not in cal_src
    assert "handoff_discrepancy_clamped=False" in cal_src

    # Probe no longer hardcodes 483 KB/s without network probing
    rep = probe_robocasa_environment(probe_network=False)
    assert rep["asset_bundle"]["measured_host_throughput_kb_s"] is None

    # Sandbox creation enforces official 20-task guard BEFORE touching robosuite/robocasa
    from vericap_robocasa_sandbox import create_sandbox_env

    for official in OFFICIAL_ROBOCASA_TASKS:
        with pytest.raises(ValueError, match="official evaluation task"):
            create_sandbox_env(official)


def test_r4_e3_possession_rejects_missing_probe_frame_and_dual_handover_requires_coupled_load():
    """R4 E3: Missing second probe frame NEVER passes; unloaded stroke-limited gripper NEVER passes."""
    from cap_harness.vericap.programs.calibration import (
        execute_shared_dual_arm_handover,
        locate_block_geometry,
    )

    # 1. Missing second probe frame (held_drift=None) MUST return False!
    own = Possession()
    assert not own.acquire("primary", both_pads=True, rise=0.14, visual_error=0.004, held_drift=None)
    assert own.owner is None

    # 2. Helper to synthesize a clean red-object pinhole frame at a given world xyz + size
    def make_red_frame(center_xyz: np.ndarray, half_size=(0.025, 0.025, 0.025)):
        H, W = 128, 128
        K = np.array([[320.0, 0.0, 64.0], [0.0, 320.0, 64.0], [0.0, 0.0, 1.0]])
        # Overhead camera at [0, 0, 1.5] looking straight down (-Z)
        T = np.eye(4)
        T[:3, 3] = [0.0, 0.0, 1.5]
        # camera +z = -world z, camera +x = +world x, camera +y = -world y
        T[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        rgb = np.full((H, W, 3), 200, dtype=np.uint8)
        depth = np.full((H, W), 1.5, dtype=float)
        # Render top face of red box onto pixel grid
        top_z = float(center_xyz[2] + half_size[2])
        cam_z = 1.5 - top_z
        for v in range(H):
            for u in range(W):
                wx = (u + 0.5 - 64.0) * cam_z / 320.0
                wy = -(v + 0.5 - 64.0) * cam_z / 320.0
                if (
                    abs(wx - center_xyz[0]) <= half_size[0]
                    and abs(wy - center_xyz[1]) <= half_size[1]
                ):
                    rgb[v, u] = [240, 10, 10]
                    depth[v, u] = cam_z
        return type("F", (), {"rgb": rgb, "depth": depth, "K": K, "T": T})()

    # 2a. Dynamic geometry measurement adapts to changed block height (36 mm half-height vs 20 mm)
    tall_gt = np.array([0.03, -0.15, 0.036])
    f_tall = make_red_frame(tall_gt, (0.025, 0.025, 0.036))
    tall_geom = locate_block_geometry(f_tall.rgb, f_tall.depth, f_tall.K, f_tall.T)
    assert tall_geom is not None
    assert abs(tall_geom["half_height_m"] - 0.036) < 0.003
    assert np.linalg.norm(tall_geom["center"][:2] - tall_gt[:2]) < 0.008

    short_gt = np.array([-0.02, -0.14, 0.020])
    f_short = make_red_frame(short_gt, (0.021, 0.021, 0.020))
    short_geom = locate_block_geometry(f_short.rgb, f_short.depth, f_short.K, f_short.T)
    assert short_geom is not None
    assert abs(short_geom["half_height_m"] - 0.020) < 0.003

    # 3. Synthetic dual-arm bot testing all 4 E3 handover conditions:
    #    (a) missing second probe frame -> refused
    #    (b) aligned but loose grip (unloaded) -> refused
    #    (c) empty gripper + restricted stroke (4 mm) + spoofed aperture -> refused!
    #    (d) coupled load-bearing handover -> accepted!
    class FakeDualBot:
        def __init__(self, *, coupled_load: bool, bar_moves: bool, stroke_cap: float | None = None):
            self.coupled_load = coupled_load
            self.bar_moves = bar_moves
            self.stroke_cap = stroke_cap
            self.t0 = np.array([0.0, -0.12, 0.25], dtype=float)
            self.t1 = np.array([0.0, 0.20, 0.25], dtype=float)
            self.q0 = np.zeros(7, dtype=float)
            self.q1 = np.zeros(7, dtype=float)
            self.ap0 = 1.0
            self.ap1 = 1.0
            self.bar = np.array([0.0, -0.12, 0.025], dtype=float)
            self.holding0 = False
            self.holding1 = False
            self.events: list[tuple[str, dict]] = []
            self.public_measurements: dict = {}

        def tcp(self, i=0):
            return self.t0.copy() if i == 0 else self.t1.copy()

        def joints(self, i=0):
            return self.q0.copy() if i == 0 else self.q1.copy()

        def aperture(self, i=0):
            return self.ap0 if i == 0 else self.ap1

        def observe(self, camera="bench"):
            return make_red_frame(self.bar, (0.090, 0.025, 0.025))

        def event(self, name, **kw):
            self.events.append((name, kw))

        def hold_arm(self, *, grip0=1.0, grip1=1.0, ticks=5, q0_override=None, q1_override=None):
            self.ap0 = 0.48 if grip0 < 0.5 else 1.0
            self.ap1 = 0.48 if (grip1 < 0.5 and self.coupled_load) else (0.02 if grip1 < 0.5 else 1.0)
            self.holding0 = grip0 < 0.5
            self.holding1 = grip1 < 0.5 and self.coupled_load

        def drive(self, target, grip, *, arm_i=0, other_q=None, other_grip=1.0, tol=0.004, max_iters=220):
            tgt = np.asarray(target, dtype=float).copy()
            if arm_i == 0:
                prev = self.t0.copy()
                self.t0 = tgt
                self.ap0 = 0.48 if grip < 0.5 else 1.0
                if grip < 0.5:
                    if self.holding0:
                        self.bar = self.bar + (tgt - prev)
                    self.holding0 = True
                else:
                    self.holding0 = False
            else:
                prev = self.t1.copy()
                delta = tgt - prev
                if self.stroke_cap is not None and abs(delta[2]) > self.stroke_cap:
                    tgt[2] = prev[2] + np.sign(delta[2]) * self.stroke_cap
                self.t1 = tgt
                dz = float(self.t1[2] - prev[2])
                if grip < 0.5 and dz > 0.003:
                    if self.bar_moves:
                        self.bar[2] += 0.005
                    if self.coupled_load:
                        self.t0[2] += 0.0025
                        self.q0[0] += 0.004

    hz = np.array([0.0, 0.0, 0.19])

    # (a) Missing second probe frame -> unknown verdict (None) & giver release refused!
    bot_miss = FakeDualBot(coupled_load=True, bar_moves=True)
    ev_miss = execute_shared_dual_arm_handover(
        bot_miss,
        bot_miss.observe(),
        handover_zone=hz,
        half_height=0.025,
        drop_receiver_probe_frame=True,
    )
    assert ev_miss["verdict"] is None
    assert ev_miss["giver_release_refused"] is True
    assert ev_miss["support_verification"]["probe_frames_complete"] is False

    # (b) Aligned on bar end but loose grip + spoofed aperture -> refused!
    bot_loose = FakeDualBot(coupled_load=False, bar_moves=False)
    ev_loose = execute_shared_dual_arm_handover(
        bot_loose,
        bot_loose.observe(),
        handover_zone=hz,
        half_height=0.025,
        receiver_loose_grip=True,
        spoof_receiver_aperture=0.50,
    )
    assert ev_loose["verdict"] is False
    assert ev_loose["giver_release_refused"] is True
    assert ev_loose["support_verification"]["probe_primary_load_coupled"] is False

    # (c) Empty gripper + stroke capped at 4 mm (< 9.5 mm) + spoofed aperture -> MUST BE REFUSED!
    bot_empty_cap = FakeDualBot(coupled_load=False, bar_moves=False, stroke_cap=0.004)
    ev_cap = execute_shared_dual_arm_handover(
        bot_empty_cap,
        bot_empty_cap.observe(),
        handover_zone=hz,
        half_height=0.025,
        receiver_approach_offset=np.array([0.0, 0.075, 0.0]),
        spoof_receiver_aperture=0.50,
        receiver_probe_stroke_limit_m=0.004,
    )
    assert ev_cap["verdict"] is False
    assert ev_cap["giver_release_refused"] is True
    assert ev_cap["support_verification"]["probe_tcp1_dz_m"] <= 0.0045
    assert ev_cap["support_verification"]["probe_co_moved"] is False
    assert ev_cap["support_verification"]["probe_primary_load_coupled"] is False

    # (d) Normal coupled load-bearing handover -> accepted!
    bot_ok = FakeDualBot(coupled_load=True, bar_moves=True)
    ev_ok = execute_shared_dual_arm_handover(
        bot_ok, bot_ok.observe(), handover_zone=hz, half_height=0.025
    )
    assert ev_ok["verdict"] is True
    sv_ok = bot_ok.public_measurements["support_verification"]
    assert sv_ok["probe_frames_complete"] is True
    assert sv_ok["probe_co_moved"] is True
    assert sv_ok["probe_primary_load_coupled"] is True


def test_r4_e4_kitchen_manip_policy_isolation_and_shared_program():
    """R4 E4: RoboCasa kitchen manipulation uses shared verified program, zero policy GT access, non-official env."""
    import vericap_robocasa_manip as e4m

    assert "DevKitchenCounterManip" not in OFFICIAL_ROBOCASA_TASKS
    assert len(e4m.DEV_START_CONFIGS) >= 2
    assert e4m.DEV_START_CONFIGS["start_a"]["base_init_xy"] != e4m.DEV_START_CONFIGS["start_b"]["base_init_xy"]
    assert verify_program(e4m.SHARED_PROGRAM, e4m.INSTRUCTION).ok_to_execute

    for fn in (e4m.PublicKitchenBot, e4m.run_shared_kitchen_program):
        src = textwrap.dedent(inspect.getsource(fn))
        assert "dev_block" not in src and "dev_pad" not in src
        assert "_extract_gt_state" not in src and "sim.data" not in src
