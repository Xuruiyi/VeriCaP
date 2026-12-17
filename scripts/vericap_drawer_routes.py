"""Build and exercise a task-32 route on a held-bottle fixture or from reset."""

import argparse
import ast
import json
from pathlib import Path
import runpy
from time import monotonic

import numpy as np

from cap_harness.api import CapApi
from cap_harness.artifacts import atomic_json
from cap_harness.libero.adapter import LiberoAdapter
import cap_harness.run as host
from cap_harness.runtime import compile_program
from cap_harness.validation.evaluators import vericap_contact
from cap_harness.vericap.release import read_json
from scripts.vericap_feedback_packet import archived_trace

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "validation-artifacts"
GRASP = ARCHIVE / "vericap-task32-grasp-path-batch1"
BASE = GRASP / "policy"
CAP = 1500
BOTTLE = "ketchup bottle"
DRAWER = "interior of open white top drawer"
PARENT_ROUTE = """def carry(bottle_label, drawer_label, lower, retreat):
    return move_to_pose(lower, tolerance=.010, max_steps=350).ok
"""
LOWER = """    if not move_to_pose(release_pose, tolerance=.010, max_steps=350).ok:
        return {"ok": False, "stage": "lower_into_drawer"}"""
ROUTE_CALL = """    if not vericap_skill("carry", bottle_label, drawer_label, release_pose, above_drawer):
        return {"ok": False, "stage": "carry_route"}"""
REST = """    vericap_check("anchor", bottle_label)
    if not open_gripper().ok:
        return {"ok": False, "stage": "release"}
    if not move_to_pose(above_drawer, tolerance=.015, max_steps=350).ok:
        return {"ok": False, "stage": "withdraw"}
    released = vericap_check("released", bottle_label).get("verdict")
    contained = vericap_check("contained", bottle_label, receiver=drawer_label).get("verdict")
    return {"ok": released is not False and contained is not False,
            "released": released, "contained": contained}
"""
ROUTE_TOOLS = frozenset({
    "get_robot_state", "get_observation", "localize_object", "segment_text",
    "mask_to_point_cloud", "estimate_geometry", "solve_ik", "move_to_pose", "move_to_joints",
})


def vectors(path, stop):
    actions = {}
    with path.open() as journal:
        for line in journal:
            row = json.loads(line)
            if row["step"] <= stop and not row.get("scoring_only") and row.get("phase", "returned") == "returned":
                if row["step"] in actions:
                    raise ValueError(f"duplicate native control at step {row['step']}")
                actions[row["step"]] = row["action"]
    if sorted(actions) != list(range(1, stop + 1)):
        raise ValueError("incomplete returned native prefix")
    return [actions[index] for index in range(1, stop + 1)]


def fixture(seed):
    if seed == 506:
        previous = GRASP / "matched/506/candidate/first"
        run = ROOT / read_json(previous / "receipt.json")["run"]
        moves = [call for call in archived_trace(run, 728) if call["tool"] == "move_to_pose"]
        transfer, lower = moves[-2:]
        if (transfer["end_step"], lower["start_step"], lower["ok"]) != (378, 378, False):
            raise ValueError("held-bottle archive changed")
        return {
            "source": run, "path": run / "episode/native-actions.jsonl", "step": 378,
            "reset": read_json(previous / "reset.json"), "fork": None,
            "lower": lower["input"]["args"][0], "retreat": transfer["input"]["args"][0],
        }
    if seed == 482:
        parent = ARCHIVE / "vericap-action-repair-round/drawer/calibration/482/candidate2"
        lower, _, retreat = read_json(parent / "executed-plan.json")["commands"]
        run = ROOT / read_json(parent / "public.json")["run"]
    elif seed == 504:
        parent = ARCHIVE / "vericap-evidence-contact-round/payload/fresh/504/sync"
        public = read_json(parent / "public.json")
        run = ROOT / public["source_run"]
        lower = next(call for call in public["operations"] if call["name"] == "lower")
        pos = lower["pose"]["position"]
        retreat = {"pose": lower["pose"] | {"position": [pos[0], pos[1], pos[2] + .15]}}
    else:
        raise ValueError("the held-bottle fixtures are 482, 504 and 506")
    evidence = read_json(parent / "independent.json")
    return {
        "source": run, "path": parent / "ticks.jsonl", "step": evidence["prefix"]["step"],
        "reset": evidence["reset"], "fork": evidence["prefix"],
        "lower": lower["pose"], "retreat": retreat["pose"],
    }


def check_route(source):
    tree = ast.parse(source)
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    if len(functions) != len(tree.body) or functions.keys() & ROUTE_TOOLS:
        raise ValueError("a route must contain uniquely named plain functions")
    entry = functions.get("carry")
    if entry is None or [arg.arg for arg in entry.args.args] != ["bottle_label", "drawer_label", "lower", "retreat"]:
        raise ValueError("expected carry(bottle_label, drawer_label, lower, retreat)")
    compile_program(source, public_names=ROUTE_TOOLS)


def pose_literal(pose):
    return f"Pose({tuple(pose['position'])!r}, {tuple(pose['quaternion_wxyz'])!r}, {pose['frame']!r})"


def compose(source, fork):
    check_route(source)
    if fork is None:
        parent = (BASE / "normal-reference.py").read_text()
        if parent.count(LOWER) != 1:
            raise ValueError("ordinary caller placement anchor changed")
        return parent.replace(LOWER, ROUTE_CALL)
    return f"""def finish_drawer():
    bottle_label = {BOTTLE!r}
    drawer_label = {DRAWER!r}
    release_pose = {pose_literal(fork['lower'])}
    above_drawer = {pose_literal(fork['retreat'])}
{ROUTE_CALL}
{REST}

result = finish_drawer()
"""


def bind_route(output, route):
    entry = "\n\ndef skill(bottle_label, drawer_label, lower, retreat):\n    return carry(bottle_label, drawer_label, lower, retreat)\n"
    (output / "route.py").write_text(route)
    (output / "carry.py").write_text(route + entry)
    skills = read_json(BASE / "skillset.json")
    for version in skills.values():
        version["source"] = str(BASE / version["source"])
    skills["carry"] = {"version": output.parent.name, "source": "carry.py"}
    atomic_json(output / "skillset.json", skills)
    manifest = read_json(BASE / "manifest.json")
    manifest["open_skillset"] = "skillset.json"
    manifest["contact_audit_file"] = str(BASE / manifest["contact_audit_file"])
    manifest["version"] = "drawer-route-development"
    atomic_json(output / "manifest.json", manifest)
    return output / "manifest.json"


def select(candidates, reference):
    """Give N and Q the same candidate receipts, with the parent first on ties."""
    def native(row):
        return sum(cell["native_stop"] is True for cell in row["cells"]), sum(
            cell["native_first"] is not None for cell in row["cells"]
        )

    def physical(row):
        return sum(cell["physical"] is True for cell in row["cells"])

    positive = {cell["seed"] for cell in reference["cells"] if cell["physical"] is True}
    eligible = [reference]
    for row in candidates:
        complete = {cell["seed"] for cell in row["cells"]} == {cell["seed"] for cell in reference["cells"]}
        if complete and all(
            cell["protection"] is True and
            (cell["seed"] not in positive or (cell["physical"] is True and cell["changed"] is True))
            for cell in row["cells"]
        ):
            eligible.append(row)
    return {
        "N": max([reference, *candidates], key=native)["id"],
        "Q": max(eligible, key=physical)["id"],
        "Q_eligible": [row["id"] for row in eligible],
    }


def simulation(seed, output, route, use_fixture):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    archived = fixture(seed) if use_fixture else None
    prefix = vectors(archived["path"], archived["step"]) if archived else []
    support_frame = runpy.run_path(str(GRASP / "worker.py"))["support_frame"]
    phase_frames, carry_frames = [], []
    original_api_init = CapApi.__init__
    original_ik = CapApi.solve_ik
    original_audit = vericap_contact.ContactAudit
    ik_calls = 0

    class HeldFixture(LiberoAdapter):
        def __init__(self, **kwargs):
            kwargs["horizon"] += len(prefix)
            super().__init__(**kwargs)

        def reset(self, *args, **kwargs):
            observation = super().reset(*args, **kwargs)
            if prefix:
                self._last_native_gripper = prefix[-1][-1]
            return observation

        def _settle(self, env):
            super()._settle(env)
            if archived is None:
                return
            data = env.sim.data
            reset = {"qpos": data.qpos.tolist(), "qvel": data.qvel.tolist()}
            if any(value != archived["reset"][key] for key, value in reset.items()):
                raise ValueError("replayed reset differs from the archive")
            for control in prefix:
                self._raw_observation, *_ = self._unpack_native_result(env.step(np.asarray(control)))
            fork = {"qpos": data.qpos.tolist(), "qvel": data.qvel.tolist()}
            if archived["fork"] is not None and any(value != archived["fork"][key] for key, value in fork.items()):
                raise ValueError("replayed fork differs from the archive")
            atomic_json(output / "fixture.json", {
                "source_run": str(archived["source"].relative_to(ROOT)),
                "source_controls": str(archived["path"].relative_to(ROOT)),
                "initial": reset, "fork": fork, "prefix_steps": len(prefix),
                "reset_steps": self.post_settle_steps,
            })

    class PhysicalAudit(original_audit):
        def __init__(self, adapter, *args, **kwargs):
            super().__init__(adapter, *args, **kwargs)
            self.bottle_geoms = set(self.env.objects_dict[self.bindings[BOTTLE]].contact_geoms)
            self.drawer_site = self.env.sim.model.site_name2id("white_cabinet_1_top_region")
            if archived is not None and self.released(BOTTLE) is not False:
                raise ValueError("fixture lost bottle contact before the candidate")

        def begin_settlement(self):
            super().begin_settlement()
            phase_frames.append(support_frame(self, self.adapter._elapsed_steps))

        def after_step(self, step):
            super().after_step(step)
            if phase_frames:
                phase_frames.append(support_frame(self, step))
            else:
                bottle = self.pose(BOTTLE)
                sim = self.env.sim
                center = sim.data.site_xpos[self.drawer_site]
                rotation = sim.data.site_xmat[self.drawer_site].reshape((3, 3))
                position = None if bottle is None else self.base[:3, :3].T @ (bottle[:3, 3] - self.base[:3, 3])
                local = None if position is None else rotation.T @ (position - center)
                partners = set()
                for index in range(sim.data.ncon):
                    contact = sim.data.contact[index]
                    first, second = (sim.model.geom_id2name(int(i)) for i in (contact.geom1, contact.geom2))
                    if first in self.bottle_geoms and second not in self.bottle_geoms:
                        partners.add(second)
                    if second in self.bottle_geoms and first not in self.bottle_geoms:
                        partners.add(first)
                carry_frames.append({
                    "step": step, "bottle_model_origin": bottle[:3, 3].tolist() if bottle is not None else None,
                    "bottle_origin_in_drawer_site": local.tolist() if local is not None else None,
                    "drawer_site_half_lengths_m": sim.model.site_size[self.drawer_site].tolist(),
                    "released": self.released(BOTTLE), "contact_partners": sorted(p for p in partners if p),
                })

    def bound_api(api, *args, **kwargs):
        original_api_init(api, *args, **kwargs)
        if prefix:
            api._commanded_gripper_positions["primary"] = (1 - prefix[-1][-1]) / 2

    def bound_ik(api, *args, **kwargs):
        nonlocal ik_calls
        if ik_calls >= 12:
            raise ValueError("route consumed twelve IK prechecks")
        ik_calls += 1
        return original_ik(api, *args, **kwargs)

    source = compose(route, archived)
    compile_program(source)
    program = output / "program.py"
    program.write_text(source)
    manifest = bind_route(output, route)
    host.LiberoAdapter = HeldFixture
    vericap_contact.ContactAudit = PhysicalAudit
    CapApi.__init__ = bound_api
    CapApi.solve_ik = bound_ik
    try:
        result = host.run_program(
            benchmark="libero-pro", suite="libero_90", task_id=32, seed=seed, init_mode="seeded",
            program_path=program, output_root=output / "runs", max_steps=CAP - len(prefix),
            vericap_manifest=manifest, capture_profile="slim_eval", capture_videos=False,
        )
    finally:
        CapApi.__init__ = original_api_init
        CapApi.solve_ik = original_ik
        host.LiberoAdapter = LiberoAdapter
        vericap_contact.ContactAudit = original_audit
    receipt = read_json(result.run_dir / "outcome.json")
    score = read_json(result.run_dir / "evaluation/vericap.json")
    calls = archived_trace(result.run_dir, receipt["strategy_steps_executed"])
    carry = next((call for call in calls if call["tool"] == "vericap_skill"
                  and (call.get("input") or {}).get("args", [None])[0] == "carry"), None)
    frames = [row["physical"] for row in phase_frames]
    native_first = receipt["success_observed_step"]
    atomic_json(output / "physical.json", phase_frames)
    atomic_json(output / "carry.json", carry_frames)
    atomic_json(output / "receipt.json", {
        "seed": seed, "run": str(result.run_dir), "status": receipt["termination_reason"],
        "native_stop": receipt["task_success"],
        "native_first": None if native_first is None else len(prefix) + native_first,
        "physical": False if False in frames else True if frames == [True] * 11 else None,
        "protocol": receipt["protocol_success"], "protection": score.get("episode_protected", True),
        "carry_call": carry, "reached_carry": carry is not None,
        "ik_prechecks": ik_calls, "strategy_steps": len(prefix) + receipt["strategy_steps_executed"],
        "prefix_steps": len(prefix), "scoring_steps": receipt["scoring_steps_executed"],
        "wall_s": monotonic() - start,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--route", type=Path)
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    simulation(args.seed, args.output, args.route.read_text() if args.route is not None else PARENT_ROUTE, args.fixture)


if __name__ == "__main__":
    main()
