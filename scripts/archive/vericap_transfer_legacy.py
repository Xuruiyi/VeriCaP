"""Select public, versioned transfer hypotheses and emit calls for historical source programs.

The registry describes individual source call sites; no task ID, seed, private observation
or solver result enters a shared skill. Novel targets cannot consume these rewrites.
"""

from dataclasses import asdict
from pathlib import Path

from vericap_panel import immutable, read

from cap_harness.vericap.course import recommendations

USES = {
    "libero_90-31": ("cabinet_top", 220, "carry"),
    "libero_90-74": ("narrow_slot", 320, "carry"),
    "libero_goal-2": ("level_landing", 250, "carry"),
    "libero_90-5": ("drawer_and_close", 460, "approach"),
}


def inventory():
    """Attach guards to materialized versions, rather than guessing stage from a tick cap."""
    entries = []
    for suffix, reserve, phase in USES.values():
        if phase == "carry":
            entries.append(
                dict(
                    skill="route_joint",
                    version="suffix-v2",
                    source_task="transport",
                    tool="parallel_jaw",
                    symptom="tracking",
                    suffix=suffix,
                    reserve=reserve,
                )
            )
        if suffix in ("cabinet_top", "drawer_and_close"):
            entries.append(
                dict(
                    skill="palm_clearance",
                    version="geometry-v1",
                    source_task="approach",
                    tool="parallel_jaw",
                    symptom="obstruction",
                    suffix=suffix,
                    reserve=reserve,
                )
            )
    return entries


def at(source, before, after):
    if source.count(before) != 1:
        raise ValueError("caller no longer has an unambiguous insertion point: " + before)
    return source.replace(before, after)


def instrument(original, name, entries):
    suffix, reserve, phase = USES[name]

    def require(symbol):
        if symbol not in entries:
            raise ValueError("repair was not retrieved")

    if phase == "carry":
        require("route_joint")
    code = original
    if name == "libero_90-74":
        code = at(
            code,
            "def drive(target, joints, ticks, budget, tolerance):",
            "def drive(target, joints, ticks, budget, tolerance, phase=None):",
        )
        code = at(
            code,
            "    motion = move_to_joints(joints, tolerance=.011, max_steps=available)",
            f'''    if phase:
        motion = vericap_skill("route_joint", joints, .011, available, 2140-ticks[0], "primary", phase, "{suffix}", {reserve})
        if motion is None:
            return False
    else:
        motion = move_to_joints(joints, tolerance=.011, max_steps=available)''',
        )
        code = at(
            code,
            "drive(targets[i], joints[i], ticks, 145, .020)",
            'drive(targets[i], joints[i], ticks, 145, .020, "carry")',
        )
        code = at(
            code,
            "drive(targets[3], joints[3], ticks, 94, .016)",
            'drive(targets[3], joints[3], ticks, 94, .016, "entry")',
        )
        code = at(
            code,
            'vericap_check("anchor", label, camera=FRONT)',
            'vericap_check("anchor", label, camera=FRONT, near=shape[2])',
        )
        code = at(
            code,
            'vericap_check("holding", label, camera=FRONT)',
            'vericap_check("holding", label, camera=FRONT, near=expected)',
        )
    if name == "libero_90-31":
        require("palm_clearance")
        code = at(
            code,
            "def drive(pose, joints, used, tolerance, budget):",
            "def drive(pose, joints, used, tolerance, budget, phase=None):",
        )
        code = at(
            code,
            "    moved = move_to_joints(joints,tolerance=.009,max_steps=limit)",
            f'''    if phase:
        moved = vericap_skill("route_joint", joints, .009, limit, 2135-used[0], "primary", phase, "{suffix}", {reserve})
        if moved is None:
            return False
    else:
        moved = move_to_joints(joints,tolerance=.009,max_steps=limit)''',
        )
        code = at(
            code,
            "drive(poses[index],route[index],used,.022,132)",
            'drive(poses[index],route[index],used,.022,132,"carry")',
        )
        code = at(
            code,
            "        if retry:\n            proposals = proposals[retry:]+proposals[:retry]",
            """        nearby = [p for p, gray in scene if p[2] > rim+.015 and distance(p[:2],center[:2]) < .23]
        ranked = []
        for i, pose in enumerate(proposals):
            pre = path_for(pose, targets[0], center, floor)[0]
            half = Pose(tuple((pose.position[j]+pre.position[j])/2 for j in range(3)),pose.quaternion_wxyz,frame)
            risk = vericap_skill("palm_clearance", [pre,half], nearby, "approach", "cabinet_top")
            ranked.append((risk,i,pose))
        proposals = [x[2] for x in sorted(ranked,key=lambda x: (x[0],x[1]))]
        if retry:
            proposals = proposals[retry:]+proposals[:retry]""",
        )
        code = at(
            code,
            'anchor = vericap_check("anchor",BOWL,camera=FRONT)',
            'anchor = vericap_check("anchor",BOWL,camera=FRONT,near=original)',
        )
    if name == "libero_90-5":
        require("palm_clearance")
        code = at(code, "    for mode in range(3):", "    for mode in range(3):")
        code = at(
            code,
            '        if not solve_ik(goal,seed_joints=original,backend="pyroki").ok:',
            """        high_points = [p[:3] for p in sample("agentview",frame,5) if p[2] > point[2]+.029 and length(sub(p[:3],point)) < .305]
        options = []
        for dx,dy in [(0.,0.),(.058,0.),(-.058,0.),(0.,.058),(0.,-.058)]:
            via = pose_at(add(hover.position,(dx,dy,0.)),hover)
            side = pose_at(add(approach.position,(dx*.55,dy*.55,0.)),approach)
            risk = vericap_skill("palm_clearance", [via,side], high_points, "approach", "drawer_and_close")
            options.append((risk,via,side))
        best = min(options,key=lambda x:x[0])
        hover,approach = best[1],best[2]
        if not solve_ik(goal,seed_joints=original,backend="pyroki").ok:""",
        )
    if name == "libero_goal-2":
        code = at(
            code,
            "def drive(pose, joints, budget, tolerance, cap=175):",
            "def drive(pose, joints, budget, tolerance, cap=175, phase=None):",
        )
        code = at(
            code,
            "    motion = move_to_joints(joints, tolerance=.013, max_steps=limit, arm=ARM)",
            f'''    if phase:
        motion = vericap_skill("route_joint", joints, .013, limit, 2128-budget[0], ARM, phase, "{suffix}", {reserve})
        if motion is None:
            return False
    else:
        motion = move_to_joints(joints, tolerance=.013, max_steps=limit, arm=ARM)''',
        )
        code = at(
            code,
            "drive(poses[index], joints[index], budget, .028)",
            'drive(poses[index], joints[index], budget, .028, phase="carry")',
        )
    return code


def issue(root, name):
    suffix, reserve, phase = USES[name]
    index = read(root / "library/skills.json")
    matches = [
        r
        for reason in ("tracking", "obstruction")
        for r in recommendations(
            inventory(), tool="parallel_jaw", symptom=reason, suffix=suffix, remaining=2200
        )
    ]
    if not matches or any(index[r.skill]["version"] != r.version for r in matches):
        raise ValueError("mismatched hypothesis version")
    dst = root / "actors" / name
    dst.mkdir(parents=True, exist_ok=True)
    immutable(
        dst / "retrieval.json",
        dict(
            required=suffix,
            phase=phase,
            reserve=reserve,
            retrieved=[asdict(x) for x in matches],
            enabled_for_study_only=True,
        ),
    )
    source = (root / "inputs" / name / "parent.py").read_text()
    child = instrument(source, name, {r.skill for r in matches})
    path = dst / "transfer.py"
    if not path.exists():
        with path.open("x") as f:
            f.write(child)
    if path.read_text() != child:
        raise ValueError("transfer source changed")


if __name__ == "__main__":
    import sys

    for task in USES:
        issue(Path(sys.argv[1]), task)
