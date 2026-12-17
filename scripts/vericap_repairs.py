"""Source-program mutations for the 15-task historical panel, separate from scoring."""

from cap_harness.vericap.learning import Proposal

JOINT = {
    "libero_90-74": (
        "move_to_joints(joints, tolerance=.011, max_steps=available)",
        'joints, .011, available, 2140-ticks[0], "primary", '
        '("acquire" if budget == 165 else "transport" if budget == 145 else "contact")',
    ),
    "two_arm_handover-0": (
        "move_to_joints(joints, tolerance=.012, max_steps=allowance, arm=arm)",
        "joints, .012, allowance, 1940-ticks[0], arm, "
        '("presentation" if limit == 140 else "contact")',
    ),
    "libero_90-31": (
        "move_to_joints(joints,tolerance=.009,max_steps=limit)",
        'joints, .009, limit, 2135-used[0], "primary", '
        '("acquire" if budget == 148 else "transport" if budget == 132 else "contact")',
    ),
}


def substitute(source, before, after):
    if source.count(before) != 1:
        raise ValueError("repair precondition absent or ambiguous: " + before[:90])
    return source.replace(before, after)


def with_shared_motion(task, source):
    before, args = JOINT[task]
    return substitute(source, before, 'vericap_skill("budgeted_joint", ' + args + ")")


def propose(task, current, symptoms, generation):
    """Branch on public evidence only. Never read seed, independent verdict, or evaluation files."""
    text = current.code
    if all(s["native_stop"] for s in symptoms):
        return

    def child(family, code, explanation):
        return Proposal(f"r{generation}-{family}", family, code, explanation, current.name)

    if task in JOINT:
        timeout = any(s["kind"] == "tracking" for s in symptoms)
        if timeout and JOINT[task][0] in text:
            yield child(
                "travel",
                with_shared_motion(task, text),
                "allocate transit time using measured joint travel",
            )
        if task == "libero_90-74":
            if generation == 1:
                yield child(
                    "wrist",
                    substitute(
                        text, "    for turn in turns +", "    for turn in sorted(turns, key=abs) +"
                    ),
                    "prefer shorter wrist rotation in the feasible set",
                )
            else:
                # Compare complete IK paths instead of accepting the first feasible orientation.
                branch = substitute(text, "    for turn in ", "    routes = []\n    for turn in ")
                branch = substitute(
                    branch,
                    "            return (poses, joints, turned)\n    return None",
                    """            chain = [get_robot_state().joint_positions["primary"]] + joints
            travel = [max(abs(float(x)-float(y)) for x,y in zip(s,e)) for s,e in zip(chain,chain[1:])]
            routes.append((max(travel)+.2*sum(travel), poses, joints, turned))
    if routes:
        selected = min(routes, key=lambda item: item[0])
        return selected[1:]
    return None""",
                )
                yield child(
                    "route", branch, "select the shortest reachable transfer and release path"
                )
        elif task == "two_arm_handover-0":
            if generation == 1:
                yield child(
                    "grasp",
                    substitute(
                        text,
                        "for target in options[attempt:]:",
                        "for target in reversed(options[attempt:]):",
                    ),
                    "change the first feasible handle approach",
                )
            else:
                branch = substitute(
                    text, "        for target in ", "        valid = []\n        for target in "
                )
                branch = substitute(
                    branch,
                    """            if route is not None:
                break
        else:
            return None""",
                    """            if route is not None:
                span = max(abs(float(x)-float(y)) for x,y in zip(route[0],seed))
                valid.append((span,target,pre,raised,route))
        if not valid:
            return None
        span,target,pre,raised,route = min(valid,key=lambda x:x[0])
        q = target.quaternion_wxyz
        p = target.position""",
                )
                yield child("shortest", branch, "prefer acquisition with least entry travel")
    elif task == "libero_90-5" and any(s["kind"] == "zero_actions" for s in symptoms):
        if generation == 1:
            yield child(
                "depth",
                substitute(
                    text,
                    'cloud = sample("agentview",frame,3)\n    table = table_height(cloud)',
                    'cloud = sample("agentview",frame,2)\n    table = table_height(cloud)',
                ),
                "increase visible point support",
            )
            yield child(
                "contrast",
                substitute(text, ".025 < r < .30", ".006 < r < .36"),
                "compensate for shadowed drawer tray",
            )
        else:
            branch = substitute(text, "rim-.112", "rim-.145")
            branch = substitute(
                branch, "left<xy(p,t)<right and dark(p)", "left<xy(p,t)<right and max(p[3:6]) < .42"
            )
            yield child("floor", branch, "detect a recessed horizontal shelf below the cabinet lid")
    elif task == "nut_assembly-0" and any(s["kind"] == "zero_actions" for s in symptoms):
        if generation == 1:
            yield child(
                "warm",
                substitute(
                    text,
                    "r > 1.075*g and g > 1.12*b and r-b > .19*r",
                    "r > 1.025*g and g > 1.04*b and r-b > .105*r",
                ),
                "recover low-saturation metallic highlights",
            )
            yield child(
                "isolate",
                substitute(
                    text, "max(.046,nut[0][2]-floor+.024)", "max(.038,nut[0][2]-floor+.012)"
                ),
                "reconsider shorter exposed peg surface",
            )
        else:
            yield child(
                "aperture",
                substitute(text, "a, width, .005)", "a, width, .008)"),
                "account for projection uncertainty in hole observation",
            )


def repair_public_geometry(task, parent):
    """One new hypothesis after two failed generations, measured on a disjoint check band."""
    code = parent.code
    if task == "nut_assembly-0":
        # A square ring is dense opposite the protrusion. Keep the tab on positive local X.
        code = substitute(code, "    if low > high:", "    if low < high:")
        # Some initial frames show the nut still above the working surface. Reobserve after
        # opening, charge the action and locate both ring and peg in the new observation.
        code = substitute(
            code,
            "def entry():\n    observation = get_observation([CAM])",
            "def entry():\n    warmup = open_gripper()\n    observation = get_observation([CAM])",
        )
        code = substitute(
            code,
            "    ticks = [0]\n    for attempt in range(3):",
            "    ticks = [warmup.steps_executed]\n    for attempt in range(3):",
        )
        code = substitute(
            code, "plane_groups(c, floor, .007, .045)", "plane_groups(c, floor, .007, .098)"
        )
        reason = "settle and reobserve, distinguish dense square body from protruding handle"
    elif task == "libero_90-5":
        # Exclude lower parallel surfaces (drawer lip) from the lid's front edge estimate.
        code = substitute(
            code,
            "    roof_points, axis, side, rim = roof",
            """    roof_points, axis, side, rim = roof
    upper = [point for point in roof_points if abs(point[2]-rim) < .002]
    if len(upper) >= 45:
        roof_points = upper""",
        )
        reason = "estimate cabinet face from the top plane instead of the projecting drawer lip"
    else:
        raise ValueError("unsupported geometry repair")
    return Proposal("geometry", "reobserve", code, reason, parent.name)
