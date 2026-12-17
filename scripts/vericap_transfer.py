"""Issue direct public skill callers or prepare a controlled historical study.

The four legacy text rewrites are confined to the archived study. New authors
call the public skills directly. Only the study adapter below reads an old AST.
"""

import ast
from pathlib import Path

from archive.vericap_transfer_legacy import USES, at, instrument, inventory, issue

from cap_harness.runtime import compile_program
from cap_harness.vericap.open_skills import skill_sources

__all__ = ["USES", "at", "direct_program", "instrument", "inventory", "issue", "prepare_study"]

LIBRARY = Path(__file__).resolve().parents[1] / "examples/vericap/adaptive_library/study.json"


def direct_program(source, library=LIBRARY):
    """Validate and return an author's unchanged caller against its declared skill names."""
    compile_program(source)
    available = {name for name, _, _ in skill_sources(library)}
    for call in _skill_calls(ast.parse(source)):
        if not call.args or getattr(call.args[0], "value", None) not in available:
            raise ValueError("use a literal skill name in the registered library")
    return source


def _skill_calls(tree):
    return (
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "vericap_skill"
    )


def _one(matches):
    rows = list(matches)
    if len(rows) != 1:
        raise ValueError("ambiguous historical caller")
    return rows[0]


def _ranking(tree, call, apply):
    """Batch the same pose pairs and retain the index that survives feasibility checks."""
    loop = _one(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.For)
        and call in ast.walk(n)
        and isinstance(n.body[-2], ast.Assign)
        and n.body[-2].value is call
    )
    body = _one(
        n.body
        for n in ast.walk(tree)
        if isinstance(getattr(n, "body", None), list) and loop in n.body
    )
    offset = body.index(loop) + 1
    suffix = call.args[4].value
    if suffix == "cabinet_top":
        loop.body[-2:] = ast.parse("ranked.append([pre, half])").body
        body[offset : offset + 2] = ast.parse(
            'decision = vericap_skill("palm_clearance", ranked, nearby, "approach", '
            '"cabinet_top", apply_score=True, retry=retry)'
        ).body
        selection = _one(
            n
            for n in body
            if isinstance(n, ast.For) and isinstance(n.iter, ast.Name) and n.iter.id == "proposals"
        )
        selection.target = ast.Name(id="selected", ctx=ast.Store())
        selection.iter = ast.parse('decision["order"]', mode="eval").body
        selection.body[:0] = ast.parse("grasp = proposals[selected]").body
        target, action = "route[0]", "drive"
    elif suffix == "drawer_and_close":
        loop.body[-2:] = ast.parse("options.append([via, side])").body
        body[offset : offset + 2] = ast.parse(
            'decision = vericap_skill("palm_clearance", options, high_points, "approach", '
            '"drawer_and_close", apply_score=True, retry=0)\n'
            'selected = decision["order"][0]\nhover, approach = options[selected]'
        ).body
        target, action = "hover", "move"
    else:
        raise ValueError("unregistered historical scoring site")
    body[offset].value.keywords[0].value = ast.Constant(apply)
    step = next(
        i
        for i, n in enumerate(body[offset:], offset)
        if isinstance(n, ast.If)
        and any(
            isinstance(x, ast.Call) and getattr(x.func, "id", None) == action
            for x in ast.walk(n.test)
        )
    )
    body[step:step] = ast.parse(
        f'{target} = vericap_skill("palm_clearance", consume=decision["choice_id"], '
        f"selected=selected, target={target})"
    ).body


def prepare_study(policy, *, palm=True, carry=True, entry=True):
    """Adapt the archived transfer caller. False keeps order or disables tracking at fixed caps."""
    if any(type(x) is not bool for x in (palm, carry, entry)):
        raise ValueError("study switches must be boolean")
    tree = ast.parse(Path(policy).read_text())
    sites = list(_skill_calls(tree))
    if not sites:
        raise ValueError("expected a historical transfer policy")
    for call in sites:
        name = call.args[0].value
        if name == "route_joint" and len(call.args) == 9 and not call.keywords:
            call.keywords = [
                ast.keyword(arg="track_carry", value=ast.Constant(carry)),
                ast.keyword(arg="track_entry", value=ast.Constant(entry)),
            ]
        elif name == "palm_clearance" and len(call.args) == 5 and not call.keywords:
            _ranking(tree, call, palm)
        else:
            raise ValueError("unsupported historical skill use")
    return direct_program(ast.unparse(ast.fix_missing_locations(tree)) + "\n")


if __name__ == "__main__":
    import sys

    for task in USES:
        issue(Path(sys.argv[1]), task)
