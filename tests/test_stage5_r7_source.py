"""Source drawer handling uses public RGB-D and preserves historical losses."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from cap_harness.vericap.libero40.vision import Frame
from cap_harness.vericap.programs.semantics import compile_program, rule_baseline_v5
from cap_harness.vericap.programs.solver_v5 import SolverBlocked, SolverV5, solve_v5

FOLDER = Path("validation-artifacts/vericap-programs/r7d_panel/Original_31/0000")


def scene(step):
    target = FOLDER / "views" / f"{step:04d}-agentview"
    if not target.with_suffix(".npz").exists():
        pytest.skip("requires the exposed development fixture")
    with (
        Image.open(target.with_suffix(".png")) as image,
        np.load(target.with_suffix(".npz")) as data,
    ):
        return Frame.project(
            SimpleNamespace(
                rgb=np.array(image),
                depth_m=data["depth"],
                intrinsics=data["K"],
                camera_pose=SimpleNamespace(as_matrix=lambda: data["T"]),
            )
        )


def host():
    return SimpleNamespace(
        steps=0, limit=2200, p=np.zeros(3), R=np.eye(3), grip=1.0, event=lambda *_a, **_kw: None
    )


def test_public_source_drawer_loss_blocks_completion_even_after_return():
    start = scene(0)
    text = json.loads((FOLDER / "request.json").read_text())["instruction"]
    solver = SolverV5(host(), compile_program(rule_baseline_v5(text), text), start)
    assert solver._explicit_protected_roles() == ["top_drawer"]
    solver.check_opening_protection()
    solver.frame = scene(224)
    solver._check_explicit_protections(stage="lift")
    solver.frame = scene(567)
    solver.frame_step = 567
    with pytest.raises(SolverBlocked, match="protection violated"):
        solver._check_explicit_protections(stage="exit")
    solver.frame = start
    assert solver.recovery_barrier() == "protection_lost"
    with pytest.raises(SolverBlocked, match="prior protection loss"):
        solver.execute()


@pytest.mark.parametrize(
    "text",
    [
        "open the top drawer and put the bowl inside",
        "put the bowl in the bottom drawer and close it",
    ],
)
def test_authorized_drawer_is_not_a_protected_source(text):
    solver = SolverV5(host(), compile_program(rule_baseline_v5(text), text), SimpleNamespace())
    assert not solver._explicit_protected_roles()


def test_unseen_drawer_stops_before_opening():
    bot = host()
    reads = []
    f = Frame(np.zeros((32, 32, 3), np.uint8), np.zeros((32, 32, 3)), np.ones((32, 32)))

    def observe():
        reads.append(0)
        return f

    bot.observe = observe
    bot.open = lambda *_: pytest.fail("unverified drawer")
    text = "put the bowl in the top drawer on the plate"
    assert not solve_v5(bot, text, lambda *_: rule_baseline_v5(text))
    assert len(reads) == 2
