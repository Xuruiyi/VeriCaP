"""Contact counterexamples for the C4 evaluation revision."""

from copy import deepcopy

import pytest

from cap_harness.external.substeps import dynamic_load, socket_score, supported_pinch


def test_missed_wall_and_false_loaded_entry():
    carried = dict(t=0., gap=.004, above=.005, hits=[], pinch=True, load=.8, surface=0.,
                   released=False, off_table=True)
    seat = dict(carried, above=-.011, pinch=False, load=0., surface=1., off_table=False, released=True)
    trace = [carried, dict(carried, above=-.0005), *[seat.copy() for _ in range(20)]]
    for i, row in enumerate(trace):
        row["t"] = i * .002

    def score():
        return socket_score(trace, steps=11, per_step=2)

    assert score()["loaded_entry"] and score()["clear"] and score()["settled"]
    trace[1]["load"] = -.2
    assert not score()["loaded_entry"]
    trace[1]["load"] = .8
    trace[1]["off_table"] = False
    assert not score()["loaded_entry"]
    trace[2]["hits"] = [[1, 2]]
    assert not score()["clear"] and score()["first_wall_substep"] == 2
    trace[-2]["released"] = False
    assert not score()["settled"]
    trace.pop()
    with pytest.raises(ValueError, match="incomplete"):
        score()


def test_opposing_grasp_excludes_other_support_and_freefall():
    pair = [dict(name="left", impulse=[.01, 0, 0], direction=1),
            dict(name="right", impulse=[-.01, 0, 0], direction=1)]
    sample = dict(z=.2, contacts=pair, velocity=[0., 0., 0.])
    row = dict(grasp=True, substeps=[deepcopy(sample) for _ in range(5)], dynamic_load=1.)

    def held():
        return supported_pinch(row, 5, elevation=.08, fingers=("left", "right"), palm="palm")

    assert held()
    row["substeps"][2]["contacts"].append(dict(name="palm", impulse=[0., 0., 0.], direction=1))
    assert held()
    row["substeps"][2]["contacts"][-1]["name"] = "table"
    assert not held()
    row["substeps"][2]["contacts"][-1].update(name="palm", impulse=[0., 0., .2])
    assert not held()
    row["substeps"][2]["contacts"].pop()
    row["substeps"][-1]["velocity"][2] = -.4905
    row["dynamic_load"] = dynamic_load(0., row["substeps"], dt=.01, gravity=9.81)
    assert not held()
    row["dynamic_load"] = 1.
    row["substeps"][2]["contacts"].pop()
    assert not held()
    row["substeps"].pop(2)
    assert not held()


def test_continuous_custody_and_gap_rejected():
    from cap_harness.external.substeps import handover_score

    donor = dict(grasp=True, receiver=False, loads=dict(giver=1., receiver=0., surface=0.),
                 cube=[0., 0., .2], touched=["giver"])
    both = dict(donor, receiver=True, loads=dict(giver=.4, receiver=.6, surface=0.), touched=["giver", "receiver"])
    rec = dict(donor, grasp=False, receiver=True, loads=dict(giver=0., receiver=1., surface=0.), touched=["receiver"])
    trace = [dict(s, t=i*.025) for i, s in enumerate([donor] * 4 + [both] * 4 + [rec] * 24)]
    assert handover_score(trace, steps=16, per_step=2)["passed"]
    for lost in (dict(rec, touched=[], receiver=False), dict(rec, touched=[]),
                 dict(rec, touched=["receiver", "giver"]), donor):
        bad = trace.copy()
        bad[9] = dict(lost, t=trace[9]["t"])
        result = handover_score(bad, steps=16, per_step=2)
        assert not result["passed"] and result["first_bad"] == 10
    for row in trace[8:10]:
        row["loads"] = dict(giver=0., receiver=0., surface=0.)
    assert not handover_score(trace, steps=16, per_step=2)["passed"]
    with pytest.raises(ValueError):
        handover_score(trace[1:], steps=16, per_step=2)
    keep = [dict(s, t=i*.025) for i, s in enumerate([donor] * 4 + [both] * 4 + [donor] * 24)]
    assert handover_score(keep, steps=16, per_step=2, retained=True)["passed"]
    assert not handover_score(keep, steps=16, per_step=2)["passed"]
    keep[5]["t"] = keep[4]["t"]
    with pytest.raises(ValueError, match="time"):
        handover_score(keep, steps=16, per_step=2, retained=True)


def test_first_crossing_is_geometric_even_before_first_valid_grasp():
    trace = []
    for i in range(16):
        pinch = i in (3, 4, 5)
        trace.append(dict(t=(i + 1)*.05, above=.002 if i in (0, 1, 4) else -.002,
                          gap=.003, pinch=pinch, released=not pinch, load=float(pinch),
                          surface=float(i >= 6), off_table=i < 6, hits=[]))
    score = socket_score(trace, steps=16, per_step=1)
    assert score["entry_substep"] == 2 and not score["loaded_entry"]
    trace[3]["t"] = trace[2]["t"]
    with pytest.raises(ValueError, match="time"):
        socket_score(trace, steps=16, per_step=1)


def test_receiver_must_reestablish_overlap_after_detaching():
    from cap_harness.external.substeps import handover_score

    donor = dict(grasp=True, receiver=False, loads=dict(giver=1., receiver=0., surface=0.),
                 cube=[0., 0., .2], touched=["giver"])
    both = dict(donor, receiver=True, loads=dict(giver=.35, receiver=.65, surface=0.), touched=["giver", "receiver"])
    receiver = dict(both, grasp=False, loads=dict(giver=0., receiver=1., surface=0.), touched=["receiver"])
    trace = [donor, both, donor, donor] + [receiver] * 12
    assert handover_score(trace, steps=16, per_step=1)["reason"] == "release_without_overlap"
    trace[3] = dict(both, loads=dict(giver=1., receiver=0., surface=0.))
    assert not handover_score(trace, steps=16, per_step=1)["passed"]
    trace[3] = both
    result = handover_score(trace, steps=16, per_step=1)
    assert result["passed"] and result["overlap"] == 4


@pytest.mark.parametrize("change", [{"hits": None}, {"pinch": True, "released": True}, {"surface": 1.}])
def test_contradictory_socket_trace(change):
    stock = dict(gap=.003, above=.004, hits=[], pinch=True, load=1.,
                 surface=0., released=False, off_table=True)
    trace = [dict(stock, t=i*.05) for i in range(12)]
    trace[1].update(change)
    with pytest.raises(ValueError, match="contact evidence"):
        socket_score(trace, steps=12, per_step=1)
