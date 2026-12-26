"""Pure saved-row identity checks on stand-ins. No official reset or author."""
import json

import pytest
from vericap_aspire_worker import Episode
from vericap_libero40_trial import reserve_reset

from cap_harness.vericap.programs.recovery_audit import (
    RegistrationMismatchError,
    _verify_control_continuity,
    _verify_saved_receipt,
    initial_state_digest,
)


@pytest.fixture
def saved(tmp_path):
    ep = Episode(2, 1, suite="standin", init_mode="saved", max_steps=2200)
    slot = tmp_path / "probe" / "0000"
    slot.mkdir(parents=True)
    header = dict(qpos=[.5], qvel=[0.], controller={}, layout_state={}, internal_timestep=10,
                  seed=1, selected_init_state_index=0, reset_ticks=10)
    reserve_reset(header, slot, ep, 2, "evaluation", tmp_path, 0)
    digest = initial_state_digest(header)
    row = dict(episode=ep.identity(), instruction="Lift the test block.", expected_initial=digest, saved_index=0)
    request = dict(row, stage="evaluation", pid=1)
    score = dict(episode=ep.identity(), saved_index=0, replay_initial_state_sha256=digest, reset_steps=10, pid=2)
    return slot, tmp_path, row, request, header, score


def test_saved_reservation_and_replay_have_distinct_evidence(saved):
    slot, root, row, req, header, score = saved
    _verify_saved_receipt(*saved)
    _verify_saved_receipt(slot, root, row, req, header, None)
    with pytest.raises(FileExistsError):
        reserve_reset(header, slot, Episode(**row["episode"]), 2, "evaluation", root, 0)
    path = root / "saved/standin/2/0.json"
    original = json.loads(path.read_bytes())
    for change in (dict(folder="wrong"), dict(saved_index=False), dict(saved_index=1)):
        path.write_text(json.dumps(dict(original, **change)))
        with pytest.raises(RegistrationMismatchError):
            _verify_saved_receipt(*saved)


@pytest.mark.parametrize("i,change", [
    (2, {"saved_index": False}), (2, {"saved_index": 1}), (2, {"variant_v5": {}}),
    (2, {"fault": "short"}), (2, {"expected_initial": "other"}), (3, {"instruction": "Answer: lift"}),
    (3, {"saved_index": 1}), (3, {"stage": "dev"}), (4, {"selected_init_state_index": False}),
    (4, {"qpos": [.49999]}), (5, {"saved_index": 1}), (5, {"reset_steps": 11}),
    (5, {"replay_initial_state_sha256": "other"}), (5, {"pid": 1}), (5, {"pid": False}),
])
def test_wrong_formal_binding_never_scores(saved, i, change):
    saved[i].update(change)
    with pytest.raises(RegistrationMismatchError):
        _verify_saved_receipt(*saved)


def test_native_checks_header_before_replay(saved):
    slot, _, row, _, header, _ = saved
    (slot / "issued.jsonl").write_text("")
    (slot / "native.jsonl").write_text(json.dumps(header) + "\n")
    assert _verify_control_continuity(slot, 0, row["episode"]) == header
    for change in (dict(selected_init_state_index=1), dict(selected_init_state_index=False),
                   dict(seed=True), dict(reset_ticks=9), dict(internal_timestep=11)):
        (slot / "native.jsonl").write_text(json.dumps(dict(header, **change)) + "\n")
        with pytest.raises(RegistrationMismatchError):
            _verify_control_continuity(slot, 0, row["episode"])
