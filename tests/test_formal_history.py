from vericap_formal_history import classify, number, trial_record


def test_distinguish_references_from_trials():
    assert classify(0, {}, []) == "no_trial_found"
    assert classify(0, {}, ["reservation"]) == "insufficient_history"
    assert classify(1, {}, []) == "previously_used"
    assert classify(0, {"campaign": "trace"}, []) == "previously_used"
    assert not trial_record([])
    assert not trial_record([{"status": "unstarted", "steps": 15}, None])
    assert not trial_record({"started": False, "steps": 9})
    assert not trial_record({"steps": True, "status": "registered"})
    assert trial_record([{"frames": 15}, {"frames": 0}])
    assert trial_record({"usage": {"formal_native": 1}})
    assert trial_record({"started": True, "steps": 0})


def test_unambiguous_family_only():
    assert number("libero_90-28/seed-24/") == 28
    assert number("libero_90-12:01/native/libero_90/12-scene") == 12
    assert number("libero_90-12:01/native/libero_90/15-scene") is None
    assert number("libero_90-124") is None
    assert number("notlibero_90-7") is None
