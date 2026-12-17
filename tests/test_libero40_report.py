"""Presentation must keep the original denominators and disclose weak tasks."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from vericap_libero40_report import outcomes


def test_final_summary_keeps_third_failure_and_low_outlier():
    tasks = [dict(index=i, task=f"task {i}") for i in range(40)]
    batches = [dict(label="r01", phase="final", started=1)]
    panel = [
        dict(
            phase="final",
            batch="r01",
            index=i,
            executed=20,
            planned=20,
            qualified=True,
            passed=20,
            stopped=False,
            protected_loss_slots=0,
            fraction=1,
            failures="",
        )
        for i in range(40)
    ]
    panel[9].update(
        passed=4,
        executed=7,
        qualified=False,
        stopped=True,
        fraction=4 / 20,
        protected_loss_slots=1,
        failures="0 2 6",
    )
    failure = dict(
        phase="final",
        batch="r01",
        index=9,
        slot=6,
        steps=40,
        lost={"preserve": 23},
        issue="保护失守",
        status="complete",
        passed=False,
        path="final/r01/09/0006",
    )
    text = outcomes(tasks, [failure], panel, batches, "at")
    assert "r01 未达标，784/800（98.00%）" in text
    assert "留空 13 槽" in text and "未达 18/20 的题号为 9。" in text
    assert "|4/20 · 20%（停测，实发 7 槽）|0 2 6|1|" in text
    assert "|final|r01|9|6|`preserve`|23|" in text
    assert "final/r01/09/0006/score.json" in text
    with pytest.raises(ValueError):
        outcomes(tasks, [failure], panel[:-1], batches, "at")


def test_report_selects_latest_adjudication_by_time_and_counts_every_loss():
    tasks = [dict(index=0, task="pick")]
    batches = [
        dict(phase="validation", label=label, started=start)
        for label, start in [("b", 1), ("a", 2)]
    ]
    rows = [
        dict(
            phase="validation",
            batch=label,
            index=0,
            passed=10 - loss,
            protected_loss_slots=loss,
            qualified=not loss,
        )
        for label, loss in [("a", 1), ("b", 0)]
    ]
    text = outcomes(tasks, [], rows, batches, "at")
    assert "0/1 题" in text
    assert "|0|pick|[a]" in text and "9/10 未达标|1|" in text
    assert "尚无已裁决的正式轮次" in text
