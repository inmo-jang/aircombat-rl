"""The fleeing rule's accounting: forgiveness, order, and both teams at once."""
from __future__ import annotations

import pathlib
import sys

import pytest

PROJECT = pathlib.Path(__file__).resolve().parents[1] / "templates" / "project_wvr"
sys.path.insert(0, str(PROJECT))
import fleeing  # noqa: E402


def rec(outcome, fled=None):
    return {"outcome": outcome, "fled": fled}


def test_first_two_fled_engagements_stand_then_each_is_a_loss():
    records = [rec("died", "blue"), rec("died", "blue"), rec("died", "blue"),
               rec("timeout", "blue"), rec("kill", "red")]
    assert fleeing.judge(records, 2) == [
        ("died", ()), ("died", ()), ("kill", ("blue",)), ("kill", ("blue",)),
        ("kill", ())]


def test_counted_per_team_and_a_loss_already_lost_stays():
    records = [rec("kill", "red"), rec("kill", "red"), rec("died", "red"),
               rec("kill", "blue")]
    out = fleeing.judge(records, 2)
    assert out[2] == ("died", ("red",))          # lost anyway
    assert out[3] == ("kill", ())                # blue's first: forgiven


def test_both_penalised_is_a_draw():
    records = [rec("timeout", "both")] * 2 + [rec("kill", "both"), rec("mutual", "both")]
    assert [o for o, _ in fleeing.judge(records, 2)] == ["timeout", "timeout",
                                                          "timeout", "mutual"]


def test_off_without_forgiven_and_with_nobody_fleeing():
    records = [rec("died", "blue")] * 4
    assert [o for o, _ in fleeing.judge(records, None)] == ["died"] * 4
    assert [o for o, _ in fleeing.judge([rec("kill")] * 4, 0)] == ["kill"] * 4


def test_config_fills_defaults_and_refuses_nonsense():
    assert fleeing.config(None) == fleeing.DEFAULT
    assert fleeing.config({"time_s": 45})["time_s"] == 45.0
    for bad in ({"time_s": -1}, {"forgiven": 1.5}, {"forgiven": True}, {"typo": 1}):
        with pytest.raises(ValueError):
            fleeing.config(bad)
