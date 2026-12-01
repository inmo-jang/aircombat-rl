"""The fleeing rule: who fled an engagement, and what it costs in a match.

    flee = config(cfg.get("flee"))            # config.yaml's `flee:`, filled in
    outcomes = judge(records, flee["forgiven"])

An aircraft is *fleeing* while the other is more than `range_m` away and the
gap is growing, the other is behind it (beyond its 3-9 line), and the other is
pointing at it.  A break of up to `grace_s` does not stop the clock -- the
break counts as fleeing -- and a longer one starts it again.  Flee `time_s` on
one clock and the engagement counts as *fled*.  `arena.ArenaEnv` measures it.

In a match, counted in flying order, a team's first `forgiven` fled
engagements stand.  From the next one on, an engagement it fled is its loss.
Both teams penalised in the same engagement: a draw.

Match only -- `train.py` does not use it.  No simulator here, so results can
be scored from this module without flying anything.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

DEFAULT = {"range_m": 3000.0, "time_s": 30.0, "grace_s": 2.0, "forgiven": 1}
SIDES = ("red", "blue")


def config(raw: Mapping | None) -> dict:
    """`config.yaml`'s `flee:` with the defaults filled in.  `time_s: 0` = off."""
    flee = dict(DEFAULT, **(raw or {}))
    unknown = set(flee) - set(DEFAULT)
    if unknown:
        raise ValueError(f"flee: unknown key(s) {', '.join(sorted(unknown))}")
    for key in ("range_m", "time_s", "grace_s"):
        flee[key] = float(flee[key])
        if not math.isfinite(flee[key]) or flee[key] < 0:
            raise ValueError(f"flee.{key} must be a non-negative number")
    if isinstance(flee["forgiven"], bool) or int(flee["forgiven"]) != flee["forgiven"] \
            or flee["forgiven"] < 0:
        raise ValueError("flee.forgiven must be a non-negative integer")
    flee["forgiven"] = int(flee["forgiven"])
    return flee


def fled_sides(fled) -> tuple[str, ...]:
    """`None`, `"red"`, `"blue"` or `"both"` -> the sides."""
    return SIDES if fled == "both" else ((fled,) if fled in SIDES else ())


def judge(records: Sequence[Mapping], forgiven: int | None) -> list[tuple[str, tuple]]:
    """Each engagement's outcome after the rule, and the sides it penalised.

    `records` in flying order, each with `outcome` -- red's view: `kill`,
    `died`, `mutual`, `timeout` -- and `fled`.  `forgiven=None` turns the rule
    off.  An engagement the penalised team had lost anyway stays as it was.
    """
    count = dict.fromkeys(SIDES, 0)
    out = []
    for r in records:
        outcome, penalised = r["outcome"], []
        for side in fled_sides(r.get("fled")) if forgiven is not None else ():
            count[side] += 1
            if count[side] > forgiven:
                penalised.append(side)
        if len(penalised) == 1:
            outcome = "died" if penalised[0] == "red" else "kill"
        elif len(penalised) == 2 and outcome in ("kill", "died"):
            outcome = "timeout"
        out.append((outcome, tuple(penalised)))
    return out
