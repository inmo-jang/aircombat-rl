"""Fly `red` against `blue`, both already trained, from the scenarios in `config.yaml`.

    python match.py                              # the score
    python match.py --watch                      # on screen: config `repeats` matches
    python match.py --watch --n 2                # on screen, two matches
    python match.py --watch --speed 4            # 4x; + and - double and halve it
    python match.py --watch --tacview            # live in TacView too (Windows)
    python match.py --red players/a --blue ace   # override the config's teams
    python match.py --out                        # also results/<red>_vs_<blue>_<yymmdd>_<hhmm>.json

Both modes fly the same engagements in the same order.  A match is the
config's `scenarios`, in order, each on its own seed; one with `swap` is flown
twice -- as written, then with the two starts traded -- so a start that
favours one side shows up as a gap between the two rows rather than as a win
for either team.  Each team keeps its colour throughout: `red` is red, on
screen and in TacView, whichever start it has.  A config without `scenarios`
flies `start`, seed after seed, both ways with `swap_seats`.

A match has rules training does not: the clock (`time_limit_s`, then more
health wins), the gun's damage by aim and aspect, and fleeing (`flee`, see
`fleeing.py`), counted per match.  Every engagement of a match is flown, all
five, so the engagement difference means the same in every match; more wins
takes the match and equal wins is a draw -- 2 points a win, 1 a draw.
"""
from __future__ import annotations

import argparse
import datetime
import itertools
import json
from typing import NamedTuple

import arena
import fleeing

OUTCOMES = ("kill", "died", "mutual", "timeout")
LABEL = {"kill": "red wins", "died": "blue wins", "mutual": "mutual",
         "timeout": "timeout"}
ARRANGEMENT = {False: "as configured", True: "swapped"}


class Planned(NamedTuple):
    """One engagement to fly: from which starts, on which seed, which way round."""

    scenario: str           # "" for the config's `start`
    start: dict             # what `arena.initial` reads: red, blue, randomize
    seed: int
    swapped: bool
    fled_before: dict | None = None     # this match's fled engagements so far

    @property
    def label(self) -> str:
        if not self.scenario:
            return ARRANGEMENT[self.swapped]
        return self.scenario + (" swapped" if self.swapped else "")


def _team(cfg, side, override):
    if override:
        cfg = dict(cfg, **{side: override})
    return arena.load_team(arena.team_path(cfg, side))


def per_pass(cfg) -> int:
    """Engagements in one pass: every scenario, twice if it swaps."""
    if cfg.get("scenarios"):
        return sum(2 if sc["swap"] else 1 for sc in cfg["scenarios"])
    return 2 if cfg["swap_seats"] else 1


def schedule(cfg, seed0: int):
    """`Planned` for every engagement, in flying order, without end."""
    scenarios = cfg.get("scenarios")
    for i in itertools.count():
        if scenarios:
            for j, sc in enumerate(scenarios):
                seed = seed0 + i * len(scenarios) + j
                for swapped in ((False, True) if sc["swap"] else (False,)):
                    yield Planned(sc["name"], sc, seed, swapped)
        else:
            for swapped in ((False, True) if cfg["swap_seats"] else (False,)):
                yield Planned("", cfg["start"], seed0 + i, swapped)


POINTS = {"win": 2, "draw": 1, "loss": 0}      # per match


def match_winner(outcomes) -> str:
    """Judged outcomes of one match -> `"red"`, `"blue"` or `"draw"`: more wins."""
    red, blue = outcomes.count("kill"), outcomes.count("died")
    return "red" if red > blue else "blue" if blue > red else "draw"


class Tally:
    """Outcome counts per start, one record per engagement, and the matches.

    The counts are after the fleeing rule, which needs each match's
    engagements in the order they were flown -- the order `add` is called in.
    `new_match` starts the next match: its fleeing count starts again.
    """

    def __init__(self, names=None, forgiven=None):
        self.names = names or {"red": "red", "blue": "blue"}
        self.forgiven = forgiven
        self.rows: dict = {}
        self.records: list = []
        self.matches: list = []           # judged outcomes, one list per match
        self.new_match()

    def new_match(self) -> None:
        self._flown: list = []
        self.matches.append([])

    def fled_before(self) -> dict:
        """Engagements of this match each side has fled so far."""
        return {s: sum(s in fleeing.fled_sides(r["fled"]) for r in self._flown)
                for s in fleeing.SIDES}

    def carry(self, outcome: str, fled=None) -> None:
        """An engagement of this match flown earlier, elsewhere: a resumed match."""
        self._flown.append({"outcome": outcome, "fled": fled})
        self.matches[-1].append(fleeing.judge(self._flown, self.forgiven)[-1][0])

    def add(self, planned: Planned, info) -> dict:
        """-> `{"outcome": ..., "note": ...}`: the outcome after the rule."""
        fled = info.get("fled")
        self._flown.append({"outcome": info["outcome"], "fled": fled})
        outcome, penalised = fleeing.judge(self._flown, self.forgiven)[-1]
        self.matches[-1].append(outcome)
        label = planned.label
        self.rows.setdefault(label, dict.fromkeys(OUTCOMES, 0))[outcome] += 1
        count = self.fled_before()
        note = "   ".join(
            f"{self.names[s]} fled ({count[s]}): "
            + ("judged a loss" if s in penalised else "forgiven")
            for s in fleeing.fled_sides(fled))
        self.records.append(dict(
            match=len(self.matches), seed=planned.seed, starts=label,
            result=LABEL[outcome], result_as_flown=LABEL[info["outcome"]],
            decided_on=info.get("decided_on"),
            left_altitude_band=info.get("disqualified"),
            fled=fled, judged_for_fleeing=list(penalised) or None,
            longest_flee_s=info.get("flee_s"),
            t=round(info["t"], 1), red_health=round(info["own_health"], 3),
            blue_health=round(info["opp_health"], 3)))
        return {"outcome": outcome, "note": note}

    def ordered(self) -> dict:
        return dict(self.rows)            # in flying order

    def results(self) -> list:
        """Each match that flew anything: (winner, red wins, blue wins, draws)."""
        return [(match_winner(m), m.count("kill"), m.count("died"),
                 sum(o in ("mutual", "timeout") for o in m))
                for m in self.matches if m]


def match_plan(cfg, seed0: int, tally: Tally, passes: int | None = None):
    """`schedule`, one pass per match, every engagement of it flown.

    Lazy on purpose: the fleeing count each engagement starts with depends on
    the results `tally` has by then.
    """
    stream = schedule(cfg, seed0)
    for m in itertools.count():
        if passes is not None and m >= passes:
            return
        if m:
            tally.new_match()
        for _ in range(per_pass(cfg)):
            yield next(stream)._replace(fled_before=tally.fled_before())


def arena_env(cfg, red, blue):
    """The env a match is flown in: `red` in the red seat, `blue` the opponent.

    `cfg` may be a saved copy without `flee`: the defaults apply.
    """
    return arena.ArenaEnv(cfg["start"], blue, action_mode=red.mode,
                          altitude_band_ft=cfg["altitude_band_ft"],
                          time_limit_s=cfg["time_limit_s"], decide_on_health=True,
                          aim_aspect_damage=True,
                          flee=fleeing.config(cfg.get("flee")))


def play(cfg, red, blue, plan, tally: Tally) -> None:
    """Every engagement in `plan`, without a window."""
    env = arena_env(cfg, red, blue)
    for p in plan:
        obs, _ = env.reset(seed=p.seed, options={"swapped": p.swapped, "start": p.start,
                                                 "fled_before": p.fled_before})
        while True:
            obs, _, term, trunc, info = env.step(red.act(obs))
            if term or trunc:
                tally.add(p, info)
                break


def report(red, blue, rows: dict, records: list = (), results: list = ()) -> None:
    """Outcome counts per start -> the table, the matches, and who left or fled."""
    if not rows:
        print("\n  no engagement ran to the end")
        return
    print(f"\n  {'starts':16s}" + "".join(f"{LABEL[o]:>11s}" for o in OUTCOMES))
    total = dict.fromkeys(OUTCOMES, 0)
    for label, c in rows.items():
        print(f"  {label:16s}" + "".join(f"{c[o]:>11d}" for o in OUTCOMES))
        for o in OUTCOMES:
            total[o] += c[o]
    if len(rows) > 1:
        print(f"  {'total':16s}" + "".join(f"{total[o]:>11d}" for o in OUTCOMES))
    played = sum(total.values())
    print(f"\n  {red.name} {total['kill']} - {total['died']} {blue.name}"
          f"   ({played} engagements)")
    points = {"red": 0, "blue": 0}
    for k, (winner, rw, bw, draws) in enumerate(results, 1):
        for side in points:
            points[side] += POINTS["draw" if winner == "draw" else
                                   "win" if winner == side else "loss"]
        who = "draw" if winner == "draw" else f"{(red if winner == 'red' else blue).name} wins"
        print(f"  match {k}: {rw} - {bw}" + (f", {draws} drawn" if draws else "")
              + f"  ->  {who}")
    if results:
        print(f"  points (win {POINTS['win']}, draw {POINTS['draw']}): "
              f"{red.name} {points['red']}, {blue.name} {points['blue']}")
    left = [r["left_altitude_band"] for r in records if r.get("left_altitude_band")]
    if left:
        print(f"  left the altitude band: {red.name} {left.count('red')}, "
              f"{blue.name} {left.count('blue')}, both {left.count('both')}")
    fled = [s for r in records for s in fleeing.fled_sides(r.get("fled"))]
    if fled:
        lost = [s for r in records for s in (r.get("judged_for_fleeing") or ())]
        print(f"  fled: {red.name} {fled.count('red')}, {blue.name} {fled.count('blue')}"
              f"   judged a loss for it: {red.name} {lost.count('red')}, "
              f"{blue.name} {lost.count('blue')}")


def save(cfg, red, blue, tally: Tally, mode: str) -> None:
    """The match to `results/<red>_vs_<blue>_<yymmdd>_<hhmm>.json`.

    `results/` sits next to `config.yaml`.  A file of the same name -- two
    matches in one minute -- is never overwritten; the second gets `_2`.
    """
    if not tally.records:
        print("  nothing to save")
        return
    now = datetime.datetime.now()
    folder = cfg["_dir"] / "results"
    folder.mkdir(parents=True, exist_ok=True)
    base = f"{red.name}_vs_{blue.name}_{now:%y%m%d_%H%M}"
    path, k = folder / f"{base}.json", 2
    while path.exists():
        path, k = folder / f"{base}_{k}.json", k + 1
    rows = tally.ordered()
    total = {o: sum(c[o] for c in rows.values()) for o in OUTCOMES}
    data = dict(
        red=dict(name=red.name, policy=red.note),
        blue=dict(name=blue.name, policy=blue.note),
        when=now.isoformat(timespec="seconds"), mode=mode,
        start=dict(cfg["start"]), scenarios=cfg.get("scenarios"),
        altitude_band_ft=cfg["altitude_band_ft"],
        time_limit_s=cfg["time_limit_s"], damage="aim x aspect", flee=cfg["flee"],
        score={LABEL[o]: total[o] for o in OUTCOMES} | {"engagements": len(tally.records)},
        per_arrangement={a: {LABEL[o]: c[o] for o in OUTCOMES} for a, c in rows.items()},
        matches=[dict(winner=w, red_wins=rw, blue_wins=bw, draws=d)
                 for w, rw, bw, d in tally.results()],
        engagements=tally.records,
    )
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  wrote {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None,
                    help="default: config.yaml next to this file")
    ap.add_argument("--red", default=None, help="override config `red`")
    ap.add_argument("--blue", default=None, help="override config `blue`")
    ap.add_argument("--n", type=int, default=None,
                    help="passes over the scenarios, each on new seeds (without "
                         "`scenarios`: seeds, each flown both ways).  Default: "
                         "config `repeats` (`engagements`), on screen or not")
    ap.add_argument("--seed0", type=int, default=1_000_000,
                    help="first seed")
    ap.add_argument("--watch", action="store_true", help="on screen")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="--watch only: replay speed, 1 = real time, 0 = as "
                         "fast as it goes.  + and - double and halve it")
    ap.add_argument("--tacview", action="store_true",
                    help="--watch only: live TacView (Windows)")
    ap.add_argument("--out", action="store_true",
                    help="also save the result to results/<red>_vs_<blue>_"
                         "<yymmdd>_<hhmm>.json, next to config.yaml")
    args = ap.parse_args(argv)

    cfg = arena.load_config(args.config)
    red = _team(cfg, "red", args.red)
    blue = _team(cfg, "blue", args.blue)
    if red.scripted:
        raise SystemExit("`red` must be a policy folder; a scripted pilot can "
                         "only fly `blue`")
    print(f"  red   {red.name:28s} {red.note}")
    print(f"  blue  {blue.name:28s} {blue.note}")

    if cfg["scenarios"]:
        print("  a match: " + ", ".join(
            sc["name"] + (" x2" if sc["swap"] else "") for sc in cfg["scenarios"])
            + f"  ({per_pass(cfg)} engagements)")
    tally = Tally({"red": red.name, "blue": blue.name}, cfg["flee"]["forgiven"])
    n = args.n or int(cfg["repeats"] if cfg["scenarios"] else cfg["engagements"])
    if args.watch:
        import viewer
        sinks = []
        if args.tacview:
            from aircombat_gym.core.tacview import AcmiRealtime
            live = AcmiRealtime()
            sinks.append(live)
            print(f"  TacView real-time telemetry: {live.address}")
            print("    TacView: Record -> Real-time Telemetry -> that address")
        env = arena_env(cfg, red, blue)
        viewer.watch(env, red, blue, match_plan(cfg, args.seed0, tally, n),
                     speed=args.speed, sinks=sinks, on_result=tally.add)
        for s in sinks:
            s.close()
    else:
        play(cfg, red, blue, match_plan(cfg, args.seed0, tally, n), tally)

    report(red, blue, tally.ordered(), tally.records, tally.results())
    if args.out:
        save(cfg, red, blue, tally, "watch" if args.watch else "score")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
