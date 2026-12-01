# Project - WVR

Fly any two policies against each other.

```
project_wvr/
├── config.yaml              who flies, and where they start        <- you edit this
├── train.py                 trains `red` against `blue`
├── match.py                 flies `red` against `blue`
├── arena.py                 used by train.py and match.py
├── viewer.py                the match on screen
├── players/                 the teams, one folder each
│   ├── trainee/             an untrained team to start from
│   ├── policy_01_share/     practice opponents: they fly, but cannot be trained
│   └── policy_02_share/
└── results/                 written by train.py and match.py --out
```

## Rules

- Two F-16s at 20,000 ft, each with a gun. Keep the other aircraft in your gun sight (aim error ≤ 30°, 150–1,500 m) for 1 s and the gun starts to hit.
- Training: every hit takes 0.33 health/s, so about 4 s in the sight without a break brings the other down.
- Match only: a hit takes 1.0 × (1 − aim error/30°) × (0.15 + 0.85 × max(0, cos aa)) health/s — up to 1.0 dead centre from dead astern, at most 0.15 from the side or head-on.
- Shoot the other down and you win. Both down at once is `mutual`.
- Match only: when `time_limit_s` (120 s) runs out, more health wins; a near tie is a `timeout`.
- Match only: run from a pursuer for `flee.time_s` (30 s) and you have fled that engagement. Your first in a match is forgiven; from the second, you lose the moment you reach 30 s.
- Match only: a match is five engagements — abeam twice and chase twice (the starts traded the second time), then head-on once. All five are flown; more wins takes the match and equal wins is a draw. A win is 2 points, a draw 1.
- Leave 20,000 ft ± `altitude_band_ft` (1,000 ft) and you lose.

The match rules, with pictures (in Korean): [rules.html](https://inmo-jang.github.io/aircombat-rl/rules.html).

## `config.yaml`

Set up `config.yaml` before you fly or train: which two teams fly, where each starts, and the altitude rule.

| key                           | meaning                                                                                                                                                                                                                                                                     |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `red`, `blue`             | a team folder as a path from `config.yaml` (`players/trainee`), or a scripted pilot: `ace`, `pursuit`, `lead`, `circler`, `evader`                                                                                                                            |
| `start.red`, `start.blue` | `train.py`: where each starts. `x`, `y` [m] from the arena centre (x east, y north), `heading` [deg, 0 north, clockwise], `speed_kt`                                                                                                                              |
| `start.randomize`           | `position_m`, `heading_deg`: per aircraft, up to ±this. `speed_frac`: both speeds by one factor, within ±this. 0 turns one off                                                                                                                                      |
| `scenarios`                 | `match.py`: the engagements of a match, in order. Each has a `name`, `red` and `blue` starts as above, `swap` (`true`: flown again with the starts traded) and optionally its own `randomize`                                                                 |
| `repeats`                   | `match.py`: how many times the scenarios are flown, each time on new seeds                                                                                                                                                                                                |
| `altitude_band_ft`          | leave 20,000 ft ± this and you lose. 0 turns the rule off                                                                                                                                                                                                                  |
| `time_limit_s`              | `match.py`: the clock [s]; then more health wins                                                                                                                                                                                                                          |
| `flee`                      | `match.py`: fleeing is the other > `range_m` away and getting farther, behind you, pointing at you. Breaks ≤ `grace_s` are ignored. `time_s` of it makes a fled engagement; `forgiven` of those per match stand, the rest are losses. `time_s: 0` turns it off |
| `swap_seats`                | `train.py`, `true`: the trainee takes either `start`, drawn per engagement                                                                                                                                                                                            |

The arena is 50 km in radius. Keep the two starts on the same `y`: positions are projected onto the globe, so a north/south pair is not a mirror image.

## Fly a match

```bash
# at templates/project_wvr
python match.py                              # the score
python match.py --out --watch --tacview --red players/policy_01_share --blue players/policy_02_share
                                             # on screen and live in TacView, these two teams, result saved
```

```
  starts             red wins  blue wins     mutual    timeout
  abeam                     1          0          0          0
  abeam swapped             0          1          0          0
  chase                     1          0          0          0
  chase swapped             1          0          0          0
  head-on                   0          0          0          1
  total                     3          1          0          1

  policy_01_share 3 - 1 policy_02_share   (5 engagements)
  match 1: 3 - 1, 1 drawn  ->  policy_01_share wins
  points (win 2, draw 1): policy_01_share 2, policy_02_share 0
```

A match is the five engagements in `scenarios`, all flown. Abeam and chase are each flown twice, the second time with the starts traded; head-on once. Each team keeps its colour either way.

## Train

```yaml
# config.yaml
red:  players/trainee                 # trained
blue: players/policy_01_share         # the opponent
```

```bash
# at templates/project_wvr
python train.py
```

Each run starts from scratch and writes `results/trainee/s<seed>/policy_net.zip`; copy it into `players/trainee/` to fly it.

## Share your policy

A policy folder holds your reward and training code. To let a classmate fly against you without reading them, share a copy  :

```bash
# from the repository root
python -m tools.share templates/project_wvr/players/trainee --out templates/project_wvr/players/trainee_share
```

The copy keeps only your `State` and the network weights, and is checked to fly exactly like the original.
