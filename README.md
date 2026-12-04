# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/airdropjepe45-svg/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/airdropjepe45-svg/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

## What it does

`main.py` reads each snapshot JSON in the input directory (`/input/<id>.in`,
or `$MAKEFUN_INPUT_DIR`) and writes `/output/<id>.out` containing
`{"ranked": [...]}` — up to 10 eligible game ids (visits < 25,000) ranked by
estimated probability of reaching 100,000 total visits within 30 days.

## Model

- Per-game features from the 14 daily counts: recent level, sustained
  log-linear growth (fit on nonzero days only, so pre-release zeros do not
  fake a slope), exponential/flat 30-day projections vs. the visits still
  needed, trajectory smoothness, spike/fade indicators, favorites share
  and session length as staying-power signals, and age/new-launch terms.
- Two gradient-boosted tree ensembles over those features — one logistic
  on the breakout label, one regressing log final visits — blended by
  rank. Weights were fitted offline on the 12 public practice snapshots
  and are embedded as constants; inference is pure Python standard library.
- Week kind (quiet / normal / viral / none) is estimated from platform-wide
  drift of daily visits; probabilities are recalibrated to the kind's
  expected breakout count, and the list length is chosen to maximize the
  expected contest points by Monte Carlo — including an empty list for
  no-breakout weeks.

## Validation

Leave-one-snapshot-out over the 12 practice snapshots (models refit
without the held-out week): every practice week passes its 0.4 bar, the
three no-breakout weeks correctly return empty lists, and the brief's
example returns exactly `["g114"]`. Local grade: 100/100 points, 13/13
public examples passed, byte-identical on regrade.

## Run

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```
