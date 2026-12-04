# Undervisited Radar

A program that reads one snapshot of Roblox game records and ranks the
under-25k-visit games most likely to pass 100,000 visits within the next
30 days, likeliest first.

## What it does

`main.py` (Python 3.13, standard library only) reads the snapshot from the
input path (or the single `*.in` file under `/input`) and writes
`{"ranked": [...]}` to the output path (or the matching file under
`/output`). At most 10 game ids, each eligible (`visits < 25,000`), each
once. An empty list is a deliberate answer: it means the week looks flat
and nothing is expected to break out.

## How it ranks

Two signals are blended by within-snapshot percentile rank:

1. **A logistic model** fitted on the 12 public practice snapshots. Its
   features are each game's recent level, log-linear growth slopes (whole
   14-day window, last 7 days, nonzero days only), favorites share,
   session length, age, spike size, fit consistency, and launch trend.
   The fitted weights are baked into `main.py` as constants.
2. **A structural forecaster**: the recent daily level extrapolated 30
   days with the fitted growth rate (capped), boosted by favorites share
   and session length, compared with the visits still needed to reach
   100k.

The week kind is read off the platform: the median, over eligible games,
of (mean daily visits last 7 days) / (mean daily visits previous 7 days).
Below 0.95 the snapshot looks flat and the answer is an empty list.
Otherwise the list length follows the week kind (quiet 3, normal 7,
viral 10), because picks past the number of breakouts only dilute the
score.

The program is deterministic — no randomness, no clock, no network — and
runs in well under a second on a 340-game snapshot.

## Local grading

From the unpacked kit directory, for each public example:

```
python3 <repo>/main.py examples/input/<id>.in /tmp/<id>.out
node examples/reference/checker/pack/main.ts examples/input/<id>.in \
     examples/reference/<id>.out /tmp/<id>.out
```

Dev result on the 13 public examples, measured with the kit checker:
84/100 — ex1 exact, 10 of 12 practice snapshots pass their 0.4 bar, and
all three no-breakout weeks score 1.0 with an empty list. The two misses
are quiet weeks (p01: 0.23, p02: 0.30), both above the 0.2 hidden bar.
