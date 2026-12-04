# Undervisited Radar

A program that reads one snapshot of Roblox game records and ranks the
small games (under 25,000 total visits) most likely to pass 100,000 visits
within the following 30 days.

## Usage

```sh
python3 main.py <snapshot.in> <answer.out>
```

With no arguments it reads the single `*.in` file under `/input` and writes
the matching `*.out` file under `/output`. `--input` / `--output` flags
work too.

## How it ranks

Two signals are blended by percentile rank inside the snapshot:

1. **A logistic model** over 31 per-game features — recent daily level,
   growth ratios, trend slope, spike and consistency measures, favorites
   share, session length, age, and the visits still needed to reach
   100,000. Its weights were fitted on the 12 public practice snapshots
   and are baked into `main.py` as constants.
2. **A structural forecaster**: the mean daily visits of the last 7 days,
   projected 30 days forward at the game's recent growth rate (from the
   last-7 / first-7 days ratio, capped at +10% a day), boosted by a
   quality factor from favorites share and session length.

The blend is 90% logistic, 10% structural.

How many games are listed depends on the week kind, read off the data:
the median over all games of (mean last 7 days) / (mean first 7 days).
A weak week (ratio below 0.95) lists nothing; a flat week lists 3; a
growing week 7; a strongly growing week 10.

The program is deterministic, uses only the Python standard library, and
needs no network. It runs in well under a second per snapshot.
