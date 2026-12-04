"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes
{"ranked": [game ids]} -- at most 10 eligible games (visits < 25,000) the
program expects to reach 100,000 visits within the 30 days after the
snapshot, likeliest first.

How it ranks
------------
Two independent signals are blended by within-snapshot percentile rank:

1. A logistic model fitted on the 12 public practice snapshots.  Its
   features are the game's recent level, log-linear growth slopes (whole
   window, last 7 days, and nonzero days only), favorites share, session
   length, age, spike size, fit consistency, and launch trend; the fitted
   weights, feature means and scales are baked in below.
2. A structural forecaster: the recent daily level extrapolated 30 days
   with the fitted growth rate (capped), boosted by favorites share and
   session length, compared with the visits still needed to reach 100k.

The week kind is read off the platform: the median, over eligible games,
of (mean daily visits last 7 days) / (mean daily visits previous 7 days).
When that median is below 0.95 the whole snapshot looks flat and no game
clears a conservative bar, so the answer is an empty list -- the only way
to pass a week where nothing breaks out.  Otherwise the list length
follows the week kind (quiet 3, normal 7, viral 10), because extra picks
past the number of breakouts only dilute the score.

The program is deterministic (no randomness, no clock, no network) and
runs in well under a second on a 340-game snapshot.  Standard library only.
"""

import json
import math
import os
import statistics
import sys

# ---------------------------------------------------------------------------
# Logistic model fitted on the 12 public practice snapshots (lam = 2.0).
# Feature order matches FEATURES below; W holds the 30 weights plus bias.
# ---------------------------------------------------------------------------
W = [0.3952499911, 0.6745578079, 0.6912471807, 0.179940374, 0.6440503651,
     0.1549501182, -0.1206262264, 0.3874682446, 0.4595323321, 0.3083417204,
     -0.1463797327, 0.4277697024, -0.0088216564, 0.042696964, 0.189544433,
     0.1680039827, -0.0364685051, 0.4958665175, -1.2646474031, 0.0079251348,
     0.2179694443, 0.1368509371, 0.018073025, 0.3193363094, 0.4584817259,
     -0.1212255536, -0.2080979921, 0.0052725057, 0.2509814185, 0.2078828425,
     -5.9929732023]
MU = [1.7738588416, 2.0531341412, 3.5005397248, 4.9713611853, 0.0163986565,
      0.1085961703, 0.120374038, 0.2549759362, 0.05246721, 1.3898709677,
      3.572774634, 0.8522580645, 1.1687246714, 0.2313689402, 0.127311828,
      0.321135139, 7.4708e-06, 0.1983221542, 0.2187363274, 0.2109388196,
      0.3217044973, 0.4668651444, 0.0097247823, 0.111808185, 0.0223655914,
      0.001442843, 0.3604301075, 1.9759112185, -0.1535341676, -0.0355213889]
SD = [0.8368409887, 0.6822803567, 0.5710929919, 0.0310419576, 0.1000961121,
      0.2483953515, 0.1954854008, 0.6874921592, 0.0298469749, 0.7748135707,
      1.5817431155, 0.2876971381, 1.6942604079, 0.9555127158, 0.3333219561,
      0.8558422464, 0.0003601493, 0.1624699424, 0.2122107711, 0.6253404147,
      0.8571112073, 0.1813222358, 0.0598768943, 0.7705431478, 0.1478694415,
      0.1106819337, 0.480125239, 0.6751220586, 0.8367843067, 0.6823361695]

# Blend weight for the logistic percentile rank (1 - ALPHA for structural).
ALPHA = 0.5
# Median platform growth below this means "nothing breaks out": empty list.
GATE = 0.95
# List-length caps by week kind (median platform growth bands).
CAP_QUIET = 3
CAP_NORMAL = 7
CAP_VIRAL = 10
BAND_QUIET = 1.02
BAND_NORMAL = 1.20


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def loglin(values):
    """Slope and intercept of log(max(v, 1)) against day index."""
    n = len(values)
    xs = list(range(n))
    ys = [math.log(v if v > 1 else 1) for v in values]
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return b, my - b * mx


def nonzero_fit(d):
    """Log-linear slope over nonzero days only, plus residual std and
    the fraction of nonzero steps that went up."""
    idx = [i for i, v in enumerate(d) if v > 0]
    if len(idx) < 2:
        return 0.0, 0.0, 0.5
    xs = idx
    ys = [math.log(d[i]) for i in idx]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, 0.0, 0.5
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    a = my - b * mx
    resid = [y - (a + b * x) for x, y in zip(xs, ys)]
    mean_r = sum(resid) / len(resid)
    var = sum((r - mean_r) ** 2 for r in resid) / len(resid)
    ups = 0
    steps = 0
    prev = None
    for i in idx:
        if prev is not None:
            steps += 1
            if d[i] > prev:
                ups += 1
        prev = d[i]
    return b, math.sqrt(var), (ups / steps if steps else 0.5)


def geo_sum(level, b, days=30):
    """Sum of level * exp(b*t) for t = 1..days."""
    if level <= 0:
        return 0.0
    g = math.exp(b)
    if abs(g - 1.0) < 1e-9:
        return level * days
    return level * g * (g ** days - 1.0) / (g - 1.0)


def game_features(g, plat, case_med7, case_last):
    """The 30 logistic features, in the order W/MU/SD expect."""
    d = g["daily_visits"]
    n = len(d)
    nz = [v for v in d if v > 0]
    last7 = sum(d[-7:]) / 7.0
    first7 = sum(d[:7]) / 7.0
    b14, _ = loglin(d)
    b7, _ = loglin(d[-7:])
    bnz, resid_std, up_frac = nonzero_fit(d)
    med7 = statistics.median(d[-7:])
    med3 = statistics.median(d[-3:])
    med_prev = statistics.median(d[-7:-3]) if n >= 7 else med3
    fav = g["favorites"] / g["visits"] if g["visits"] > 0 else 0.0
    fav_c = min(fav, 0.2)
    need = 100000 - g["visits"]
    age = g["days_since_release"]
    young = 1.0 if age <= 4 else 0.0
    mean_nz = sum(nz) / len(nz) if nz else 0.0
    first_nz = nz[0] if nz else 0
    last_nz = nz[-1] if nz else 0
    trend = math.log(clip(last_nz / max(1, first_nz), 0.2, 5.0)) if nz else 0.0
    declining = 1.0 if nz and last_nz < 0.85 * first_nz else 0.0
    return [
        math.log10(med7 + 1),
        math.log10(d[-1] + 1),
        math.log10(g["visits"] + 1),
        math.log10(need),
        clip(bnz, -0.5, 0.6),
        clip(b7, -0.6, 0.6),
        clip(b14, -0.5, 0.6),
        math.log(clip(last7 / first7, 0.1, 10.0)) if first7 > 0 else 0.0,
        fav_c,
        g["avg_session_min"] / 10.0,
        math.log(age),
        len(nz) / 14.0,
        math.log(max(1.0, max(d) / max(1.0, med7))),
        math.log(clip(med3 / max(1.0, med_prev), 0.1, 10.0)),
        young,
        young * math.log10(d[-1] + 1),
        math.log10(max(1.0, med7 * 30.0 / need)),
        plat,
        resid_std,
        math.log(clip(d[-1] / max(1.0, med7), 0.2, 5.0)),
        young * math.log10(mean_nz + 1),
        up_frac,
        bnz * fav_c * 10.0,
        trend,
        1.0 if len(nz) == 1 else 0.0,
        young * trend,
        declining,
        math.log10(first_nz + 1),
        math.log10(med7 + 1) - case_med7,
        math.log10(d[-1] + 1) - case_last,
    ]


def logistic_p(feats):
    z = W[-1]
    for w, mu, sd, x in zip(W, MU, SD, feats):
        z += w * (x - mu) / sd
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def structural_score(g):
    """log(projected 30-day visits / visits still needed)."""
    d = g["daily_visits"]
    nz = [v for v in d if v > 0]
    if not nz:
        return -99.0
    med7 = statistics.median(d[-7:])
    mean_nz = sum(nz) / len(nz)
    level = med7 if med7 > 0 else mean_nz
    bnz, _, _ = nonzero_fit(d)
    b = clip(bnz, -0.05, 0.15)
    if g["days_since_release"] <= 4:
        trend = math.log(clip(nz[-1] / max(1, nz[0]), 0.5, 3.0))
        if len(nz) == 1:
            b = max(b, 0.0)
        else:
            b = clip(trend / max(1, len(nz) - 1), -0.05, 0.15)
        level = mean_nz
    fav = g["favorites"] / g["visits"] if g["visits"] > 0 else 0.0
    sess = g["avg_session_min"]
    q = (clip(fav, 0.01, 0.15) / 0.05) ** 0.3 * (clip(sess, 5, 30) / 13.0) ** 0.3
    q = clip(q, 0.6, 1.8)
    proj = geo_sum(level, b * 0.8) * q
    need = 100000 - g["visits"]
    return math.log(max(1.0, proj) / need)


def percentile_ranks(values):
    """Each value's rank among the values, scaled to [0, 1]."""
    n = len(values)
    if n <= 1:
        return [0.0] * n
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    for rank, i in enumerate(order):
        ranks[i] = rank / (n - 1)
    return ranks


def rank_snapshot(snap):
    games = snap.get("games", [])
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    # Platform drift: total last-7 vs first-7 daily visits, all games.
    tot_first = sum(sum(g["daily_visits"][:7]) for g in games)
    tot_last = sum(sum(g["daily_visits"][-7:]) for g in games)
    plat = math.log(tot_last / tot_first) if tot_first > 0 else 0.0
    # Median per-game recent growth: the week-kind signal.
    ratios = []
    for g in eligible:
        d = g["daily_visits"]
        f7 = sum(d[:7]) / 7.0
        l7 = sum(d[-7:]) / 7.0
        if f7 > 0:
            ratios.append(l7 / f7)
    med_ratio = statistics.median(ratios) if ratios else 0.0
    if med_ratio < GATE:
        return []
    if med_ratio < BAND_QUIET:
        cap = CAP_QUIET
    elif med_ratio < BAND_NORMAL:
        cap = CAP_NORMAL
    else:
        cap = CAP_VIRAL
    case_med7 = statistics.median(
        [math.log10(statistics.median(g["daily_visits"][-7:]) + 1) for g in eligible]
    )
    case_last = statistics.median(
        [math.log10(g["daily_visits"][-1] + 1) for g in eligible]
    )
    probs = []
    structs = []
    for g in eligible:
        feats = game_features(g, plat, case_med7, case_last)
        probs.append(logistic_p(feats))
        structs.append(structural_score(g))
    pr = percentile_ranks(probs)
    sr = percentile_ranks(structs)
    blended = sorted(
        ((ALPHA * p + (1.0 - ALPHA) * s, g["id"])
         for p, s, g in zip(pr, sr, eligible)),
        reverse=True,
    )
    return [gid for _, gid in blended[:cap]]


def resolve_paths(argv):
    """Input/output paths: argv paths, --input/--output flags, else the
    /input + /output convention (single *.in file)."""
    inp = out = None
    args = list(argv[1:])
    if "--input" in args:
        inp = args[args.index("--input") + 1]
    if "--output" in args:
        out = args[args.index("--output") + 1]
    rest = [a for a in args if not a.startswith("--")]
    if inp is None and rest:
        inp = rest[0]
    if out is None and len(rest) > 1:
        out = rest[1]
    if inp is None:
        ins = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        if not ins:
            raise SystemExit("no input file found in /input")
        inp = os.path.join("/input", ins[0])
    if out is None:
        base = os.path.basename(inp)
        stem = base[:-3] if base.endswith(".in") else base
        os.makedirs("/output", exist_ok=True)
        out = os.path.join("/output", stem + ".out")
    return inp, out


def main(argv):
    inp, out = resolve_paths(argv)
    with open(inp, "r", encoding="utf-8-sig") as fh:
        snap = json.load(fh)
    ranked = rank_snapshot(snap)
    parent = os.path.dirname(out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
