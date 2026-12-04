#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes a
ranked shortlist of at most 10 eligible game ids (visits < 25,000), likeliest
first, as {"ranked": [...]}.

How it ranks
------------
Two independent signals are blended by percentile rank inside the snapshot:

1. A logistic model on 31 per-game features (recent daily level, growth
   ratios, trend slope, spike/consistency measures, favorites share, session
   length, age and how far the game still is from 100k visits). Its weights
   were fitted on the 12 public practice snapshots (L2-regularised logistic
   regression, standardised features); the fitted constants are baked in
   below, so the program needs no training data at run time.
2. A structural forecaster: the game's mean daily visits over the last 7
   days, projected 30 days forward at its recent growth rate (growth
   estimated from the last-7-days / first-7-days ratio, capped at +10% a
   day), boosted by a quality factor from its favorites share and average
   session length, and compared with the visits still needed to reach
   100,000.

The blend is 90% logistic, 10% structural (percentile ranks).

How many to list depends on the week kind, read off the data itself: the
median over all games of (mean last 7 days) / (mean first 7 days). A weak
week (ratio < 0.95) lists nothing, a flat week lists 3, a growing week 7,
and a strongly growing week 10. A game only breaks out if visits plus its
next 30 days reach 100,000, so listing fewer, surer picks beats padding
the list when the week looks quiet.

The program is deterministic (no randomness, no clock, no network), reads
only the snapshot file it is given, and runs in well under a second on
~340 games.
"""

import json
import math
import os
import sys

# --------------------------------------------------------------------------
# Fitted logistic model (trained on the 12 public practice snapshots).
# Features, in order, are computed by _features() below; each is
# standardised with MU/SD, weighted by W, and summed with B.
# --------------------------------------------------------------------------
W = [
    -0.05187650059210955, 0.21387303694346643, 0.20632869134361856,
    0.41113818263677154, -0.43902896469999675, -0.25822660871615755,
    1.0680991794382018, 0.7024859722247683, 0.38441396725444926,
    -0.050049625874805236, -0.11794065675974573, 0.3275848645102519,
    -0.4908050915205465, 0.1372470640714869, -0.03468299361713659,
    1.279808886327194, 0.27269309468205266, 0.27269309468205266,
    -0.4972220373973416, -0.43916456393242886, 0.12547524336084895,
    -0.2850620187958672, -0.36033800219699, -0.3516763503121796,
    0.47363024330225156, -0.15355573169669473, 0.1754252023257025,
    -0.28706705204639765, 0.32893276814734024, -0.8072661515876619,
    0.12547524376583297,
]
MU = [
    8.060290587825591, 11.44699286693362, 0.05246721000601697,
    13.898709677419355, 3.6516849955654793, 97.71956989247312,
    4.727516067341347, 4.7122287438902815, 4.624822707388187,
    4.4453585731693, 4.5684409731119615, 4.351114780106765,
    45918832566.976135, 4.504977960196628, 78244014338.82704,
    1.9975883398809573, 0.12352616154429842, 0.12352616154429842,
    2.882637871047855, 0.7400379318677391, 0.8522580645161291,
    0.003642569119258689, 0.08560480026463932, 0.0999209721282265,
    0.09108879761827865, 0.07099153306300209, 23.000469043023237,
    0.8678214957649824, 0.24326563249030822, 0.2679569892473118,
    11.931612903225806,
]
SD = [
    1.3149902108839393, 0.07147594504097918, 0.02984697592663668,
    7.7481357082019695, 1.4809064965449679, 130.0556922231588,
    1.5710085796189392, 1.5461124289882393, 1.5022400161672882,
    1.429476388314608, 1.6631567037646309, 1.809445394548303,
    171400825210.48563, 9.464077523036357, 273038175987.00424,
    2.5026273128470597, 0.20431918463770776, 0.20431918463770776,
    2.5647921800201123, 0.7916489285275268, 0.2876971391497694,
    0.00774698872613789, 0.1271338333290725, 0.16730097097372415,
    0.1477235470021075, 0.080538136278236, 49.87395407209803,
    0.8428996275822375, 0.1641382203230335, 0.4428950688894809,
    4.027759935096771,
]
B = -5.282262423272693

LOGIT_WEIGHT = 0.9  # blend: 90% logistic, 10% structural (percentile ranks)
TARGET = 100000
ELIGIBLE_BELOW = 25000


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _std(xs):
    if not xs:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _features(game, daily, visits):
    """The 31 model features, in the same order as W/MU/SD."""
    n = len(daily)
    fav_share = game.get("favorites", 0) / max(visits, 1)
    sess = float(game.get("avg_session_min", 0) or 0)
    age = int(game.get("days_since_release", 1) or 1)
    first7 = _mean(daily[:7]) if n >= 7 else _mean(daily)
    last7 = _mean(daily[-7:])
    last3 = _mean(daily[-3:])
    mean_all = _mean(daily)
    med3 = _median(daily[-3:])
    med5 = _median(daily[-5:])
    last1 = float(daily[-1]) if daily else 0.0
    ratio = last7 / max(first7, 1e-9)
    need = TARGET - visits
    safe_need = max(need, 1)
    # log-linear trend of log1p(daily) over the snapshot window
    xs = list(range(n))
    ys = [math.log1p(v) for v in daily]
    xm = _mean(xs)
    ym = _mean(ys)
    denom = sum((x - xm) ** 2 for x in xs)
    slope = (
        sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / max(denom, 1e-9)
        if n > 1
        else 0.0
    )
    nz = sum(1 for v in daily if v > 0)
    return [
        math.log1p(visits),                    # log_visits
        math.log1p(safe_need),                 # log_need
        fav_share,                             # fav_share
        sess,                                  # sess
        math.log1p(age),                       # log_age
        float(age),                            # age
        math.log1p(last1),                     # last1
        math.log1p(last3),                     # last3
        math.log1p(last7),                     # last7
        math.log1p(mean_all),                  # mean14
        math.log1p(med3),                      # med3
        math.log1p(med5),                      # med5
        ratio,                                 # ratio_l7f7
        math.log(max(ratio, 1e-3)),            # log_ratio_l7f7
        last3 / max(first7, 1e-9),             # ratio_l3f7
        last1 / max(mean_all, 1e-9),           # ratio_l1m
        slope,                                 # slope
        slope,                                 # slope7 (same trend)
        max(daily) / max(mean_all, 1e-9) if daily else 0.0,  # spike
        _std(daily) / max(mean_all, 1e-9),     # cv
        nz / max(n, 1),                        # nz_frac
        last1 / safe_need,                     # last1_div_need
        last7 * 30.0 / safe_need,              # last7_div_need
        last3 * 30.0 / safe_need,              # last3_div_need
        med3 * 30.0 / safe_need,               # med3_div_need
        visits / safe_need,                    # visits_div_need
        math.log1p(last7) * max(math.log(max(ratio, 1e-3)), -2.0),  # growth_x_level
        sess * fav_share,                      # sess_x_fav
        math.log1p(last7) * fav_share,         # log_last7_x_fav
        1.0 if age <= 14 else 0.0,             # new_launch
        float(nz),                             # days_active
    ]


def _logit_prob(feats):
    z = B
    for w, mu, sd, x in zip(W, MU, SD, feats):
        z += w * (x - mu) / sd
    z = max(min(z, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-z))


def _projected(game, daily, visits):
    """Structural 30-day projection: recent level x capped growth, quality-boosted."""
    last7 = _mean(daily[-7:])
    first7 = _mean(daily[:7]) if len(daily) >= 7 else _mean(daily)
    ratio = last7 / max(first7, 1e-9)
    growth = ratio ** (1.0 / 7.0) - 1.0
    growth = max(min(growth, 0.10), -0.03)
    future = 0.0
    level = last7
    for t in range(1, 31):
        future += level * (1.0 + growth) ** t
    fav_share = game.get("favorites", 0) / max(visits, 1)
    sess = float(game.get("avg_session_min", 0) or 0)
    quality = 0.8 + 2.0 * fav_share + 0.02 * sess
    quality = max(min(quality, 1.5), 0.75)
    return visits + future * quality


def _pct_rank(values):
    """Deterministic percentile ranks: (rank + 0.5) / n, ties broken by order."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    for r, i in enumerate(order):
        ranks[i] = (r + 0.5) / len(values)
    return ranks


def _week_ratio(games):
    """Median over every game of (mean last 7 days) / (mean first 7 days)."""
    ratios = []
    for game in games:
        daily = [float(v) for v in game.get("daily_visits", [])]
        if not daily:
            continue
        first7 = _mean(daily[:7]) if len(daily) >= 7 else _mean(daily)
        last7 = _mean(daily[-7:])
        ratios.append(last7 / max(first7, 1e-9))
    return _median(ratios)


def rank_games(snapshot):
    games = snapshot.get("games", []) or []
    eligible = []
    for game in games:
        visits = game.get("visits", 0)
        if visits is None or visits >= ELIGIBLE_BELOW:
            continue
        daily = [float(v) for v in game.get("daily_visits", [])]
        if not daily:
            daily = [0.0]
        eligible.append((game, daily, visits))
    if not eligible:
        return []

    probs = []
    projected = []
    for game, daily, visits in eligible:
        probs.append(_logit_prob(_features(game, daily, visits)))
        projected.append(_projected(game, daily, visits))

    rp = _pct_rank(probs)
    rs = _pct_rank([math.log(max(p, 1.0)) for p in projected])
    scored = []
    for (game, _daily, _visits), a, b in zip(eligible, rp, rs):
        scored.append((LOGIT_WEIGHT * a + (1.0 - LOGIT_WEIGHT) * b, game["id"]))
    # Highest blend first; id breaks ties so output is byte-identical on repeats.
    scored.sort(key=lambda t: (-t[0], t[1]))

    wr = _week_ratio(games)
    if wr < 0.95:
        k = 0
    elif wr < 1.02:
        k = 3
    elif wr < 1.20:
        k = 7
    else:
        k = 10
    return [gid for _s, gid in scored[:k]]


def _resolve_paths(argv):
    """Input/output paths: argv paths, --input/--output flags, else /input scan."""
    inp = None
    outp = None
    positional = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--input" and i + 1 < len(argv):
            inp = argv[i + 1]
            i += 2
        elif a.startswith("--input="):
            inp = a[len("--input="):]
            i += 1
        elif a == "--output" and i + 1 < len(argv):
            outp = argv[i + 1]
            i += 2
        elif a.startswith("--output="):
            outp = a[len("--output="):]
            i += 1
        elif a.startswith("-"):
            i += 1
        else:
            positional.append(a)
            i += 1
    if inp is None and len(positional) >= 1:
        inp = positional[0]
    if outp is None and len(positional) >= 2:
        outp = positional[1]
    if inp is None:
        for base in ("/input", "input"):
            if os.path.isdir(base):
                ins = sorted(f for f in os.listdir(base) if f.endswith(".in"))
                if ins:
                    inp = os.path.join(base, ins[0])
                    break
    if inp is not None and outp is None:
        stem = os.path.splitext(os.path.basename(inp))[0]
        for base in ("/output", "output"):
            parent = os.path.dirname(base)
            if os.path.isdir("/output") or base == "output":
                outp = os.path.join(base, stem + ".out")
                break
        else:
            outp = os.path.join("/output", stem + ".out")
    if inp is None:
        raise SystemExit("no input snapshot given (pass a path or --input)")
    if outp is None:
        outp = os.path.splitext(inp)[0] + ".out"
    return inp, outp


def main(argv):
    inp, outp = _resolve_paths(argv)
    with open(inp, "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)
    parent = os.path.dirname(outp)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(outp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
