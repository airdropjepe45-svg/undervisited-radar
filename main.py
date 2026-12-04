#!/usr/bin/env python3
"""Undervisited Radar: rank eligible Roblox games (<25k visits) by breakout chance.

Reads snapshot JSON files from the input dir, writes {"ranked": [...]} per file.
Model: logistic regression on trajectory features (level, sustained growth,
staying power) with per-week/global blended normalization and pairwise terms;
list length chosen by expected score under a week-kind prior estimated from
platform-wide drift. Deterministic; Python standard library only.
"""
import json
import math
import os
import statistics as st
import sys

GMU = [4.712229, -2.727719, -2.88914, -3.315741, 0.016495, 0.015304, 0.524672, 1.389871, 3.651685, 0.143656, 0.513412, 0.382774, 0.049247, 8.060291, 0.025465, 0.00968, 1.080056, 0.421306, 0.852258, 0.384775, 0.359901, 0.12129, 0.006882, 0.466134, 6.306165]
GSD = [1.546112, 2.689101, 2.205635, 1.554312, 0.131739, 0.086717, 0.29847, 0.774814, 1.480906, 0.35074, 0.185398, 1.133282, 0.131951, 1.31499, 0.212725, 0.078784, 3.171642, 1.234077, 0.287697, 0.335252, 0.317191, 0.180896, 0.08267, 1.233105, 1.141295]
WTS = [0.150665, 0.06118, 0.122871, 0.150518, -0.014144, 0.031691, 0.139926, 0.110053, -0.102945, 0.034493, 0.023205, 0.066046, 1.945691, 0.055576, -0.011355, -0.019418, 0.106719, 0.077175, -0.026338, -0.053992, -0.034868, 0.000494, -0.052573, 0.033612, -0.157225, 0.256498, 0.076363, -0.013049, 0.100199, 0.238787, 0.26317, -0.045773, -0.094131, 0.076263, -0.06681, 0.278226, 0.24095, 0.159178, 0.280353, -0.091634, 0.282448, -0.123742, -0.082732, -0.143634, -0.066121, 0.058732, -0.068079, 0.144851, 0.025765, 0.723925, 0.025002, -0.106278, 0.019308, 0.172256, 0.108391, 0.211475, 0.181874, 0.775715, -0.176852, -0.112706, -0.117204, -0.101124, -0.029288, 0.198273, 0.374402, -0.052221, -0.03844, 0.078442, 0.099027, 0.512638, 0.478629, -0.11188, -0.110257, -0.120418, -0.071275, -0.02436, -0.160422, 0.296573, -0.131463, -0.067412, -0.236671, 0.317486, -0.087676, -0.159284, 0.40256, 0.73696]
BIAS = -4.787689
ALPHA = 0.5
CORE = [0, 1, 2, 4, 5, 6, 7, 10, 13, 19]
DISC = [1 / math.log2(i + 2) for i in range(10)]
DSUM = [sum(DISC[:m]) for m in range(11)]


def slope_r2(d, last=None):
    pts = [(i, math.log(x)) for i, x in enumerate(d) if x > 0]
    if last:
        pts = pts[-last:]
    if len(pts) < 3:
        return 0.0, 0.0
    n = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    den = n * sxx - sx * sx
    if den == 0:
        return 0.0, 0.0
    sl = (n * sxy - sx * sy) / den
    ic = (sy - sl * sx) / n
    mean_y = sy / n
    ss_res = sum((p[1] - (sl * p[0] + ic)) ** 2 for p in pts)
    ss_tot = sum((p[1] - mean_y) ** 2 for p in pts)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return sl, max(0.0, min(1.0, r2))


def game_feats(g, drift):
    d = g["daily_visits"]
    v = g["visits"]
    need = 100000 - v
    last3 = sum(d[-3:]) / 3
    prev3 = sum(d[-6:-3]) / 3 if len(d) >= 6 else (sum(d[:-3]) / max(1, len(d) - 3) if len(d) > 3 else 0.0)
    g_rec, r2_rec = slope_r2(d, last=7)
    g_full, r2_full = slope_r2(d)
    nz = [x for x in d if x > 0]
    smooth = sum(1 for a, b in zip(nz, nz[1:]) if b >= a) / max(1, len(nz) - 1) if len(nz) > 1 else 0.5
    consec = 0
    for a, b in zip(reversed(d[:-1]), reversed(d[1:])):
        if b >= a and a > 0:
            consec += 1
        else:
            break

    def proj(r0, decay):
        lvl = last3
        tot = 0.0
        r = r0
        for _ in range(30):
            lvl *= 1 + r
            tot += lvl
            r *= decay
        return tot

    r_rec = min(max(math.exp(g_rec) - 1, -0.05), 0.45)
    r_full = min(max(math.exp(g_full) - 1, -0.05), 0.45)
    p_exp = proj(r_rec, 0.98)
    p_expf = proj(r_full, 0.98)
    p_flat = last3 * 30
    fav = g.get("favorites", 0) / max(1, v)
    sess = g.get("avg_session_min", 0)
    age = g.get("days_since_release", 1)
    new = 1.0 if age <= 5 else 0.0
    ll3 = math.log1p(last3)
    return [
        ll3,
        math.log((p_exp + 50) / (need + 50)),
        math.log((p_expf + 50) / (need + 50)),
        math.log((p_flat + 50) / (need + 50)),
        min(max(g_rec, -0.3), 0.5),
        min(max(g_full, -0.3), 0.5),
        fav * 10,
        sess / 10,
        math.log1p(age),
        new,
        smooth,
        math.log((last3 + 10) / (prev3 + 10)),
        drift,
        math.log1p(v),
        min(max(g_rec, -0.3), 0.5) * sess / 10,
        min(max(g_rec, -0.3), 0.5) * fav * 10,
        ll3 * sess / 10 * new,
        ll3 * fav * 10 * new,
        len(nz) / 14,
        r2_full,
        r2_rec,
        consec / 7,
        1.0 if (age <= 3 and last3 > 1200) else 0.0,
        ll3 * ll3 * new / 10,
        math.log(need / (last3 + 30)),
    ]


def week_drift(games):
    ds = []
    for g in games:
        d = g["daily_visits"]
        h = max(1, len(d) // 2)
        ds.append(math.log1p(sum(d[-h:]) / h) - math.log1p(sum(d[:h]) / h))
    if not ds:
        return 0.0, 0.0
    return st.median(ds), sum(1 for x in ds if x > 0.1) / len(ds)


def kind_probs(drift, frac):
    cents = [(-0.10, 0.30), (-0.02, 0.35), (0.075, 0.47), (0.24, 0.74)]
    ds = [-(((drift - c[0]) / 0.06) ** 2 + ((frac - c[1]) / 0.09) ** 2) for c in cents]
    mx = max(ds)
    ex = [math.exp(x - mx) for x in ds]
    s = sum(ex)
    return [x / s for x in ex]


def choose(ranked, drift, frac):
    kp = kind_probs(drift, frac)
    dist = {0: kp[0]}
    for b in (2, 3, 4):
        dist[b] = dist.get(b, 0) + kp[1] / 3
    for b in (4, 5, 6, 7, 8):
        dist[b] = dist.get(b, 0) + kp[2] / 5
    dist[10] = dist.get(10, 0) + kp[3]
    ps = [p for _, p in ranked]
    best_k, best_e = 0, -1.0
    for k in range(11):
        num = sum(ps[i] * DISC[i] for i in range(min(k, len(ps))))
        e = 0.0
        for b, pb in dist.items():
            if b == 0:
                e += pb * (1.0 if k == 0 else 0.0)
            else:
                e += pb * num / DSUM[max(k, min(b, 10))]
        if e > best_e:
            best_e, best_k = e, k
    return [i for i, _ in ranked[:best_k]]


def rank_snapshot(games):
    drift, frac = week_drift(games)
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    feats = [game_feats(g, drift) for g in elig]
    m = len(feats[0])
    wmu = [sum(f[j] for f in feats) / len(feats) for j in range(m)]
    wsd = []
    for j in range(m):
        var = sum((f[j] - wmu[j]) ** 2 for f in feats) / len(feats)
        wsd.append(math.sqrt(var) or 1.0)
    scored = []
    for g, f in zip(elig, feats):
        x = [ALPHA * (f[j] - wmu[j]) / wsd[j] + (1 - ALPHA) * (f[j] - GMU[j]) / GSD[j] for j in range(m)]
        x[12] = drift
        x = x + [x[j] * drift * 5 for j in (0, 1, 4, 5, 6, 7)]
        core = [x[j] for j in CORE]
        x = x + [core[i] * core[j] / 3 for i in range(len(core)) for j in range(i, len(core))]
        z = BIAS + sum(wj * xj for wj, xj in zip(WTS, x))
        scored.append((g["id"], 1 / (1 + math.exp(-z))))
    ranked = sorted(scored, key=lambda t: (-t[1], t[0]))
    # Recalibrate: scale top-12 probability mass to the kind's expected breakouts.
    kp = kind_probs(drift, frac)
    exp_b = kp[1] * 3 + kp[2] * 6 + kp[3] * 14
    top_sum = sum(p for _, p in ranked[:12])
    if top_sum > 0:
        scale = min(3.0, exp_b / top_sum)
        ranked = [(i, min(0.97, p * scale)) for i, p in ranked]
    return choose(ranked, drift, frac)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    inputs = [n for n in names if n.endswith(".in")] or names
    for name in inputs:
        path = os.path.join(in_dir, name)
        if not os.path.isfile(path):
            continue
        stem = name[:-3] if name.endswith(".in") else name
        try:
            with open(path, encoding="utf-8-sig") as f:
                snap = json.load(f)
            picks = rank_snapshot(snap.get("games", []))
        except Exception:
            picks = []
        out_path = os.path.join(out_dir, stem + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": picks}) + "\n")
        os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
