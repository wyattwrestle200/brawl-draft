#!/usr/bin/env python3
"""map_fx.py - which ladder maps give the same player more wins? Every update, a few seconds, numpy only.

Matchmaking goes by brawler trophies, so who you meet depends on who else is queuing for that map. For each map this fits how much
more (or less) the sampled player wins there than the SAME player does elsewhere, with lobby trophies, the trophy gap between the teams
and the brawlers (lm.json) held equal. Bot games are left out (they have their own model, lesson 32).

Tested Dec 24 (see CLAUDE.md lesson 33): fitted on half the players, the effect came back at full size on the other half.

Writes maps.json: {"ok", "r" agreement between the two halves, "m": {map: [mode, log-odds against the average map, games]}}
"""
import json
import os
import re
import sys
import zlib
from datetime import datetime, timedelta, timezone

import numpy as np

from store import load_store, save_json

HERE = os.path.dirname(os.path.abspath(__file__))
DAYS = 14
MIN_N = 150         # games before a map is listed
VP, VMODE, VMAP = .25, .0225, .0225     # how much players, modes and maps are expected to differ (log-odds, squared)


def botlike(T, O):
    """Bots: enemy trophies bunched together at your team's average (97% caught, Dec 23). Real lobbies above 2000 look like that too."""
    if sum(T) / len(T) >= 2000:
        return False
    return (max(T) - min(T)) / (max(T) + 50) <= .25 and .85 <= (sum(T) / len(T) + 20) / (sum(O) / len(O) + 20) <= 1.2


def games(S, lm):
    up = lambda x: re.sub(r"[^A-Z0-9]", "", x.upper())
    b, m = {}, {}
    for k, v in lm.get("b", {}).items():
        n, mo = k.split("|")
        b[(up(n), mo)] = v
    for k, v in lm.get("m", {}).items():
        n, mo, mp = k.split("|")
        m[(up(n), mo, mp)] = v
    names = {}
    for g in S.values():
        if g.get("map") and g.get("em"):
            c = names.setdefault(g["map"], {})
            c[g["em"]] = c.get(g["em"], 0) + 1
    names = {mp: max(c, key=c.get) for mp, c in names.items()}
    since = (datetime.now(timezone.utc) - timedelta(days=DAYS)).strftime("%Y%m%dT%H%M%S")
    R = []
    for g in S.values():
        w, l = g.get("w") or [], g.get("l") or []
        if g.get("sd") or g["m"] == "duels" or len(w) != 3 or len(l) != 3 or g.get("t", "") < since or not g.get("map"):
            continue
        if bool(g.get("aw")) == bool(g.get("al")) or len(g.get("as") or []) != 1:
            continue
        won = g["aw"] > 0
        mt, ot = (g.get("wt"), g.get("lt")) if won else (g.get("lt"), g.get("wt"))
        if not mt or not ot or not all(isinstance(x, int) for x in mt + ot) or botlike(ot, mt):
            continue
        e = names.get(g["map"], g["m"])
        z = sum(s * (b.get((up(x), e), 0) + m.get((up(x), e, g["map"]), 0)) for s, T in (((1 if won else -1), w), ((-1 if won else 1), l)) for x in T)
        a = sum(mt + ot) / 6000
        R.append((won, g["as"][0], e, g["map"], a, max(0, a - 1), max(0, a - 1.7), (sum(mt) - sum(ot)) / 1000, z))
    return R


def fit(R):
    """Logistic model by repeated one-block Newton steps: a few smooth terms, then players, modes and maps, each pulled toward 0."""
    y = np.array([r[0] for r in R], float)
    X = np.column_stack([np.ones(len(R)), np.array([r[4:] for r in R], float)])
    ids = []
    for f in (lambda r: r[1], lambda r: r[2], lambda r: r[2] + "|" + r[3]):
        u, i = np.unique(np.array([f(r) for r in R]), return_inverse=True)
        ids.append((u, i))
    be, ef, eta = np.zeros(X.shape[1]), [np.zeros(len(u)) for u, _ in ids], np.zeros(len(R))
    for _ in range(60):
        old = np.concatenate(ef[1:])
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p)
        d = np.linalg.solve(X.T @ (X * W[:, None]) + 1e-3 * np.eye(X.shape[1]), X.T @ (y - p) - 1e-3 * be)
        be, eta = be + d, eta + X @ d
        for j, ((u, i), v) in enumerate(zip(ids, (VP, VMODE, VMAP))):
            p = 1 / (1 + np.exp(-eta))
            d = (np.bincount(i, y - p, len(u)) - ef[j] / v) / (np.bincount(i, p * (1 - p), len(u)) + 1 / v)
            ef[j], eta = ef[j] + d, eta + d[i]
        if np.abs(np.concatenate(ef[1:]) - old).max() < 1e-4:
            break
    mode = dict(zip(ids[1][0], ef[1]))
    return {k: float(v + mode[k.split("|")[0]]) for k, v in zip(ids[2][0], ef[2])}


def main():
    with open(os.path.join(HERE, "lm.json"), encoding="utf-8") as f:
        lm = json.load(f)
    R = games(load_store(os.path.join(HERE, "peer_ladder.json")), lm)
    if len(R) < 20000:
        sys.exit(f"Only {len(R)} games: maps keep their last numbers.")
    n = {}
    for r in R:
        n[r[2] + "|" + r[3]] = n.get(r[2] + "|" + r[3], 0) + 1
    # Does it repeat? Two halves of the players, fitted apart.
    A, B = (fit([r for r in R if zlib.crc32(r[1].encode()) % 2 == h]) for h in (0, 1))
    ks = [k for k in n if n[k] >= 400 and k in A and k in B]
    a, b, w = np.array([A[k] for k in ks]), np.array([B[k] for k in ks]), np.array([min(n[k], 2000) for k in ks], float)
    rr = float(np.cov(a, b, aweights=w)[0, 1] / (np.cov(a, aweights=w) * np.cov(b, aweights=w)) ** .5) if len(ks) >= 12 else 0.0
    F = fit(R)
    mean = sum(F[k] * n[k] for k in F) / len(R)
    out = {k.split("|", 1)[1]: [k.split("|")[0], round(v - mean, 4), n[k]] for k, v in F.items() if n[k] >= MIN_N}
    save_json(os.path.join(HERE, "maps.json"), {"v": 1, "ok": rr >= .35, "r": round(rr, 2), "n": len(R), "m": out,
                                                "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    top = sorted(out.items(), key=lambda x: -x[1][1])
    show = lambda L: ", ".join(f"{mp} {25 * v:+.1f}" for mp, (_, v, _c) in L)
    print(f"Map check: {len(R)} games, {len(out)} maps, halves agree r={rr:.2f}. Easiest: {show(top[:4])}. Hardest: {show(top[-4:])}")


if __name__ == "__main__":
    main()
