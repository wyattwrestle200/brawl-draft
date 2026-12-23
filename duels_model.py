#!/usr/bin/env python3
"""duels_model.py - what wins Duels, for the Duels tab. Runs with the daily training; writes duels.json.

A Duel is one player with three brawlers against another. The hard part is that good players pick good brawlers, so
"this trio wins 75%" mostly says who plays it. So brawler strength is measured on the opponents people run into, every
sampled player gets a skill term of their own, and then the result is tested on players the model has never seen (checks below).

Tested Dec 22 on 13,167 Duels from 1,524 players:
  - opponent's three brawlers: predict on unseen players (log loss 0.0132 better).
  - your own three: real within unseen players, at about half size (slope 0.55 +- 0.09).
  - brawler against brawler: real, full size (slope 0.96 +- 0.27).
  - map: probably real, small (slope 0.5 to 0.8 +- 0.5). What people BRING does differ by map and trophies.
  - order you play them in: helped only on known players, nothing on new ones (-0.2 to 0.1 +- 0.5). Not used.
  - top brawler far above the trio's average: costs about 0.29 log-odds (7 points) per 300 trophies, players compared with themselves.
  - strength by trophy level, brawler classes: nothing. Trio identity ("pairs") only learned who the player was.
"""
import json
import os
import random
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import scipy.optimize as so
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

from patch_watch import names
from store import load_store, save_json
from train_lw import load_changes

HERE = os.path.dirname(os.path.abspath(__file__))
DAYS, MAXN = 21, 40000
SC = {"U": 4.0, "B": 0.8, "H": 0.4, "M": 0.3, "X": 1.0, "N": 0.8}   # how freely each kind of number may move (tuned on held-out sessions)
BANDS = [0, 500, 700, 1000, 1400, 1800, 99999]            # average trophies of the trio you bring


def load():
    nm, R, seen = names(), [], set()
    since = (datetime.now(timezone.utc) - timedelta(days=DAYS)).strftime("%Y%m%dT%H%M%S")
    for fn in ("collected_trophy.json", "peer_ladder.json"):
        for k, g in load_store(os.path.join(HERE, fn)).items():
            if g.get("m") != "duels" or k in seen or g.get("aw") is None or g.get("t", "") < since:
                continue
            a = g["aw"] - g["al"]
            wt, lt = g.get("wt") or [], g.get("lt") or []
            if abs(a) != 1 or any(len(x) != 3 for x in (g["w"], g["l"], wt, lt)) or not all(isinstance(x, int) for x in wt + lt):
                continue
            seen.add(k)
            W, L = [nm(x) for x in g["w"]], [nm(x) for x in g["l"]]
            me, op, mt, ot = (W, L, wt, lt) if a > 0 else (L, W, lt, wt)
            R.append({"t": g["t"], "map": g.get("map") or "", "me": me, "op": op, "mt": mt, "ot": ot, "y": int(a > 0),
                      "who": (g.get("as") or [""])[0]})
    R.sort(key=lambda r: r["t"])
    return R[-MAXN:], load_changes(since)


def feats(r, chg):
    g = max(-10, min(10, (sum(r["mt"]) - sum(r["ot"])) / 300)) / 3
    f = {("c", "1"): 1, ("c", "gap"): g, ("c", "abs"): abs(g), ("U", r["who"]): SC["U"]}

    def add(k, v):
        f[k] = f.get(k, 0) + v * SC[k[0]]
    for t in r["ot"]:      # brawlers under 700 are often not fully upgraded
        f[("c", "olow")] = f.get(("c", "olow"), 0) + (t < 300) + 0.4 * (300 <= t < 700)
    for t in r["mt"]:
        f[("c", "mlow")] = f.get(("c", "mlow"), 0) + (t < 300) + 0.4 * (300 <= t < 700)
    # Strength and map fit are learned from the opponent's side only: opponents aren't chosen for being good. Learning from
    # the sampled side too made Meg a top pick because 31 specialists play her; opponents with her win no more than average.
    for x in r["op"]:
        add(("B", x), -1)
        add(("M", x, r["map"]), -1)
        if x in chg and r["t"] >= chg[x]:
            add(("X", x), -1)
    for x in r["me"]:
        add(("N", x), 1)
    for x in r["me"]:
        for z in r["op"]:
            if x != z:
                add(("H",) + tuple(sorted((x, z))), 1 if x < z else -1)
    return f


def design(R, chg):
    ix, rr, cc, vv = {}, [], [], []
    for i, r in enumerate(R):
        for k, v in feats(r, chg).items():
            rr.append(i)
            cc.append(ix.setdefault(k, len(ix)))
            vv.append(float(v))
    return sp.csr_matrix((vv, (rr, cc)), shape=(len(R), len(ix))), ix


def fit(X, y):
    return LogisticRegression(C=0.08, fit_intercept=False, max_iter=2000).fit(X, y).coef_[0]


def strengths(w, ix):
    return {k: float(w[i]) * SC[k[0]] for k, i in ix.items() if k[0] in SC and k[0] not in "UN"}


def pieces(R, W, chg):
    """Per game, from weights W: own trio, opponent's trio, map part, matchups."""
    b = lambda x, t: W.get(("B", x), 0) + (W.get(("X", x), 0) if x in chg and t >= chg[x] else 0)
    out = np.zeros((len(R), 4))
    for i, r in enumerate(R):
        out[i, 0] = sum(b(x, r["t"]) for x in r["me"])
        out[i, 1] = -sum(b(x, r["t"]) for x in r["op"])
        out[i, 2] = sum(W.get(("M", x, r["map"]), 0) for x in r["me"]) - sum(W.get(("M", x, r["map"]), 0) for x in r["op"])
        out[i, 3] = sum(W.get(("H",) + tuple(sorted((x, z))), 0) * (1 if x < z else -1) for x in r["me"] for z in r["op"] if x != z)
    return out


def within(A, y, u, n):
    """Logistic slopes for the columns of A with one skill term per player (prior sd 1). Returns slopes and errors."""
    K = A.shape[1]

    def f(t):
        z = A @ t[:K] + t[K:][u]
        e = 1 / (1 + np.exp(-z)) - y
        return np.logaddexp(0, -z * (2 * y - 1)).sum() + 0.5 * (t[K:] ** 2).sum(), np.r_[A.T @ e, np.bincount(u, e, n) + t[K:]]
    t = so.minimize(f, np.zeros(K + n), jac=True, method="L-BFGS-B", options={"maxiter": 1500}).x
    p = 1 / (1 + np.exp(-(A @ t[:K] + t[K:][u])))
    w = p * (1 - p)
    B = A - np.array([np.bincount(u, w * A[:, j], n) / (np.bincount(u, w, n) + 1) for j in range(K)]).T[u]
    return t[:K], np.sqrt(np.diag(np.linalg.inv(B.T @ (w[:, None] * A))))


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "duels.json")
    R, chg = load()
    if len(R) < 5000:
        print(json.dumps({"duels": "waiting for more games", "n": len(R)}))
        return
    y = np.array([r["y"] for r in R])
    X, ix = design(R, chg)
    ppl = sorted({r["who"] for r in R})
    pi = {p: i for i, p in enumerate(ppl)}
    u = np.array([pi[r["who"]] for r in R])
    # Test: strengths learned from four fifths of the players, slopes measured on the rest.
    order = ppl[:]
    random.Random(0).shuffle(order)
    fold = {p: i % 5 for i, p in enumerate(order)}
    fo = np.array([fold[r["who"]] for r in R])
    Z = np.zeros((len(R), 4))
    for k in range(5):
        t = fo == k
        Z[t] = pieces([r for r in R if fold[r["who"]] == k], strengths(fit(X[~t], y[~t]), ix), chg)
    mt = np.array([r["mt"] for r in R], float)
    mean, top = mt.mean(1), np.minimum((mt.max(1) - mt.mean(1)) / 300, 3)
    s, e = within(np.c_[np.ones(len(R)), Z, top, mean / 500], y, u, len(ppl))
    up = mt.min(1) >= 400        # trophy gaps are judged only where no brawler is a fresh, under-upgraded one
    s2, e2 = within(np.c_[np.ones(up.sum()), Z[up], top[up], mean[up] / 500], y[up], u[up], len(ppl))
    chk = {k: [round(float(a), 2), round(float(b), 2)] for k, a, b in
           (("own", s[1], e[1]), ("opp", s[2], e[2]), ("map", s[3], e[3]), ("match", s[4], e[4]), ("top", s2[5], e2[5]))}
    ok = s[2] > 4 * e[2] and s[1] > 2.5 * e[1]
    rep = {"duels": "shipped" if ok else "not shipped (own or opposing brawlers failed on unseen players)",
           "n": len(R), "players": len(ppl), "slopes": chk}
    if not ok:
        print(json.dumps(rep))
        return
    W = strengths(fit(X, y), ix)
    use, seen = {}, {}
    for r in R:
        for x in r["op"]:
            seen[x] = seen.get(x, 0) + 1
        for x in r["me"] + r["op"]:
            use[x] = use.get(x, 0) + 1
            seen.setdefault(x, 0)
    B = {x: W.get(("B", x), 0) + (W.get(("X", x), 0) if x in chg else 0) for x in use}
    mid = sum(B[x] * use[x] for x in B) / sum(use.values())
    maps, face = {}, {}
    for r in R:
        m = maps.setdefault(r["map"], {"n": 0, "b": {}})
        band = next(i for i in range(len(BANDS) - 1) if sum(r["mt"]) / 3 < BANDS[i + 1])
        f = face.setdefault(band, {"n": 0, "b": {}, "ot": 0})
        m["n"] += 1
        f["n"] += 1
        f["ot"] += sum(r["ot"]) / 3
        for x in r["op"]:
            m["b"][x] = m["b"].get(x, 0) + 1
            f["b"][x] = f["b"].get(x, 0) + 1
    for f in face.values():
        f["ot"] = round(f["ot"] / f["n"])
    keep = {m for m, v in maps.items() if v["n"] >= 100}
    hs = min(1.0, max(0.0, float(s[4]))) if s[4] > 2 * e[4] else 0.0       # matchups only while they pass their own test
    ms = min(1.0, max(0.0, float(s[3])))
    save_json(out_path, {
        "v": 1, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n": len(R), "players": len(ppl), "check": chk,
        "own": round(min(1.0, float(s[1])), 3), "opp": round(min(1.3, float(s[2])), 3), "top": round(max(-0.6, min(0.0, float(s2[5]))), 3),
        "b": {x: round(B[x] - mid, 4) for x in B if seen[x] >= 40}, "c": seen,
        "m": {f"{k[1]}|{k[2]}": round(v * ms, 4) for k, v in W.items() if k[0] == "M" and k[2] in keep and abs(v * ms) >= 0.004},
        "h": {f"{k[1]}|{k[2]}": round(v * hs, 4) for k, v in W.items() if k[0] == "H" and abs(v * hs) >= 0.01},
        "maps": {m: v for m, v in maps.items() if m in keep}, "bands": BANDS, "face": face})
    rep["bytes"] = os.path.getsize(out_path)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
