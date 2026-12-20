#!/usr/bin/env python3
"""train_lw.py - nightly "results model" for the draft helper.

Fits a regularized logistic regression on recent top-player Ranked games:
brawler strength, brawler x map, brawler x mode, head-to-head matchups and
teammate synergy. It is checked on the newest 15% of games (trained only on
older ones) and written to lw.json only if it beats a coin flip by a clear
margin there. The page blends it with its own model (weights fitted in a
backtest: about 55.5% -> 55.9% of winners called on held-out games).

Needs numpy, scipy and scikit-learn. Reads collected.json and tool/index.html.
"""
import json
import math
import os
import re
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
MC = {"gemGrab": "GG", "brawlBall": "BB", "heist": "HE", "bounty": "BO", "hotZone": "HZ", "knockout": "KO"}
C = 0.08
SCALE = {"B": 1.0, "M": 0.25, "D": 0.3, "H": 0.2, "S": 0.1,     # tuned on a time-split backtest
         "A": 1.0, "K": float(os.environ.get("LW_K", "0.3")), "Q": float(os.environ.get("LW_Q", "0.2"))}   # team comp: class counts per mode / per map
CLS = {}
COMP = os.environ.get("LW_COMP", "0") == "1"   # off: did not improve held-out accuracy (Dec 19 test)
DAYS = 21
GATE = 0.6890   # held-out log loss must beat this (coin flip is 0.6931)


def feats(g):
    f = {}

    def add(k, v):
        f[k] = f.get(k, 0) + v
    A, B, mp, md = g["w"], g["l"], g["map"], g["md"]
    # Games are found through top players' battle logs, and those players win more than average. The count of
    # sampled players on each side is a nuisance term: fitting it keeps their extra wins off their brawlers.
    if g.get("aw") is not None:
        add(("A", "x"), (g.get("aw") or 0) - (g.get("al") or 0))
    for s, T in ((1, A), (-1, B)):
        for n in T:
            add(("B", n), s)
            add(("M", n, mp), s)
            add(("D", n, md), s)
        if COMP and CLS:
            cnt = {}
            for n in T:
                c = CLS.get(n)
                if c:
                    cnt[c] = cnt.get(c, 0) + 1
            for c in "dtmhcas":
                b = min(cnt.get(c, 0), 2)
                add(("K", md, c, str(b)), s)
                add(("Q", mp, c, str(b)), s)
        for i in range(3):
            for j in range(i + 1, 3):
                a, b = sorted((T[i], T[j]))
                if a != b:
                    add(("S", a, b), s)
    for a in A:
        for b in B:
            if a == b:
                continue
            if a < b:
                add(("H", a, b), 1)
            else:
                add(("H", b, a), -1)
    return f


def matrix(games, idx, grow):
    rows, cols, vals, y = [], [], [], []
    r = 0
    for g in games:
        f = feats(g)
        for sign, lab in ((1, 1), (-1, 0)):
            for k, v in f.items():
                if k not in idx:
                    if not grow:
                        continue
                    idx[k] = len(idx)
                rows.append(r)
                cols.append(idx[k])
                vals.append(sign * v * SCALE[k[0]])
            y.append(lab)
            r += 1
    return sp.csr_matrix((vals, (rows, cols)), shape=(r, len(idx))), np.array(y)


def fit(games):
    idx = {}
    X, y = matrix(games, idx, True)
    m = LogisticRegression(C=C, fit_intercept=False, max_iter=3000)
    m.fit(X, y)
    return m, idx


def main():
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(HERE, "lw.json")
    page = open(os.path.join(HERE, "tool", "index.html"), encoding="utf-8").read()
    raw = re.search(r'const RAW="([^"]*)"', page).group(1)
    low = {x.split("|")[0].lower(): x.split("|")[0] for x in raw.split(";")}
    CLS.update({x.split("|")[0]: x.split("|")[1] for x in raw.split(";")})
    nm = lambda n: low.get(n.lower(), n.title())
    since = (datetime.now(timezone.utc) - timedelta(days=DAYS)).strftime("%Y%m%dT%H%M%S")
    G = []
    for g in json.load(open(os.path.join(HERE, "collected.json"), encoding="utf-8")).values():
        if g.get("m") in MC and len(g.get("w", [])) == 3 and len(g.get("l", [])) == 3 and g.get("t", "") >= since:
            G.append({"t": g["t"], "md": MC[g["m"]], "map": g["map"], "w": [nm(x) for x in g["w"]], "l": [nm(x) for x in g["l"]],
                      "aw": g.get("aw"), "al": g.get("al")})
    G.sort(key=lambda g: g["t"])
    if len(G) < 5000:
        print(json.dumps({"lw": "skipped", "reason": f"only {len(G)} games"}))
        return
    cut = int(len(G) * 0.85)
    m, idx = fit(G[:cut])
    Xv, yv = matrix(G[cut:], idx, False)
    p = m.predict_proba(Xv)[:, 1][0::2]
    ll = float(-np.mean(np.log(np.clip(p, 1e-9, 1))))
    acc = float((p > 0.5).mean())
    report = {"games": len(G), "holdout": len(G) - cut, "holdout_logloss": round(ll, 5), "holdout_acc": round(acc, 4)}
    if ll >= GATE:
        report["lw"] = "not shipped (did not beat the gate)"
        print(json.dumps(report))
        return
    m, idx = fit(G)
    W = {"B": {}, "M": {}, "D": {}, "H": {}, "S": {}, "K": {}, "Q": {}, "A": {}}
    coef = m.coef_[0]
    for k, i in idx.items():
        w = float(coef[i]) * SCALE[k[0]]
        if abs(w) < 0.004:
            continue
        key = "|".join(k[1:])
        W[k[0]][key] = round(w, 4)
    report["anchor_effect"] = W["A"].get("x")   # log-odds per sampled top player on a side
    res = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n": len(G), "k": 3.2, "tec": 0.09,
           "check": report, "b": W["B"], "m": W["M"], "d": W["D"], "h": W["H"], "s": W["S"], "ck": W["K"], "cq": W["Q"]}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, separators=(",", ":"))
    report["lw"] = "shipped"
    report["weights"] = {k: len(v) for k, v in W.items()}
    report["bytes"] = os.path.getsize(out)
    print(json.dumps(report))


def ladder_model(out_path):
    """Ladder map fit with the sampling bias taken out.

    Ladder games are found through top players, and on ladder (matched by brawler trophies, not skill) the top
    player's side wins about 9 games in 10. Raw ladder win rates mostly measure which brawlers top players use
    versus which ones their opponents use. This fits, per team: anchor count (the bias), brawler x mode and
    brawler x map. The page uses only the brawler x map part, as each brawler's fit on that map."""
    page = open(os.path.join(HERE, "tool", "index.html"), encoding="utf-8").read()
    raw = re.search(r'const RAW="([^"]*)"', page).group(1)
    low = {x.split("|")[0].lower(): x.split("|")[0] for x in raw.split(";")}
    nm = lambda n: low.get(n.lower(), n.title())
    since = (datetime.now(timezone.utc) - timedelta(days=DAYS)).strftime("%Y%m%dT%H%M%S")
    G = []
    for g in json.load(open(os.path.join(HERE, "collected_trophy.json"), encoding="utf-8")).values():
        if g.get("sd") or g.get("aw") is None or g.get("t", "") < since:
            continue
        w, l = g.get("w", []), g.get("l", [])
        if not w or len(w) != len(l):
            continue
        tt = [x for x in (g.get("wt") or []) + (g.get("lt") or []) if isinstance(x, int)]
        band = 0 if not tt else min(3, int(sum(tt) / len(tt)) // 500)
        G.append((g["t"], g["m"], g.get("map", ""), [nm(x) for x in w], [nm(x) for x in l], g["aw"] - g["al"], band))
    G.sort()
    rep = {"ladder_games": len(G)}
    if len(G) < 8000:
        rep["ladder_model"] = "waiting for more games tagged with the sampled player's side"
        return rep

    def fe(g, flip):
        t, mo, mp, W, L, a, band = g
        A, B = (L, W) if flip else (W, L)
        # the top player's edge is bigger in low-trophy lobbies (they bring a new or barely played brawler and face
        # weak opponents), so it gets its own size per lobby trophy band
        f = {("A",): -a if flip else a, ("AT", str(band)): -a if flip else a}
        for s, T in ((1, A), (-1, B)):
            for n in T:
                f[("LB", n, mo)] = f.get(("LB", n, mo), 0) + s
                f[("LM", n, mo + "|" + mp)] = f.get(("LM", n, mo + "|" + mp), 0) + s * 0.5
        return f

    def mat(games, idx, grow):
        rows, cols, vals, y = [], [], [], []
        for r, g in enumerate(games):
            flip = r % 2 == 1
            for k, v in fe(g, flip).items():
                if k not in idx:
                    if not grow:
                        continue
                    idx[k] = len(idx)
                rows.append(r)
                cols.append(idx[k])
                vals.append(v)
            y.append(0 if flip else 1)
        return sp.csr_matrix((vals, (rows, cols)), shape=(len(games), len(idx))), np.array(y)

    cut = int(len(G) * 0.85)

    def fit_eval(use_brawlers):
        idx = {}
        tr = G[:cut] if use_brawlers else [(t, mo, mp, [], [], a, b) for t, mo, mp, W, L, a, b in G[:cut]]
        te = G[cut:] if use_brawlers else [(t, mo, mp, [], [], a, b) for t, mo, mp, W, L, a, b in G[cut:]]
        X, y = mat(tr, idx, True)
        m = LogisticRegression(C=0.05, fit_intercept=True, max_iter=3000).fit(X, y)
        Xv, yv = mat(te, idx, False)
        p = m.predict_proba(Xv)[:, 1]
        return float(-np.mean(yv * np.log(np.clip(p, 1e-9, 1)) + (1 - yv) * np.log(np.clip(1 - p, 1e-9, 1))))

    ll0, ll1 = fit_eval(False), fit_eval(True)
    rep.update({"ladder_ll_anchor_only": round(ll0, 5), "ladder_ll_with_brawlers": round(ll1, 5)})
    if ll1 > ll0 - 0.001:
        rep["ladder_model"] = "not shipped (brawlers added nothing beyond the sampling bias)"
        return rep
    idx = {}
    X, y = mat(G, idx, True)
    m = LogisticRegression(C=0.05, fit_intercept=True, max_iter=3000).fit(X, y)
    LM, A, LB = {}, None, {}
    for k, i in idx.items():
        w = float(m.coef_[0][i])
        if k[0] == "LM" and abs(w * 0.5) >= 0.01:
            LM[k[1] + "|" + k[2]] = round(w * 0.5, 4)
        elif k[0] == "LB":
            LB[(k[1], k[2])] = w
        elif k[0] == "A":
            A = w
    # Brawler strength per mode (log-odds), centred on the average pick in that mode. Used only for modes with no
    # Ranked version (Duels and the like), where nothing else measures strength.
    use, mn = {}, {}
    for t, mo, mp, W, L, a, b in G:
        mn[mo] = mn.get(mo, 0) + 1
        for x in W + L:
            use[(x, mo)] = use.get((x, mo), 0) + 1
    mean = {}
    for (x, mo), w in LB.items():
        c = use.get((x, mo), 0)
        s0, n0 = mean.get(mo, (0.0, 0))
        mean[mo] = (s0 + w * c, n0 + c)
    LBc = {x + "|" + mo: round(w - mean[mo][0] / max(1, mean[mo][1]), 4) for (x, mo), w in LB.items()
           if use.get((x, mo), 0) >= 30}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n": len(G), "anchor": A, "m": LM,
                   "b": LBc, "mn": mn}, f, separators=(",", ":"))
    rep.update({"ladder_model": "shipped", "anchor_logodds": round(A or 0, 3), "map_fits": len(LM)})
    return rep


if __name__ == "__main__":
    main()
    if "--ladder" in sys.argv:
        print(json.dumps(ladder_model(sys.argv[sys.argv.index("--ladder") + 1])))
