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
PAY = [0, 250, 500, 700, 1000, 1400, 1700, 2000]              # trophy steps for what a match pays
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


# ---------- The big scrape (duels_scrape.py, duels-data branch) ----------
TOPS = [0, 500, 750, 1000, 1250, 1500, 1750, 2000, 99999]      # the lobby goes by the trio's HIGHEST brawler (Jan 1)


def lookalike(top, foe):
    """Bots carry three brawlers within a few trophies of your highest one (R2 0.996 on 122,000 of them); 5% of real opponents do too."""
    return max(abs(x - top) for x in foe) < 0.2 * (top + 50) and max(foe) - min(foe) < 0.2 * (max(foe) + 50)


def newton(X, y, C):
    def f(t):
        z = X @ t
        e = 1 / (1 + np.exp(-z)) - y
        return C * np.logaddexp(0, -z * (2 * y - 1)).sum() + 0.5 * t @ t, C * (X.T @ e) + t
    return so.minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 400}).x


def big_model(out_path):
    """Preferred when the scrape is fresh: only games where BOTH players really exist (a bot has no battle log: the API answers 404).

    Two different questions, two sets of numbers (Jan 1, 133,198 real games):
      b   how tough a brawler is to face: one fit over everybody, both players' skill, power and trophies included.
      ov  what a brawler is worth to the person BRINGING it: everybody compared with themselves on their other trios. b alone overstates
          that 2.5 times (good players pick good brawlers): 8 points a log-odd against 19 for the other side. ov adds a part learned only from
          those comparisons, 6.9 standard errors on players it never saw.
    Map fit (8 errors) and brawler against brawler (16) hold up the same way. Pairs on one team and strength by trophies don't, so they're out."""
    try:
        with open(os.path.join(HERE, "duels_who.json"), encoding="utf-8") as f:
            who = json.load(f)
        G = load_store(os.path.join(HERE, "duels_big.json"))
    except (OSError, ValueError):
        return False
    nm, read, gone = names(), who["read"], who["gone"]
    since = (datetime.now(timezone.utc) - timedelta(days=DAYS)).strftime("%Y%m%dT%H%M%S")
    chg = load_changes(since)
    A = []
    for g in G.values():
        if g["t"] < since or g["wo"] == g["lo"] or any(not isinstance(x, int) for c in ("wt", "lt", "wp", "lp") for x in g[c]):
            continue
        g["w"], g["l"] = [nm(x) for x in g["w"]], [nm(x) for x in g["l"]]
        A.append(g)
    del G
    A.sort(key=lambda g: g["t"])
    real = [g for g in A if g["wo"] in read and g["lo"] in read]
    if len(real) < 15000:
        return False
    n = len(real)
    use = {}
    for g in real:
        for x in g["w"] + g["l"]:
            use[x] = use.get(x, 0) + 1
    NM, MP = sorted(use), sorted({g["map"] for g in real})
    K, ni, mi = len(NM), {x: i for i, x in enumerate(NM)}, {m: i for i, m in enumerate(MP)}
    w, l = (np.array([[ni[x] for x in g[c]] for g in real]) for c in "wl")
    (wt, lt), (wp, lp) = ((np.array([g[c + k] for g in real], float) for c in "wl") for k in "tp")
    mp = np.array([[mi[g["map"]]] for g in real])
    late = [np.array([[x in chg and g["t"] >= chg[x] for x in g[c]] for g in real]) for c in "wl"]
    pl, u = np.unique([[g["wo"], g["lo"]] for g in real], return_inverse=True)
    u = u.reshape(-1, 2)

    def oh(ix, v, m):
        return sp.csr_matrix((np.broadcast_to(np.asarray(v, float), ix.shape).ravel(), (np.repeat(np.arange(n), ix.shape[1]), ix.ravel())), (n, m))

    def cov(t, p):
        m = t.mean(1)
        return np.c_[m / 500, np.minimum(m, 600) / 300, np.minimum(900, t.max(1) - m) / 300, ((p - 9) / 2).sum(1), (p >= 11).sum(1) * 0.5,
                     (t.max(1) >= 2000) * 0.5, np.minimum(t.max(1), 2000) / 500]
    U = oh(u, [[2.0, -2.0]], len(pl))
    CW, CL = cov(wt, wp), cov(lt, lp)
    samp = np.array([(g["s"] == "w") - (g["s"] == "l") for g in real], float)[:, None] * 0.5
    BW, BL, XW, XL = oh(w, 1, K), oh(l, 1, K), oh(w, late[0], K), oh(l, late[1], K)
    a, b = np.repeat(w, 3, 1), np.tile(l, (1, 3))
    H = 0.25 * oh(np.minimum(a, b) * K + np.maximum(a, b), np.where(a == b, 0, np.where(a < b, 1, -1)), K * K)
    MW, ML = 0.3 * oh(w + K * mp, 1, K * len(MP)), 0.3 * oh(l + K * mp, 1, K * len(MP))
    X = sp.hstack([U, sp.csr_matrix(np.c_[CW - CL, samp]), BW - BL, XW - XL, H, MW - ML]).tocsr()
    cut = np.cumsum([0, len(pl), CW.shape[1] + 1, K, K, K * K, K * len(MP)])
    y2, p2 = np.r_[np.ones(n), np.zeros(n)], np.r_[u[:, 0], u[:, 1]]
    own1 = sp.vstack([BW, BL]).tocsr()

    def fit1(rows):       # one row a game, written from the winner's side; every other row is flipped so both labels exist
        k = np.arange(len(rows)) % 2 == 1
        t = newton(sp.diags(np.where(k, -1.0, 1.0)) @ X[rows], np.where(k, 0.0, 1.0), 0.16)
        return [t[i:j] for i, j in zip(cut, cut[1:])]

    def sides(t):
        """Both sides of every game: my covariates, my brawlers, my map fit, matchups, everything theirs."""
        c, B, Xc, h, m = t[1][:-1], t[2], t[3], t[4], t[5]
        cv, br, mf = (CW @ c, CL @ c), (BW @ B + XW @ Xc, BL @ B + XL @ Xc), (MW @ m, ML @ m)
        hh = H @ h
        return np.r_[np.c_[cv[0], br[0], mf[0], hh, -(cv[1] + br[1] + mf[1])], np.c_[cv[1], br[1], mf[1], -hh, -(cv[0] + br[0] + mf[0])]]

    def self_(mask, cols):
        """Keep players with 3+ games and take each player's own average out."""
        i = np.where(mask)[0]
        q = np.unique(p2[i], return_inverse=True)[1]
        i = i[np.bincount(q)[q] >= 3]
        q = np.unique(p2[i], return_inverse=True)[1]
        k = np.bincount(q)
        d = lambda v: v - (np.bincount(q, v) / k)[q]
        return i, q, np.column_stack([d(cols[i, j]) for j in range(cols.shape[1])]), d(y2[i])

    def slopes(q, Z, Y):
        G_ = np.linalg.inv(Z.T @ Z)
        t = G_ @ (Z.T @ Y)
        r = Y - Z @ t
        S_ = np.column_stack([np.bincount(q, Z[:, j] * r) for j in range(Z.shape[1])])
        return t, np.sqrt(np.diag(G_ @ (S_.T @ S_) @ G_))

    def direct(mask, S2):
        i, q, Z, Y = self_(mask, S2)
        R = Y - Z @ np.linalg.lstsq(Z, Y, rcond=None)[0]
        E, k = own1[i], np.bincount(q)
        A_ = sp.csr_matrix((np.ones(len(q)), (q, np.arange(len(q))))) @ E
        return np.linalg.solve((E.T @ E - A_.T @ sp.diags(1 / k) @ A_).toarray() + 300 * np.eye(K), E.T @ R - A_.T @ (np.bincount(q, R) / k))
    # Test on players the numbers have never seen, each compared with themselves.
    fold, res = np.random.default_rng(0).permutation(len(pl)) % 4, []
    for f in range(4):
        hold = fold[u] == f
        tr = ~hold.any(1)
        S2 = sides(fit1(np.where(tr)[0]))
        e = direct(np.r_[tr, tr], S2)
        i, q, Z, Y = self_(np.r_[hold[:, 0], hold[:, 1]], np.c_[S2, own1 @ e])
        res.append(slopes(q, Z, Y))
    W_ = 1 / np.array([r[1] for r in res]) ** 2
    sl, se = (np.array([r[0] for r in res]) * W_).sum(0) / W_.sum(0), W_.sum(0) ** -0.5
    keys = ("levels and trophies", "brawlers", "map", "matchups", "theirs", "direct")
    rep = {"duels": "big scrape", "n": len(A), "real": n, "players": len(pl), "points": {k: [round(100 * x, 1), round(100 * s_, 1)] for k, x, s_ in zip(keys, sl, se)}}
    if sl[4] < 20 * se[4] or sl[1] < 3 * se[1]:
        print(json.dumps({**rep, "duels": "big scrape failed its test; using the regular games"}))
        return False
    full = sl[4]                                        # points that one log-odd is worth when nothing is overstated
    keep = lambda i, top=1.0: float(min(top, sl[i] / full)) if sl[i] > 2.5 * se[i] else 0.0
    t = fit1(np.arange(n))
    e = direct(np.ones(2 * n, bool), sides(t))
    cnt = np.array([use[x] for x in NM], float)
    B = t[2] + np.where([x in chg for x in NM], t[3], 0)
    B = B - (B * cnt).sum() / cnt.sum()
    OV = keep(1) * B + (sl[5] / full if sl[5] > 2.5 * se[5] else 0) * e
    OV = OV - (OV * cnt).sum() / cnt.sum()
    M = 0.3 * t[5].reshape(len(MP), K)
    M = M - M.mean(1, keepdims=True)
    hs, cf = keep(3), t[1][:-1]
    lvl = {str(p): round(float(cf[3] * (11 - p) / 2 + cf[4] * 0.5), 3) if p < 11 else 0 for p in range(1, 12)}
    zero = float(cov(np.full((1, 3), 800.0), np.full((1, 3), 11.0))[0] @ cf)
    maps, face, bot = {}, {}, [0, 0]
    # Trophies one brawler gets for a win and a loss, by that brawler's own trophies (Duels pays all three at once).
    pay = [[[0, 0], [0, 0]] for _ in PAY]
    for g in A:
        for c, s in (("w", 0), ("l", 1)):
            v = g.get(c + "c") or []
            if len(v) == 3 and all(isinstance(x, int) for x in v):
                for tt, x in zip(g[c + "t"], v):
                    q = pay[max(i for i, x0 in enumerate(PAY) if tt >= x0)][s]
                    q[0] += 1
                    q[1] += x
    for g in A:
        for c, o in (("w", "l"), ("l", "w")):          # c = the player whose log was read, o = who they met
            if c not in g["s"]:
                continue
            top = max(g[c + "t"])
            f = face.setdefault(next(i for i in range(len(TOPS) - 1) if top < TOPS[i + 1]), {"n": 0, "b": {}, "ot": 0, "bots": 0, "all": 0, "lv": 0})
            f["all"] += 1
            f["bots"] += 1 if g[o + "o"] in gone else 0 if g[o + "o"] in read else 0.72 if lookalike(top, g[o + "t"]) else 0
            if g[o + "o"] in gone:
                bot[0] += 1
                bot[1] += c == "w"
            if g[o + "o"] not in read:
                continue
            f["n"] += 1
            f["ot"] += max(g[o + "t"])
            f["lv"] += zero - float(cov(np.array([g[o + "t"]], float), np.array([g[o + "p"]], float))[0] @ cf)
            M_ = maps.setdefault(g["map"], {"n": 0, "b": {}})
            M_["n"] += 1
            for x in g[o]:
                f["b"][x] = f["b"].get(x, 0) + 1
                M_["b"][x] = M_["b"].get(x, 0) + 1
    for f in face.values():
        f["ot"], f["lv"], f["bots"] = round(f["ot"] / max(1, f["n"])), round(f["lv"] / max(1, f["n"]), 3), round(f["bots"] / f["all"], 3)
    save_json(out_path, {
        "v": 3, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n": len(A), "real": n, "players": len(pl),
        "check": rep["points"], "own": 1, "opp": 1, "top": 0, "lv": lvl, "botwin": round(bot[1] / bot[0], 3) if bot[0] else 0.9,
        "b": {x: round(float(B[i]), 4) for i, x in enumerate(NM) if use[x] >= 300}, "ov": {x: round(float(OV[i]), 4) for i, x in enumerate(NM) if use[x] >= 300}, "c": use,
        "lo": round(keep(0), 3), "m": {f"{x}|{m}": round(float(M[j, i]), 4) for j, m in enumerate(MP) for i, x in enumerate(NM) if abs(M[j, i]) >= 0.01}, "mo": round(keep(2), 3),
        "h": {f"{NM[i // K]}|{NM[i % K]}": round(float(t[4][i] * 0.25 * hs), 4) for i in np.where(np.abs(t[4] * 0.25 * hs) >= 0.01)[0]},
        "pay": {"e": PAY, "v": [[round(q[1] / q[0], 2) for q in p] for p in pay]} if all(q[0] >= 200 for p in pay for q in p) else None,
        "maps": {m: v for m, v in maps.items() if v["n"] >= 100}, "bands": TOPS, "face": face})
    print(json.dumps({**rep, "bytes": os.path.getsize(out_path), "level_9_cost": lvl["9"]}))
    return True


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "duels.json")
    if big_model(out_path):
        return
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
