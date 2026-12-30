#!/usr/bin/env python3
"""kit_model.py - what each upgrade is worth, from kit_scrape.py's players. Run by hand; writes kit.json, which build.py puts in the page.

  python3 kit_model.py kit_big.json.gz lw.json

Ranked rounds only, because there opponents are matched on Rank Score, not on the brawler you bring. (On the ladder an under-geared brawler simply sits at
lower trophies, which hides the cost.) Everybody is compared with themselves: the same player on brawlers with and without the upgrade, after taking out how strong
the draft was (lw.json) and how well they know the brawler (its best trophies). Standard errors are by player. The effects are then checked on the half of the
players not used to fit them, and shrunk by the slope found there.
"""
import gzip
import json
import sys
from datetime import datetime, timezone

import numpy as np

from hacker_watch import MC
from store import save_json

F = ["sp1", "g1", "nohc", "gear0", "gear1", "bf2", "bf3", "mast"]  # under 2 star powers, under 2 gadgets, no hypercharge, no gears, one gear, 2+ Buffies, all 3, trophies doubled


def opener(p):
    return gzip.open(p, "rt", encoding="utf-8") if p.endswith(".gz") else open(p, encoding="utf-8")


def feats(k):
    nb = bin(k[5]).count("1")
    return [k[2] < 2, k[1] < 2, not k[3], k[4] == 0, k[4] == 1, nb >= 2, nb >= 3, float(np.log2(max(k[7], 50) / 500))]


def main():
    with opener(sys.argv[1]) as f:
        D = json.load(f)
    with opener(sys.argv[2]) as f:
        lw = json.load(f)
    up = {x.upper(): x for x in lw["b"]}
    key = lambda a, b: a + "|" + b if a < b else b + "|" + a

    def side(X, mp, md):
        return sum(lw["b"].get(x, 0) + lw["d"].get(x + "|" + md, 0) + lw["m"].get(x + "|" + mp, 0) for x in X) + sum(lw["s"].get(key(X[i], X[j]), 0) for i, j in ((0, 1), (0, 2), (1, 2)))

    rows = []
    for i, p in enumerate(D["p"].values()):
        for t, ty, md, mp, me, pw, tr, won, al, en, et, ep, mt in p["g"]:
            T, E = [up.get(x) for x in [me] + al], [up.get(x) for x in en]
            k = p["k"].get(me)
            if ty != "R" or md not in MC or pw != 11 or not k or None in T + E:
                continue
            z = side(T, mp, MC[md]) - side(E, mp, MC[md]) + sum(lw["h"].get(key(a, b), 0) * (1 if a < b else -1) for a in T for b in E if a != b)
            rows.append([i, won, T[0], z] + feats(k))
    pid, y = np.array([r[0] for r in rows]), np.array([r[1] for r in rows], float)
    names = sorted({r[2] for r in rows})
    b = np.array([names.index(r[2]) for r in rows])
    Z = np.array([r[3:] for r in rows], float)
    BD = np.eye(len(names))[b][:, 1:]

    def fit(mask, X):
        """Within-player least squares with a dummy per brawler; standard errors by player."""
        q = np.unique(pid[mask], return_inverse=True)[1]
        n = np.bincount(q)
        ok = n[q] >= 4
        dm = lambda v: v - (np.bincount(q, v) / n)[q]
        A = np.column_stack([dm(v) for v in np.column_stack([X[mask], BD[mask]]).T])[ok]
        Y, q = dm(y[mask])[ok], q[ok]
        G = np.linalg.inv(A.T @ A + 1e-6 * np.eye(A.shape[1]))
        be = G @ (A.T @ Y)
        r = Y - A @ be
        S = np.column_stack([np.bincount(q, A[:, j] * r, q.max() + 1) for j in range(A.shape[1])])
        return be, np.sqrt(np.diag(G @ (S.T @ S) @ G)), int(ok.sum()), len(np.unique(q))

    every = np.ones(len(rows), bool)
    be, se, n, pl = fit(every, Z)
    per = be[0]                                             # points per log-odd
    half = np.random.default_rng(1).permutation(pid.max() + 1)[pid] % 2 == 0
    sl = []
    for tr in (half, ~half):
        c = fit(tr, Z)[0][1:1 + len(F)]
        ck, cm = c.copy(), np.zeros(len(F))
        ck[-1], cm[-1] = 0, c[-1]
        e, s, _, _ = fit(~tr, np.column_stack([Z[:, 0], Z[:, 1:] @ ck, Z[:, 1:] @ cm]))
        sl.append((e[1], s[1], e[2], s[2]))
    kit_s, mast_s = min(1, np.mean([x[0] for x in sl])), min(1, np.mean([x[2] for x in sl]))
    print(f"{n} rounds, {pl} players, {100 * per:.1f} points per log-odd. On the other half of the players: kit slope", [f"{x[0]:.2f} +-{x[1]:.2f}" for x in sl], "mastery", [f"{x[2]:.2f} +-{x[3]:.2f}" for x in sl])
    c = {}
    for j, f in enumerate(F, 1):
        s = mast_s if f == "mast" else kit_s
        c[f] = round(float(be[j] / per * s), 4)
        print(f"  {f:6s} {100 * be[j]:6.2f} +-{100 * se[j]:.2f} points, used {100 * per * c[f]:.2f}")
    C = np.array([c[f] for f in F])
    # what the average person who brings this brawler has, since the draft model already counts that
    av = {}
    for j, nm in enumerate(names):
        m = b == j
        if m.sum() >= 150:
            av[nm] = [round(float((Z[m, 1:-1] @ C[:-1]).mean()), 4), round(float(Z[m, -1].mean()), 2)]
    pick, has = {}, []
    for nm, o in D["one"].items():
        nm = up.get(nm)
        if not nm:
            continue
        if min(o["bf"]) > .03 * o["n"]:
            has.append(nm)
        r = {}
        for w in "sg":
            v = sorted(o[w].items(), key=lambda x: -x[1])
            if sum(x[1] for x in v) >= 30:
                r[w] = [v[0][0].title().replace("'S", "'s").replace("'T", "'t"), round(v[0][1] / sum(x[1] for x in v), 2)]
        r["gear"] = [x.title() for x, k in sorted(o["gear"].items(), key=lambda x: -x[1]) if k > .08 * o["n"]][:4]
        pick[nm] = r
    out = {"v": 1, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n": n, "pl": pl, "c": c,
           "raw": {f: [round(100 * float(be[j]), 1), round(100 * float(se[j]), 1)] for j, f in enumerate(F, 1)}, "slope": [round(float(kit_s), 2), round(float(mast_s), 2)],
           "av": av, "has": sorted(has), "pick": pick}
    save_json("kit.json", out)
    print(len(has), "brawlers have Buffies:", ", ".join(sorted(has)))


if __name__ == "__main__":
    main()
