#!/usr/bin/env python3
"""bot_model.py - turns ladder_big.json (ladder_scrape.py) into bots.json: the chance that the next ladder game is against bots.

Found Dec 23 on 12,112 games: bots come as a whole enemy team, real players beat them ~94% of the time, and what decides it is
trophies and how many games in a row you just lost (two in a row: ~50% up to 2000 trophies).

Usage: python3 bot_model.py [in.json] [out.json]
"""
import json
import math
import sys
from collections import defaultdict

from store import save_json

EDGE = [0, 250, 1000, 2000]          # trophy columns
AWAY = 720                           # minutes: the first game after a break this long is more often bots (31% vs 13%, Dec 23)


def games(D):
    seen, gone = D["read"], D["gone"]
    for g in D["g"].values():
        T = g["T"]
        if len(T) != 2 or len(T[0]) != len(T[1]) or len(T[0]) not in (2, 3) or not all(x in seen or x in gone for x in g["n"]):
            continue
        me = next(q for q in T[0] if q[0] == g["me"])
        if not g["pre"]:
            continue
        s = 0
        for p in reversed(g["pre"]):
            if p[0] != "L":
                break
            s += 1
        yield {"bot": all(q[0] in gone for q in T[1]), "tr": me[2], "s": min(s, 4), "e": g["e"], "me": g["me"],
               "w": {"W": 1, "L": 0}.get(g["r"]), "gap": g["pre"][-1][2] if len(g["pre"][-1]) > 2 else None}


def col(t):
    return sum(t >= e for e in EDGE) - 1


def fit(R):
    """Share of bot games by trophies and losses in a row, small cells leaning on the whole row's pattern."""
    base = sum(r["bot"] for r in R) / len(R)
    row = defaultdict(lambda: [0, 0])
    cell = defaultdict(lambda: [0, 0])
    for r in R:
        for v in (row[col(r["tr"])], cell[(col(r["tr"]), r["s"])]):
            v[0] += 1
            v[1] += r["bot"]
    q = []
    for c in range(len(EDGE)):
        b = (row[c][1] + 20 * base) / (row[c][0] + 20)
        q.append([round((cell[(c, s)][1] + 15 * b) / (cell[(c, s)][0] + 15), 4) for s in range(5)])
    return q, [[cell[(c, s)][0] for s in range(5)] for c in range(len(EDGE))]


def loss(q, R):
    return -sum(math.log(q[col(r["tr"])][r["s"]] if r["bot"] else 1 - q[col(r["tr"])][r["s"]]) for r in R) / len(R)


def main():
    src, out = (sys.argv + [None] * 3)[1] or "ladder_big.json", (sys.argv + [None] * 3)[2] or "bots.json"
    with open(src, encoding="utf-8") as f:
        D = json.load(f)
    R = list(games(D))
    if len(R) < 5000:
        sys.exit(f"Only {len(R)} games: not enough.")
    # Held-out players: does knowing trophies and the losing run beat knowing trophies alone?
    a = b = n = 0
    for k in range(5):
        te = [r for r in R if int(r["me"], 16) % 5 == k]
        tr = [r for r in R if int(r["me"], 16) % 5 != k]
        q, _ = fit(tr)
        flat = [[sum(r["bot"] for r in tr if col(r["tr"]) == c) / max(1, sum(col(r["tr"]) == c for r in tr))] * 5 for c in range(len(EDGE))]
        a, b, n = a + loss(q, te) * len(te), b + loss(flat, te) * len(te), n + len(te)
    print(f"{n} games. Log loss on unseen players: {a / n:.4f} with the losing run, {b / n:.4f} on trophies alone")
    q, cnt = fit(R)
    for c, e in enumerate(EDGE):
        print(e, q[c], cnt[c])
    gaps = [(0, 15), (15, 60), (60, 240), (240, 720), (720, 9e9)]
    for lab, f in (("after 2 losses", lambda r: r["s"] == 2), ("after a win", lambda r: r["s"] == 0)):
        for lo, hi in gaps:
            x = [r for r in R if f(r) and 250 <= r["tr"] < 2000 and r["gap"] is not None and lo <= r["gap"] < hi]
            print(lab, f"{lo}-{hi} min since", len(x), round(sum(r["bot"] for r in x) / max(1, len(x)), 3))
    wb = [r["w"] for r in R if r["bot"] and r["w"] is not None]
    wr = [r["w"] for r in R if not r["bot"] and r["w"] is not None]
    # First game after a long break, when the last one was won: how many times likelier than right after a win?
    far, near = ([r["bot"] for r in R if r["s"] == 0 and 250 <= r["tr"] < 2000 and r["gap"] is not None and f(r["gap"])]
                 for f in (lambda x: x >= AWAY, lambda x: x < 15))
    rest = max(1, (sum(far) + 100 * sum(near) / len(near)) / (len(far) + 100) / (sum(near) / len(near))) if far and near else 1
    ok = a < b - .005 * n
    save_json(out, {"v": 1, "ok": ok, "edge": EDGE, "q": q, "cnt": cnt, "n": len(R), "rest": round(rest, 2), "away": AWAY, "wb": round(sum(wb) / len(wb), 3),
                    "wr": round(sum(wr) / len(wr), 3), "at": max(g["t"] for g in D["g"].values())})
    print("Win rate against bots", sum(wb) / len(wb), "real", sum(wr) / len(wr), "ok", ok)


if __name__ == "__main__":
    main()
