#!/usr/bin/env python3
"""patch_watch.py - notices balance changes from results alone, every run.

Brawl Stars' API says nothing about balance changes, so this looks for their footprint: a brawler that starts beating
(or missing) what the results model expects of it, from one moment on, in thousands of Ranked rounds.

How: score every saved Ranked round with lw.json, so brawler, map, matchups and the sampled player's side are already
accounted for. For each brawler compare "won minus expected" after a moment T with before it, trying T every 3 hours
over the last 6 days. Rounds of one match count as one result (treating them as separate makes noise look like
news), and top-player and Legendary games are compared separately, because the mix of the two changes over time.

Writes patch.json: the changes found (kept 21 days, as long as older games are still in the training window). When a
new one shows up it asks for a retrain, and train_lw.py then gives each changed brawler its own strength from T on.

Tested Dec 22 by planting changes in real games. Two real weeks with no patch: strongest false signal 4.3 (shuffled
games: 3.7 to 4.3). 40 patches of 12 brawlers: all caught, 27 within 6 h, all within 18 h. 40 patches of 2 brawlers: 30 caught within
48 h; the misses were mostly brawlers under 4% of picks.
"""
import json
import math
import os
import re
import sys
from datetime import datetime, timedelta, timezone

import numpy as np

from store import legendary_lobby, load_store, save_json

HERE = os.path.dirname(os.path.abspath(__file__))
MC = {"gemGrab": "GG", "brawlBall": "BB", "heist": "HE", "bounty": "BO", "hotZone": "HZ", "knockout": "KO"}
DAYS = 21
STEP = 3          # hours between the moments tried
LOOK = 6 * 24     # how far back a change can be found, hours
ALARM = 5.0       # one brawler this many standard errors off proves something changed (see CLAUDE.md for the tests)
JOIN = 3.8        # with that proven, others that moved at the same moment need less
MIN_PTS = 0.015   # ignore shifts smaller than this many points of win rate
MIN_POST = 150    # rounds needed since T
FRESH = 72        # hours after a find during which the model retrains every 6 h, as the new games pile up
FMT = "%Y%m%dT%H%M%S"


def table(W, L, p, h, cl, src, K):
    """One row per brawler per match: summed (won - expected), rounds, hour, source. p = chance the winner had."""
    n = len(p)
    b = np.concatenate([W.ravel(), L.ravel()])
    g = np.concatenate([np.repeat(np.arange(n), 3)] * 2)
    r = np.concatenate([np.repeat(1 - p, 3), -np.repeat(1 - p, 3)])
    u, first, inv = np.unique(cl[g] * K + b, return_index=True, return_inverse=True)
    return {"R": np.bincount(inv, r), "C": np.bincount(inv), "B": u % K, "H": h[g[first]], "S": src[g[first]], "K": K}


def shifts(t, T, now, start):
    """Per brawler: change in points at T, its z score, and rounds since T. start = hour its older games begin."""
    K = t["K"]
    num, den, post = np.zeros(K), np.zeros(K), np.zeros(K)
    live = (t["H"] >= start[t["B"]]) & (t["H"] < now)
    for s in np.unique(t["S"]):
        parts = []
        for m in (live & (t["S"] == s) & (t["H"] < T), live & (t["S"] == s) & (t["H"] >= T)):
            c = np.bincount(t["B"][m], t["C"][m], K)
            k = np.maximum(c, 1)
            parts.append((c, np.bincount(t["B"][m], t["R"][m], K) / k, np.bincount(t["B"][m], t["R"][m] ** 2, K) / k ** 2))
        (c0, m0, v0), (c1, m1, v1) = parts
        ok = (c0 >= 200) & (c1 >= MIN_POST / 2)
        w = np.where(ok, 1 / np.where(ok, v0 + v1, 1), 0)
        num += w * (m1 - m0)
        den += w
        post += np.where(ok, c1, 0)
    ok = (den > 0) & (post >= MIN_POST)
    d = np.where(ok, num / np.maximum(den, 1e-12), 0)
    return d, d * np.sqrt(den), post


def find(t, now, start):
    """The clearest moment of change in the last LOOK hours, or None. Returns (T, d, z, post, brawler indexes)."""
    Ts = np.arange(math.floor(now / STEP) * STEP - LOOK, now - 2, STEP)
    best = None
    for T in Ts:
        d, z, post = shifts(t, T, now, start)
        z = np.where(np.abs(d) >= MIN_PTS, z, 0)
        if np.abs(z).max() < JOIN:
            continue
        score = float((np.maximum(0, np.abs(z) - 3) ** 2).sum())
        if best is None or score > best[0]:
            best = (score, T, d, z, post, np.abs(z).max())
    if best is None or best[5] < ALARM:
        return None
    _, T, d, z, post, _ = best
    return T, d, z, post, np.flatnonzero(np.abs(z) >= JOIN)


def expected(G, LW, chg):
    """Chance the actual winner had, by the results model. Rounds older than a brawler's change use its old strength."""
    B, M, D, H, S = (LW[k] for k in "bmdhs")
    a = (LW.get("check") or {}).get("anchor_effect") or 0
    old = {c["n"]: (c["t"], c.get("off") or 0) for c in chg}
    out = np.empty(len(G))
    for i, g in enumerate(G):
        z = a * ((g["aw"] or 0) - (g["al"] or 0))
        w, l, mp, md = g["w"], g["l"], g["map"], g["md"]
        for s, T in ((1, w), (-1, l)):
            for j, n in enumerate(T):
                z += s * (B.get(n, 0) + M.get(n + "|" + mp, 0) + D.get(n + "|" + md, 0))
                if n in old and g["t"] < old[n][0]:
                    z -= s * old[n][1]
                for x in T[j + 1:]:
                    z += s * S.get(n + "|" + x if n < x else x + "|" + n, 0)
        for x in w:
            for y in l:
                if x != y:
                    z += H.get(x + "|" + y, 0) if x < y else -H.get(y + "|" + x, 0)
        out[i] = 1 / (1 + math.exp(-z))
    return out


def clusters(G, h):
    """Rounds of one match share a number: same map and same six brawlers within 20 minutes."""
    cl, last, n = np.zeros(len(G), int), {}, 0
    for i, g in enumerate(G):
        k = (g["map"],) + tuple(sorted((tuple(sorted(g["w"])), tuple(sorted(g["l"])))))
        q = last.get(k)
        if q is not None and h[i] - h[q] < 0.34:
            cl[i] = cl[q]
        else:
            cl[i] = n
            n += 1
        last[k] = i
    return cl


def names():
    page = open(os.path.join(HERE, "tool", "index.html"), encoding="utf-8").read()
    raw = re.search(r'const RAW="([^"]*)"', page).group(1)
    low = {x.split("|")[0].lower(): x.split("|")[0] for x in raw.split(";")}
    return lambda n: low.get(n.lower(), n.title())


def load_ranked(days=DAYS):
    """Ranked rounds from both stores, each counted once, oldest first."""
    nm = names()
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime(FMT)
    G, seen = [], set()
    for fn in ("collected.json", "peer_ranked.json"):
        for k, g in load_store(os.path.join(HERE, fn)).items():
            if k in seen or g.get("m") not in MC or len(g.get("w", [])) != 3 or len(g.get("l", [])) != 3 or g.get("t", "") < since:
                continue
            leg = fn == "peer_ranked.json"
            if leg and not legendary_lobby(g):
                continue
            seen.add(k)
            G.append({"t": g["t"], "md": MC[g["m"]], "map": g.get("map") or "", "w": [nm(x) for x in g["w"]],
                      "l": [nm(x) for x in g["l"]], "aw": g.get("aw"), "al": g.get("al"), "leg": leg})
    G.sort(key=lambda g: g["t"])
    return G


def main():
    path = os.path.join(HERE, "patch.json")
    now = datetime.now(timezone.utc)
    try:
        P = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        P = {}
    keep = (now - timedelta(days=DAYS)).strftime(FMT)
    chg = [c for c in P.get("changes", []) if c["t"] >= keep]
    LW = json.load(open(os.path.join(HERE, "lw.json"), encoding="utf-8"))
    for c in chg:      # what the last training gave this brawler from T on
        c["off"] = (LW.get("chg") or {}).get(c["n"], c.get("off") or 0)
    G = load_ranked()
    t0 = now - timedelta(days=DAYS + 1)
    h = np.array([(datetime.strptime(g["t"][:15], FMT).replace(tzinfo=timezone.utc) - t0).total_seconds() / 3600 for g in G])
    N = sorted({x for g in G for x in g["w"] + g["l"]})
    ix = {n: i for i, n in enumerate(N)}
    W, L = (np.array([[ix[x] for x in g[k]] for g in G]) for k in "wl")
    t = table(W, L, expected(G, LW, chg), h, clusters(G, h), np.array([g["leg"] for g in G]).astype(int), len(N))
    start, hour = np.zeros(len(N)), lambda s: (datetime.strptime(s, FMT).replace(tzinfo=timezone.utc) - t0).total_seconds() / 3600
    for c in chg:
        if c["n"] in ix:
            start[ix[c["n"]]] = hour(c["t"])
    nh = (now - t0).total_seconds() / 3600
    hit, new = find(t, nh, start), []
    if not hit:
        # A patch already proven: brawlers that needed more games to show can join it at the same moment.
        for s in sorted({c["t"] for c in chg if hour(c["t"]) > nh - LOOK}, reverse=True):
            d, z, post = shifts(t, hour(s), nh, start)
            who = [i for i in np.flatnonzero((np.abs(z) >= JOIN) & (np.abs(d) >= MIN_PTS)) if start[i] < hour(s)]
            if who:
                hit = (hour(s), d, z, post, who)
                break
    if hit:
        T, d, z, post, who = hit
        for i in who:
            new.append({"n": N[i], "t": (t0 + timedelta(hours=float(T))).strftime(FMT), "d": round(float(d[i]) * 100, 1),
                        "z": round(float(z[i]), 1), "g": int(post[i]), "found": now.isoformat(timespec="seconds")})
        gone = {c["n"] for c in new}
        chg = [c for c in chg if c["n"] not in gone] + new
    res = {"at": now.isoformat(timespec="seconds"), "rounds": len(G), "since": G[0]["t"] if G else None, "changes": chg,
           "from": P.get("from") or (now - timedelta(hours=LOOK)).strftime(FMT)}   # how far back it has really looked
    save_json(path, res)
    print(json.dumps({"patch_watch": {"rounds": len(G), "new": new, "known": len(chg) - len(new)}}))
    # Tell the workflow whether to train now: at once for a new find (but not twice in 2 h), then every 6 h for 3 days.
    try:
        age = now.timestamp() - float(open(os.path.join(HERE, "last_train.json")).read())
    except (OSError, ValueError):
        age = 1e9
    fresh = any(now - datetime.fromisoformat(c["found"]) < timedelta(hours=FRESH) for c in chg)
    waiting = any(c["n"] not in (LW.get("chg") or {}) for c in chg)
    if (waiting and age > 7200) or (fresh and age > 21600):
        print("RETRAIN")


if __name__ == "__main__":
    sys.exit(main())
