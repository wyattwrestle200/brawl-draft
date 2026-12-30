#!/usr/bin/env python3
"""kit_scrape.py - what is each upgrade worth? (.github/workflows/kit-scrape.yml, run by hand; read by kit_model.py)

Two calls a player: the battle log (up to 25 games, on several brawlers) and the account (which gadgets, star powers, hypercharge, gears and
Buffies each of those brawlers has). The same person playing one brawler with a full kit and another without is the comparison that counts.

Writes kit_big.json: {"p": {player: {"a": [trophies, 3v3 wins, level, Ranked rating, best ever], "k": {brawler: [power, gadgets, star powers, hypercharge, gears, buffies as bits g1 s2 h4, trophies, best trophies]},
                                     "g": [[time, "R" Ranked / "L" ladder, mode, map, brawler, power, brawler trophies or rank, won, teammates, enemies, enemy trophies, enemy powers, team trophies]]}},
                      "one": {brawler: {"s"/"g": {name: how many own only this one}, "gear": {name: count}, "n": owners at Power 11, "full": [2 gadgets, 2 star powers, hyper, 2+ gears], "bf": [g, s, h]}}}
Players are hashed. Names and tags are never saved.
"""
import argparse
import json
import os
import random
import re
import time
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from brawl_collect import Fatal, get, load_key
from store import gid, load_store, save_json

OUT = "kit_big.json"
MODES = {"gemGrab", "brawlBall", "heist", "bounty", "hotZone", "knockout", "wipeout", "siege"}
RANKED = ("soloRanked", "teamRanked")


def names(v):
    return [re.sub(r"\s*\(.*", "", str(x.get("name") if isinstance(x, dict) else x)).upper() for x in (v or [])]


def bits(b):
    v = b.get("buffies") or b.get("buffie") or {}
    if isinstance(v, dict):
        return (1 if v.get("gadget") else 0) + (2 if v.get("starPower") else 0) + (4 if v.get("hyperCharge") else 0)
    s = " ".join(str(x).lower() for x in v)
    return ("gadget" in s) + 2 * ("star" in s) + 4 * ("hyper" in s)


def kit(b):
    return [b.get("power") or 0, len(b.get("gadgets") or []), len(b.get("starPowers") or []), int(bool(b.get("hyperCharges"))), len(b.get("gears") or []), bits(b), b.get("trophies") or 0, b.get("highestTrophies") or 0]


def games(tag, log, keep):
    out = []
    for it in log.get("items", []):
        bt, ev = it.get("battle", {}), it.get("event", {})
        ty, t = bt.get("type") or "", it.get("battleTime", "")
        if t < keep or bt.get("result") not in ("victory", "defeat") or not (ty in RANKED or ty.lower() == "ranked"):
            continue
        md, T = ev.get("mode") or bt.get("mode") or "", bt.get("teams") or []
        mine = next((s for s in T if any(q.get("tag") == tag for q in s)), None)
        if len(T) != 2 or not mine or len(mine) != 3 or len(T[0]) != len(T[1]) or not all(isinstance(q.get("brawler"), dict) for s in T for q in s):
            continue
        me = next(q for q in mine if q.get("tag") == tag)["brawler"]
        foe = T[0] if T[1] is mine else T[1]
        nm = lambda s: [q["brawler"].get("name", "") for q in s]
        tr = lambda s: [q["brawler"].get("trophies") or 0 for q in s]
        out.append([t[:15], "R" if ty in RANKED else "L", md, ev.get("map") or "", me.get("name", ""), me.get("power") or 0, me.get("trophies") or 0, int(bt["result"] == "victory"),
                    nm([q for q in mine if q.get("tag") != tag]), nm(foe), tr(foe), [q["brawler"].get("power") or 0 for q in foe], tr(mine)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--days", type=int, default=21)
    a = ap.parse_args()
    key, t0, rng = load_key(), time.time(), random.Random()
    D = json.load(open(OUT)) if os.path.exists(OUT) else {"p": {}, "one": {}}
    keep = (datetime.now(timezone.utc) - timedelta(days=a.days)).strftime("%Y%m%dT%H%M%S")
    P = {h: p for h, p in D["p"].items() if p["g"] and max(g[0] for g in p["g"]) >= keep}
    ONE, st = D["one"], Counter()
    # Half from Ranked (nobody picks opponents by brawler trophies there), half from the ladder
    R, L = set(), set()
    for g in load_store("peer_ranked.json").values():
        R |= set(g.get("as") or [])
    for g in load_store("peer_ladder.json").values():
        L |= set(g.get("as") or [])
    pools = [[t for t in sorted(s) if gid(t) not in P] for s in (R, L - R)]
    for s in pools:
        rng.shuffle(s)
    tags = [t for pr in zip(*pools) for t in pr] + pools[0][len(pools[1]):] + pools[1][len(pools[0]):]
    print(f"Holding {len(P)} players. To read: {len(pools[0])} from Ranked, {len(pools[1])} from the ladder.", flush=True)

    def one(tag):
        if time.time() - t0 > a.minutes * 60:
            return tag, None, None, True
        u = f"/players/{urllib.parse.quote(tag)}"
        log = get(u + "/battlelog", key)
        gs = games(tag, log, keep) if log else []
        return tag, gs, get(u, key) if len(gs) >= 4 else None, False

    try:
        with ThreadPoolExecutor(a.workers) as ex:
            for i, (tag, gs, pr, late) in enumerate(ex.map(one, tags), 1):
                if late:
                    st["not reached"] += 1
                    continue
                st["read"] += 1
                if st["read"] % 3000 == 0:
                    print(st["read"], int(time.time() - t0), "s", len(P), "kept", flush=True)
                if not gs or not pr or not pr.get("brawlers"):
                    st["too few games" if gs is not None else "failed"] += 1
                    continue
                B = {b.get("name", ""): b for b in pr["brawlers"]}
                P[gid(tag)] = {"a": [pr.get("trophies"), pr.get("3vs3Victories"), pr.get("expLevel"), pr.get("rankedElo"), pr.get("highestAllTimeRankedElo")],
                               "k": {n: kit(B[n]) for n in {g[4] for g in gs} if n in B}, "g": gs}
                for n, b in B.items():
                    if (b.get("power") or 0) < 11:
                        continue
                    o = ONE.setdefault(n, {"s": {}, "g": {}, "gear": {}, "n": 0, "full": [0, 0, 0, 0], "bf": [0, 0, 0]})
                    k = kit(b)
                    o["n"] += 1
                    for j, v in enumerate((k[1] >= 2, k[2] >= 2, k[3], k[4] >= 2)):
                        o["full"][j] += int(bool(v))
                    for j in range(3):
                        o["bf"][j] += (k[5] >> j) & 1
                    for f, w in (("starPowers", "s"), ("gadgets", "g")):
                        v = names(b.get(f))
                        if len(v) == 1:
                            o[w][v[0]] = o[w].get(v[0], 0) + 1
                    for v in names(b.get("gears")):
                        o["gear"][v] = o["gear"].get(v, 0) + 1
    except Fatal as e:
        print("Stopped:", e)
    save_json(OUT, {"p": P, "one": ONE})
    n = Counter(g[1] for p in P.values() for g in p["g"])
    print("Done.", dict(st), len(P), "players,", dict(n), "games,", int(time.time() - t0), "s")
    K = [p["k"][g[4]] for p in P.values() for g in p["g"] if g[1] == "R" and g[4] in p["k"]]
    print("Ranked games by star powers", Counter(k[2] for k in K), "gadgets", Counter(k[1] for k in K), "hyper", Counter(k[3] for k in K), "gears", Counter(k[4] for k in K), "buffies", Counter(k[5] for k in K))


if __name__ == "__main__":
    main()
