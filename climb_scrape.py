#!/usr/bin/env python3
"""climb_scrape.py - follows Legendary and Masters players for a few hours (.github/workflows/climb-scrape.yml, by hand).

Answers two questions the saved games can't: how many Rank Score points each result is worth at each rank (score read before and after, with the
matches in between from the battle log), and who gets from Legendary III to Masters. Players read by the kit scrape on Dec 30 are read again, so their climb since then shows.
Writes climb_big.json: {player (hashed): {"s": [[unix time, score, best this season, best ever], ...], "g": [[time, map, brawler, my rank, won, mates' ranks, enemy ranks, mates, enemies], ...]}}
"""
import argparse
import json
import random
import time
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from brawl_collect import Fatal, get, load_key
from kit_scrape import RANKED
from store import gid, load_store, save_json


def rounds(tag, log):
    out = []
    for it in (log or {}).get("items", []):
        bt, ev = it.get("battle", {}), it.get("event", {})
        T = bt.get("teams") or []
        mine = next((s for s in T if any(q.get("tag") == tag for q in s)), None)
        if (bt.get("type") or "") not in RANKED or bt.get("result") not in ("victory", "defeat") or len(T) != 2 or mine is None:
            continue
        foe = T[0] if T[1] is mine else T[1]
        me = next(q for q in mine if q.get("tag") == tag)
        mates = [q for q in mine if q is not me]
        nm, rk = (lambda s: [(q.get("brawler") or {}).get("name", "") for q in s]), (lambda s: [(q.get("brawler") or {}).get("trophies") or 0 for q in s])
        out.append([it.get("battleTime", "")[:15], ev.get("map") or "", nm([me])[0], rk([me])[0], int(bt["result"] == "victory"), rk(mates), rk(foe), nm(mates), nm(foe)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=3)
    ap.add_argument("--every", type=float, default=25, help="minutes between two readings of the same player")
    ap.add_argument("--players", type=int, default=7000)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    key, t0, rng = load_key(), time.time(), random.Random(1)
    try:
        old = {h: p["a"][3] or 0 for h, p in json.load(open("kit_big.json"))["p"].items()}
    except OSError:
        old = {}
    rank, seen = {}, {}
    for g in load_store("peer_ranked.json").values():
        r = max(g.get("wt", [0]) + g.get("lt", [0]))
        for t in g.get("as") or []:
            if g["t"] > seen.get(t, ""):
                seen[t], rank[t] = g["t"], r
    for g in load_store("peer_ladder.json").values():
        for t in g.get("as") or []:
            rank.setdefault(t, 0)
    first = [t for t in rank if old.get(gid(t), 0) >= 6750]              # the December 30 group: everyone at Legendary II or higher then
    rest = sorted((t for t in rank if rank[t] >= 18 and old.get(gid(t), 0) < 6750), key=lambda t: (-rank[t], rng.random()))
    rest += [t for t in sorted(rank, key=lambda t: rng.random()) if rank[t] == 17 and old.get(gid(t), 0) < 6750]
    tags = (first + rest)[:a.players]
    print("From December 30:", len(first), " others:", len(tags) - len(first), flush=True)
    D, st, live = {}, Counter(), set(tags)

    def one(tag):
        u = f"/players/{urllib.parse.quote(tag)}"
        pr = get(u, key)
        now = int(time.time())
        return tag, now, pr, rounds(tag, get(u + "/battlelog", key)) if pr else []
    try:
        n = 0
        while time.time() - t0 < a.hours * 3600:
            t1, n = time.time(), n + 1
            with ThreadPoolExecutor(a.workers) as ex:
                for tag, now, pr, gs in ex.map(one, [t for t in tags if t in live]):
                    if not pr or pr.get("rankedElo") is None:
                        st["nothing"] += 1
                        live.discard(tag)
                        continue
                    p = D.setdefault(gid(tag), {"s": [], "g": [], "d": old.get(gid(tag), 0), "a": [pr.get("trophies"), pr.get("3vs3Victories"), pr.get("expLevel")]})
                    x = [now, pr["rankedElo"], pr.get("highestSeasonRankedElo"), pr.get("highestAllTimeRankedElo")]
                    if not p["s"] or p["s"][-1][1:] != x[1:]:
                        p["s"].append(x)
                    else:
                        p["same"] = now
                    have = {g[0] for g in p["g"]}
                    p["g"] += [g for g in gs if g[0] not in have]
            mv = sum(len(p["s"]) > 1 for p in D.values())
            print(f"pass {n}: {int(time.time() - t1)} s, {len(D)} players, {mv} moved", dict(st), flush=True)
            save_json("climb_big.json", D)
            if n == 2:       # only people who played in the last day are worth following
                day = time.strftime("%Y%m%dT%H%M%S", time.gmtime(time.time() - 86400))
                live = {t for t in live if any(g[0] > day for g in D.get(gid(t), {"g": []})["g"])}
                print("Following", len(live), flush=True)
            time.sleep(max(0, a.every * 60 - (time.time() - t1)))
    except Fatal as e:
        print("Stopped:", e)
    save_json("climb_big.json", D)
    print("Done", len(D), "players", sum(len(p["g"]) for p in D.values()), "rounds")


if __name__ == "__main__":
    main()
