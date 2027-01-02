#!/usr/bin/env python3
"""party_scrape.py - does queueing with the same teammate win more in Ranked? (.github/workflows/party-scrape.yml, by hand).

The battle log doesn't say who queued together, but a teammate who is there again in the next match is a premade or a Play Again.
Writes party_big.json: {player (hashed): {"e": score, "g": [[time, type, map, brawler, my rank, won, mates (hashed), mates' ranks, enemy ranks, star player 1 me / 2 mate / 0 enemy, seconds], ...]}} oldest first.
"""
import argparse
import random
import time
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from brawl_collect import Fatal, get, load_key
from kit_scrape import RANKED
from store import gid, load_store, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    key, t0, rng = load_key(), time.time(), random.Random()
    rank, seen = {}, {}
    for g in load_store("peer_ranked.json").values():
        for t in g.get("as") or []:
            if g["t"] > seen.get(t, ""):
                seen[t], rank[t] = g["t"], max(g.get("wt", [0]) + g.get("lt", [0]))
    tags = sorted(rank, key=lambda t: (-min(rank[t], 18), rng.random()))
    D, st = {}, Counter()

    def one(tag):
        return (tag, None) if time.time() - t0 > a.minutes * 60 else (tag, get(f"/players/{urllib.parse.quote(tag)}/battlelog", key) or {})
    try:
        with ThreadPoolExecutor(a.workers) as ex:
            for tag, log in ex.map(one, tags):
                if log is None:
                    st["not reached"] += 1
                    continue
                st["read"] += 1
                G = []
                for it in log.get("items", []):
                    bt, ev = it.get("battle", {}), it.get("event", {})
                    T = bt.get("teams") or []
                    mine = next((s for s in T if any(q.get("tag") == tag for q in s)), None)
                    if (bt.get("type") or "") not in RANKED or bt.get("result") not in ("victory", "defeat") or len(T) != 2 or mine is None:
                        continue
                    foe, me = T[0] if T[1] is mine else T[1], next(q for q in mine if q.get("tag") == tag)
                    mates, sp = [q for q in mine if q is not me], (bt.get("starPlayer") or {}).get("tag")
                    rk = lambda s: [(q.get("brawler") or {}).get("trophies") or 0 for q in s]
                    G.append([it.get("battleTime", "")[:15], bt["type"], ev.get("map") or "", (me.get("brawler") or {}).get("name", ""), rk([me])[0], int(bt["result"] == "victory"),
                              [gid(q.get("tag") or "") for q in mates], rk(mates), rk(foe), 1 if sp == tag else 2 if any(q.get("tag") == sp for q in mates) else 0, bt.get("duration") or 0])
                if len(G) >= 4:
                    D[gid(tag)] = {"g": G[::-1]}
                if st["read"] % 4000 == 0:
                    print(int(time.time() - t0), "s", dict(st), len(D), flush=True)
    except Fatal as e:
        print("Stopped:", e)
    save_json("party_big.json", D)
    print("Done", dict(st), len(D), "players", sum(len(p["g"]) for p in D.values()), "rounds")


if __name__ == "__main__":
    main()
