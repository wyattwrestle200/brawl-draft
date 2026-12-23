#!/usr/bin/env python3
"""duels_scrape.py - a big pull of Duels games (.github/workflows/duels-scrape.yml: once a day, or by hand).

Snowball: read a Duels player's battle log, then read the logs of everyone they just met in Duels. Someone met in Duels
a minute ago has a log full of Duels, so nearly every call pays off. Unlike the regular collectors this keeps both
players (hashed tags) and the power level of every brawler, so player skill can be fitted on both sides.

Writes duels_big.json: {game id: {map, t, w/l names, wt/lt trophies, wp/lp power, wo/lo player, s: sides whose log was read}}
"""
import argparse
import heapq
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone

from brawl_collect import API, CTX, Fatal, get, load_key
from store import gid, load_store, prune, save_json

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "duels_big.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=20000)
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    key, t0 = load_key(), time.time()
    G = load_store(OUT)
    old = len(G)
    heap, known, rng = [], set(), random.Random()
    WHO = os.path.join(HERE, "duels_who.json")      # hashed players: which had a log, which don't exist
    who = json.load(open(WHO)) if os.path.exists(WHO) else {"read": {}, "gone": {}}
    read, gone = who["read"], who["gone"]

    def push(tag, when):
        """Newest Duel first (their log still holds it), shuffled within the hour."""
        if tag and tag not in known:
            known.add(tag)
            heapq.heappush(heap, (-int(when[:8] + when[9:11] or 0), rng.random(), tag))

    for fn in ("peer_ladder.json", "collected_trophy.json"):
        for g in load_store(os.path.join(HERE, fn)).values():
            if g.get("m") == "duels":
                for t in g.get("as") or []:
                    push(t, g["t"])
    print(f"Seeds: {len(heap)} Duels players. Holding {old} games.", flush=True)
    st = {"read": 0, "empty": 0, "none": 0, "gone": 0, "duels": 0, "new": 0}
    shown = [False]

    def one(tag):
        """Battle log, or False when the API says this player doesn't exist (404): that is what bots look like."""
        path = f"/players/{urllib.parse.quote(tag)}/battlelog"
        try:
            req = urllib.request.Request(API + path, headers={"Authorization": "Bearer " + key})
            with urllib.request.urlopen(req, timeout=25, context=CTX) as f:
                return tag, json.load(f)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return tag, False
        except Exception:
            pass
        return tag, get(path, key)

    def take(tag, log):
        st["read"] += 1
        if not log:
            st["gone" if log is False else "none"] += 1
            if log is False:
                gone[gid(tag)] = 1
            return
        read[gid(tag)] = 1
        n = 0
        for it in log.get("items", []):
            bt, ev = it.get("battle", {}), it.get("event", {})
            P = bt.get("players") or []
            if str(bt.get("mode") or ev.get("mode", "")).lower() != "duels" or len(P) != 2:
                continue
            if bt.get("result") not in ("victory", "defeat") or any(len(q.get("brawlers") or []) != 3 for q in P):
                continue
            me = next((i for i, q in enumerate(P) if q.get("tag") == tag), None)
            if me is None:
                continue
            if not shown[0]:
                shown[0] = True
                print("Fields:", sorted(bt), sorted(P[0]), sorted(P[0]["brawlers"][0]), flush=True)
            n += 1
            t = it.get("battleTime", "")
            wi = me if bt["result"] == "victory" else 1 - me
            k = gid(t + "|" + ",".join(sorted(q.get("tag", "") for q in P for _ in range(3))))   # same id as the other files
            side = "w" if wi == me else "l"
            push(P[1 - me].get("tag"), t)
            g = G.get(k)
            if g and "wc" in g:
                if side not in g["s"]:
                    g["s"] += side
                continue
            st["new"] += 1
            r = {"map": ev.get("map", ""), "t": t, "s": side if not g or side in g["s"] else g["s"] + side,
                 "d": bt.get("duration"), "ty": bt.get("type")}
            for c, i in (("w", wi), ("l", 1 - wi)):
                B = P[i]["brawlers"]
                r[c] = [b.get("name", "") for b in B]
                r[c + "t"] = [b.get("trophies") for b in B]
                r[c + "p"] = [b.get("power") for b in B]
                r[c + "o"] = gid(P[i].get("tag", ""))
                r[c + "c"] = [b.get("trophyChange") for b in B]
            G[k] = r
        st["duels"] += n
        st["empty"] += n == 0

    end, live, last = t0 + a.minutes * 60, set(), time.time()
    try:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            while (heap or live) and st["read"] < a.players and time.time() < end:
                while heap and len(live) < a.workers * 2:
                    live.add(ex.submit(one, heapq.heappop(heap)[2]))
                done, live = wait(live, return_when=FIRST_COMPLETED)
                for f in done:
                    take(*f.result())
                if time.time() - last > 60:
                    last = time.time()
                    print(f"{int(last - t0)}s {st} waiting {len(heap)}", flush=True)
                    if st["none"] > 0.5 * st["read"] and st["read"] > 500:
                        print("Too many calls refused; stopping early.")
                        break
            for f in live:
                f.cancel()
    except Fatal as e:
        print(str(e))
    G = prune(G, 21, 60000)
    if len(G) > 500000:      # GitHub refuses files over 100 MB; 145,000 games are 10 MB packed
        G = dict(sorted(G.items(), key=lambda kv: kv[1]["t"])[-500000:])
    alive = {g[c] for g in G.values() for c in ("wo", "lo")}
    for d in (read, gone):
        for k in [k for k in d if k not in alive]:
            del d[k]
    save_json(OUT, G)
    save_json(WHO, who)
    print(json.dumps({"duels_scrape": st, "games": len(G), "was": old, "players": len({g[c] for g in G.values() for c in ("wo", "lo")}),
                      "both_logs_read": sum(len(g["s"]) == 2 for g in G.values()), "seconds": int(time.time() - t0)}))


if __name__ == "__main__":
    sys.exit(main())
