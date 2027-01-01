#!/usr/bin/env python3
"""seq_scrape.py - whole battle logs of Duels players, every mode in order (.github/workflows/seq-scrape.yml, by hand).

duels_big.json only holds Duels, so it can't say whether a loss in another mode also brings bots in Duels (or the other way round). Needs no second call: bots are
recognised by their trophies (Duels: all three within 20% of the other side's best brawler; 3v3: see ladder lesson 32).
Writes seq_big.json: {player (hashed): [[time, type, mode, map, won 1/0/-1, place, my trophies, team trophies, enemy trophies, my powers, seconds, trophy change], ...]} oldest first.
"""
import argparse
import heapq
import json
import random
import time
import urllib.parse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from brawl_collect import Fatal, get, load_key
from store import gid, load_store, save_json


def brs(q):
    return q.get("brawlers") or ([q["brawler"]] if isinstance(q.get("brawler"), dict) else [])


def read(tag, log):
    out, met = [], []
    for it in log.get("items", []):
        bt, ev = it.get("battle", {}), it.get("event", {})
        t, res = it.get("battleTime", "")[:15], {"victory": 1, "defeat": 0}.get(bt.get("result"), -1)
        md, T = str(bt.get("mode") or ev.get("mode") or ""), bt.get("teams") or [[q] for q in bt.get("players") or []]
        mine = next((s for s in T if any(q.get("tag") == tag for q in s)), None)
        if mine is None:
            continue
        me = next(q for q in mine if q.get("tag") == tag)
        foe = [q for s in T if s is not mine for q in s] if len(T) == 2 else []
        tr = lambda L: [b.get("trophies") if isinstance(b.get("trophies"), int) else -1 for q in L for b in brs(q)]
        ch = bt.get("trophyChange")
        if md == "duels":
            ch = sum(b.get("trophyChange") or 0 for b in brs(me))
            met += [(q.get("tag"), t) for q in foe]
        out.append([t, bt.get("type") or "", md, ev.get("map") or "", res, bt.get("rank") or 0, tr([me]), tr(mine), tr(foe), [b.get("power") or 0 for b in brs(me)], bt.get("duration") or 0, ch])
    return out[::-1], met


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=18)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    key, t0, rng, heap, known = load_key(), time.time(), random.Random(), [], set()

    def push(tag, when):
        if tag and tag not in known:
            known.add(tag)
            heapq.heappush(heap, (-int(when[:8] + when[9:11] or 0), rng.random(), tag))
    for fn in ("peer_ladder.json", "collected_trophy.json"):
        for g in load_store(fn).values():
            if g.get("m") == "duels":
                for t in g.get("as") or []:
                    push(t, g["t"])
    S, st, live = {}, Counter(), set()
    print("Seeds", len(heap), flush=True)
    try:
        with ThreadPoolExecutor(a.workers) as ex:
            while (heap or live) and time.time() - t0 < a.minutes * 60:
                while heap and len(live) < 2 * a.workers:
                    tag = heapq.heappop(heap)[2]
                    f = ex.submit(get, f"/players/{urllib.parse.quote(tag)}/battlelog", key)
                    f.tag = tag
                    live.add(f)
                done, live = wait(live, return_when=FIRST_COMPLETED)
                for f in done:
                    st["read"] += 1
                    log = f.result()
                    if not log:
                        st["nothing"] += 1
                        continue
                    o, met = read(f.tag, log)
                    for m, t in met:
                        push(m, t)
                    if sum(x[2] == "duels" for x in o) >= 2:
                        S[gid(f.tag)] = o
                    if st["read"] % 4000 == 0:
                        print(int(time.time() - t0), "s", dict(st), len(S), flush=True)
            for f in live:
                f.cancel()
    except Fatal as e:
        print("Stopped:", e)
    save_json("seq_big.json", S)
    print("Done", dict(st), len(S), "players", Counter(x[1] + " " + x[2] for p in S.values() for x in p).most_common(25))


if __name__ == "__main__":
    main()
