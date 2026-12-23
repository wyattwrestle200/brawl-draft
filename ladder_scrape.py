#!/usr/bin/env python3
"""ladder_scrape.py - how many ladder opponents are bots? (.github/workflows/ladder-scrape.yml)

Takes random trophy-ladder games out of real players' battle logs and looks up everybody else in them. An account the API
says doesn't exist (404) is what a bot looks like (found in Duels on Dec 23). Games are picked so that every mode and
trophy range gets a similar number, not in proportion to how often they're played.

A player found through a game is never tested again with that same game: it is known to hold a real player, so counting it
would make bots look rarer than they are.

Writes ladder_big.json: {"g": {game: {e mode, map, t, me, r W/L or place, tc, d, pre earlier results, T teams, n looked up}},
                         "read": {player: 1}, "gone": {player: 1}}   (players hashed, sampled player's team first)
"""
import argparse
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone

from brawl_collect import API, CTX, Fatal, get, load_key
from store import gid, load_store, save_json

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ladder_big.json")
EDGE = (250, 500, 750, 1000, 1250, 1500, 2000)
CORE = {"gemGrab", "brawlBall", "heist", "bounty", "hotZone", "knockout"}


def band(x):
    return sum(x >= e for e in EDGE)


def mins(a, b):
    f = lambda x: datetime.strptime(x[:15], "%Y%m%dT%H%M%S")
    return round((f(b) - f(a)).total_seconds() / 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=20000)
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--days", type=int, default=14)
    a = ap.parse_args()
    key, t0, rng = load_key(), time.time(), random.Random()
    D = json.load(open(OUT)) if os.path.exists(OUT) else {"g": {}, "read": {}, "gone": {}}
    G, seen, gone = D["g"], D["read"], D["gone"]
    keep = (datetime.now(timezone.utc) - timedelta(days=a.days)).strftime("%Y%m%dT%H%M%S")
    G = {k: g for k, g in G.items() if g["t"] >= keep}
    print(f"Holding {len(G)} games, {len(seen)} real players, {len(gone)} missing accounts.", flush=True)

    # Seeds: ordinary players from the regular collection
    seeds = set()
    p = os.path.join(HERE, "peer_pool.json")
    if os.path.exists(p):
        seeds |= set(json.load(open(p)))
    for g in load_store(os.path.join(HERE, "peer_ladder.json")).values():
        seeds |= set(g.get("as") or [])
    seeds = [t for t in seeds if gid(t) not in seen]
    rng.shuffle(seeds)
    seeds = deque(seeds)
    print(f"Seeds: {len(seeds)}", flush=True)

    done, todo = set(), deque()         # raw tags looked up this run; (tag, game it came from)
    cand, have, st = defaultdict(list), Counter(), Counter()
    for g in G.values():
        have[(g["e"], g["b"])] += 1

    def one(job):
        tag = job[0]
        try:
            req = urllib.request.Request(f"{API}/players/{urllib.parse.quote(tag)}/battlelog",
                                         headers={"Authorization": "Bearer " + key})
            with urllib.request.urlopen(req, timeout=25, context=CTX) as f:
                return job, json.load(f)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return job, False
        except Exception:
            pass
        return job, get(f"/players/{urllib.parse.quote(tag)}/battlelog", key)

    def sides(bt):
        T = bt.get("teams") or [[q] for q in bt.get("players") or []]
        return T if len(T) >= 2 and all(q.get("tag") and isinstance(q.get("brawler"), dict) for s in T for q in s) else None

    def take(job, log):
        tag, src = job
        h = gid(tag)
        st["looked up"] += 1
        if log is False:
            gone[h] = 1
            st["missing"] += 1
            return
        if log is None:
            st["failed"] += 1
            return
        seen[h] = 1
        rows = []
        for it in log.get("items", []):
            bt, ev = it.get("battle", {}), it.get("event", {})
            if (bt.get("type") or "").lower() != "ranked":      # plain "ranked" is the trophy ladder
                continue
            T = sides(bt)
            mine = T and next((s for s in T if any(q["tag"] == tag for q in s)), None)
            if not mine:
                continue
            me = next(q for q in mine if q["tag"] == tag)
            res = {"victory": "W", "defeat": "L", "draw": "D"}.get(bt.get("result")) or bt.get("rank")
            rows.append((it.get("battleTime", ""), bt, ev, T, mine, me, res))
        rows.sort(key=lambda r: r[0])
        for i, (t, bt, ev, T, mine, me, res) in enumerate(rows):
            tr = me["brawler"].get("trophies")
            if res is None or not isinstance(tr, int) or t < keep:
                continue
            k = gid(t + "|" + ",".join(sorted(q["tag"] for s in T for q in s)))
            if k == src or k in G:
                continue
            e = ev.get("mode") or bt.get("mode") or ""
            pack = lambda s: [[gid(q["tag"]), q["brawler"].get("name", ""), q["brawler"].get("trophies"), q["brawler"].get("power")] for q in s]
            rec = {"e": e, "map": ev.get("map", ""), "t": t, "b": band(tr), "me": h, "r": res, "tc": bt.get("trophyChange"),
                   "d": bt.get("duration"),
                   # up to five ladder games before this one, newest last: result, same brawler or not, minutes earlier
                   "pre": [[r[6], int(r[5]["brawler"].get("name") == me["brawler"].get("name")), mins(r[0], t)] for r in rows[max(0, i - 5):i]],
                   "T": [pack(mine)] + [pack(s) for s in T if s is not mine]}
            c = cand[(e, rec["b"])]
            row = (k, rec, [q["tag"] for s in T for q in s if q["tag"] != tag])
            if len(c) < 400:
                c.append(row)
            else:
                c[rng.randrange(400)] = row

    used = Counter()

    def refill():
        """Next game to look up: the thinnest mode-and-range first (the six main modes get three times the share)."""
        for cell in sorted((c for c in cand if cand[c]), key=lambda c: have[c] / (3 if c[0] in CORE else 1)):
            while cand[cell]:
                k, rec, others = cand[cell].pop(rng.randrange(len(cand[cell])))
                if k in G or used[rec["me"]] >= 3:
                    continue
                used[rec["me"]] += 1
                have[cell] += 1
                if len(others) > 5:
                    others = rng.sample(others, 5)
                rec["n"] = [gid(t) for t in others]
                G[k] = rec
                for t in others:
                    if t not in done and gid(t) not in seen and gid(t) not in gone:
                        todo.append((t, k))
                return True
        return False

    def nxt():
        while True:
            if st["looked up"] + len(live) >= 1500 or not seeds:
                while not todo and refill():
                    pass
                job = todo.popleft() if todo else (seeds.popleft(), None) if seeds else None
            else:
                job = (seeds.popleft(), None)
            if job is None:
                return None
            if job[0] in done:
                continue
            done.add(job[0])
            return job

    live, mark = set(), t0
    try:
        with ThreadPoolExecutor(a.workers) as ex:
            while True:
                go = time.time() - t0 < a.minutes * 60 and st["looked up"] < a.players
                while go and len(live) < a.workers * 2 and (j := nxt()):
                    live.add(ex.submit(one, j))
                if not live:
                    break
                ok, live = wait(live, return_when=FIRST_COMPLETED)
                for f in ok:
                    take(*f.result())
                if time.time() - mark > 60:
                    mark = time.time()
                    print(f"{(mark - t0) / 60:.0f} min: {dict(st)}, {len(G)} games", flush=True)
    except Fatal as e:
        print("Stopped:", e)
    save_json(OUT, {"g": G, "read": seen, "gone": gone})
    print("Done.", dict(st), len(G), "games", flush=True)
    for c in sorted(have):
        print(c, have[c], end="; ")
    full = [g for g in G.values() if all(x in seen or x in gone for x in g["n"])]
    print(f"\n{len(full)} games with everyone looked up. Missing by range:")
    for b in range(8):
        x = [q in gone for g in full if g["b"] == b for q in g["n"]]
        print(b, len(x), f"{sum(x) / max(1, len(x)):.3f}")


if __name__ == "__main__":
    main()
