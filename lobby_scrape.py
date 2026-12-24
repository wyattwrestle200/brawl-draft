#!/usr/bin/env python3
"""lobby_scrape.py - who do you really face at the same trophies? (.github/workflows/lobby-scrape.yml, run by hand)

Takes random trophy-ladder games out of ordinary players' battle logs and looks up the full account of everybody in them, so
lobbies can be compared by how strong the PEOPLE are, not by the trophies on their brawlers. Games that look like bot games
(enemy trophies bunched up at your team's average, see lesson 32) are skipped before spending lookups on them.

Writes lobby_big.json: {"g": {game: {e mode, map, t, me, r W/L or place, tc, d, T teams (sampled player's first), n looked up}},
                        "p": {player: [trophies, highest, 3v3 wins, solo wins, duo wins, level, brawlers at power 11, brawlers at 1000+,
                                          Ranked rating now, best ever]}}
(players hashed; a bot or an account that no longer loads is stored as 0)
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
OUT = os.path.join(HERE, "lobby_big.json")
EDGE = (500, 750, 1000, 1250, 1500, 1750, 2000)
CORE = {"gemGrab", "brawlBall", "heist", "bounty", "hotZone", "knockout"}


def band(x):
    return sum(x >= e for e in EDGE)


def mins(a, b):
    f = lambda x: datetime.strptime(x[:15], "%Y%m%dT%H%M%S")
    return round((f(b) - f(a)).total_seconds() / 60)


def botlike(T, O):
    f = lambda s: [q["brawler"].get("trophies") or 0 for q in s]
    T, O = f(T), f(O)
    if len(T) < 2 or sum(T) / len(T) >= 2000:
        return False
    return (max(T) - min(T)) / (max(T) + 50) <= .25 and .85 <= (sum(T) / len(T) + 20) / (sum(O) / len(O) + 20) <= 1.2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=20000)
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--days", type=int, default=14)
    a = ap.parse_args()
    key, t0, rng = load_key(), time.time(), random.Random()
    D = json.load(open(OUT)) if os.path.exists(OUT) else {"g": {}, "p": {}}
    G, seen = D["g"], D["p"]                # seen: accounts looked up
    keep = (datetime.now(timezone.utc) - timedelta(days=a.days)).strftime("%Y%m%dT%H%M%S")
    G = {k: g for k, g in G.items() if g["t"] >= keep}
    print(f"Holding {len(G)} games, {len(seen)} accounts.", flush=True)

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

    me = os.path.join(HERE, "brawl_export.json")
    MINE = json.load(open(me))["player"]["tag"] if os.path.exists(me) else None      # his own games are always looked up
    if MINE:
        seeds.appendleft(MINE)
    done, todo = set(), deque()         # raw tags looked up this run; (tag, game it came from)
    cand, have, st = defaultdict(list), Counter(), Counter()
    for g in G.values():
        have[(g["e"], g["b"])] += 1

    def one(job):
        """job = (tag, None): read the battle log. job = (tag, game): look up the account."""
        path = f"/players/{urllib.parse.quote(job[0])}" + ("/battlelog" if job[1] is None else "")
        try:
            req = urllib.request.Request(API + path, headers={"Authorization": "Bearer " + key})
            with urllib.request.urlopen(req, timeout=25, context=CTX) as f:
                return job, json.load(f)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return job, False
        except Exception:
            pass
        return job, get(path, key)

    def sides(bt):
        T = bt.get("teams") or [[q] for q in bt.get("players") or []]
        return T if len(T) >= 2 and all(q.get("tag") and isinstance(q.get("brawler"), dict) for s in T for q in s) else None

    def take(job, log):
        tag, src = job
        h = gid(tag)
        st["calls"] += 1
        if log is None:
            st["failed"] += 1
            return
        if src is not None:
            if log is False or (log.get("trophies") or 0) < 300:
                seen[h] = 0
                st["bot or gone"] += 1
                return
            if not st["accounts"]:
                print("Account fields:", sorted(k for k, v in log.items() if not isinstance(v, (list, dict))), flush=True)
            B = log.get("brawlers") or []
            seen[h] = [log.get("trophies"), log.get("highestTrophies"), log.get("3vs3Victories"), log.get("soloVictories"), log.get("duoVictories"),
                       log.get("expLevel"), sum((b.get("power") or 0) >= 11 for b in B), sum((b.get("trophies") or 0) >= 1000 for b in B),
                       log.get("rankedElo"), log.get("highestAllTimeRankedElo")]
            st["accounts"] += 1
            return
        if log is False:
            return
        st["logs"] += 1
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
            if tr < 400 or (len(T) == 2 and botlike(T[1] if mine is T[0] else T[0], mine)):
                continue
            k = gid(t + "|" + ",".join(sorted(q["tag"] for s in T for q in s)))
            if k in G:
                continue
            e = ev.get("mode") or bt.get("mode") or ""
            pack = lambda s: [[gid(q["tag"]), q["brawler"].get("name", ""), q["brawler"].get("trophies"), q["brawler"].get("power")] for q in s]
            rec = {"e": e, "map": ev.get("map", ""), "t": t, "b": band(tr), "me": h, "r": res, "tc": bt.get("trophyChange"),
                   "d": bt.get("duration"),
                   # up to five ladder games before this one, newest last: result, same brawler or not, minutes earlier
                   "pre": [[r[6], int(r[5]["brawler"].get("name") == me["brawler"].get("name")), mins(r[0], t)] for r in rows[max(0, i - 5):i]],
                   "T": [pack(mine)] + [pack(s) for s in T if s is not mine]}
            c = cand[(e, rec["b"])]
            row = (k, rec, [tag] + [q["tag"] for q in mine if q["tag"] != tag], [q["tag"] for s in T if s is not mine for q in s])
            if tag == MINE:
                want.append(((e, rec["b"]), row))
            elif len(c) < 400:
                c.append(row)
            else:
                c[rng.randrange(400)] = row

    used, want = Counter(), []

    def add(cell, row):
        k, rec, ours, theirs = row
        have[cell] += 1
        if len(ours) + len(theirs) > 6:             # big lobbies: enough people to judge both sides
            ours, theirs = ours[:1] + rng.sample(ours[1:], min(1, len(ours) - 1)), rng.sample(theirs, 4)
        rec["n"] = [gid(t) for t in ours + theirs]
        G[k] = rec
        for t in ours + theirs:
            if t not in asked and gid(t) not in seen:
                asked.add(t)
                todo.append((t, k))

    asked = set()

    def refill():
        """Next game to look up: the thinnest mode-and-range first (the six main modes get twice the share)."""
        while want:
            add(*want.pop())
            return True
        for cell in sorted((c for c in cand if cand[c]), key=lambda c: have[c] / (2 if c[0] in CORE else 1)):
            while cand[cell]:
                row = cand[cell].pop(rng.randrange(len(cand[cell])))
                if row[0] in G or used[row[1]["me"]] >= 4:
                    continue
                used[row[1]["me"]] += 1
                add(cell, row)
                return True
        return False

    def nxt():
        """One battle log for every nine calls or so once there is a stock of games to choose from."""
        if seeds and (st["logs"] < 1500 or (st["calls"] % 9 == 0 and st["logs"] < 12000)):
            t = seeds.popleft()
            if t not in done:
                done.add(t)
                return t, None
        while not todo and refill():
            pass
        return todo.popleft() if todo else (seeds.popleft(), None) if seeds else None

    live, mark = set(), t0
    try:
        with ThreadPoolExecutor(a.workers) as ex:
            while True:
                go = time.time() - t0 < a.minutes * 60 and st["calls"] < a.players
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
    save_json(OUT, {"g": G, "p": seen})
    full = [g for g in G.values() if all(x in seen for x in g["n"])]
    print("Done.", dict(st), len(G), "games,", len(full), "with everyone looked up,", sum(all(seen[x] for x in g["n"]) for g in full), "of those without bots")
    print("; ".join(f"{c[0]} {n}" for c, n in Counter((g["e"],) for g in full).most_common()))


if __name__ == "__main__":
    main()
