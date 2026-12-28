#!/usr/bin/env python3
"""cheat_scrape.py - who went silent, and when? (.github/workflows/cheat-scrape.yml, by hand)

Reads the battle log and profile of players already in the collected games. A suspended account can't play, so a ban wave shows up as a
burst of active players whose last game falls on the same day. Nothing here names or accuses anyone: tags are hashed, and going silent
is only a hint (people also just stop playing). Output goes to a short-lived workflow artifact, not to the repo.

cheat.json: {"at": time, "p": {hashed tag: {"s": groups, "l": [[time, type, mode, map, result, me brawler, power, trophies/rank, star player,
             seconds, mates, enemies, enemy trophies/ranks]], "f": profile numbers} or 0 when the account is missing}}
"""
import argparse
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from brawl_collect import API, CTX, get, load_key
from store import gid, load_store, save_json

CUT = "20261221"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=24000)
    ap.add_argument("--minutes", type=float, default=35)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--who", default="before", help="before: seen before the Dec 21 wave first; high: highest Ranked lobbies first, seen after it")
    a = ap.parse_args()
    key, t0 = load_key(), time.time()
    groups, rank = {}, {}
    for fn, c in (("collected.json", "R"), ("collected_trophy.json", "T"), ("peer_ranked.json", "P"), ("peer_ladder.json", "L")):
        for g in load_store(fn).values():
            for t in g.get("as") or []:
                groups.setdefault(t, set()).add(c + ("0" if g["t"][:8] < CUT else "1"))
                if c == "P":
                    rank[t] = max(rank.get(t, 0), max([x or 0 for x in (g.get("wt") or []) + (g.get("lt") or [])] or [0]))
    top = [t for t, s in groups.items() if s & {"R0", "R1", "T0"}]
    before = [t for t, s in groups.items() if "P0" in s and not s & {"R0", "R1", "T0"}]
    rest = [t for t, s in groups.items() if "P1" in s and not s & {"P0", "R0", "R1", "T0"}]
    random.seed(4)
    random.shuffle(before)
    random.shuffle(rest)
    if a.who == "high":
        rest.sort(key=lambda t: -rank.get(t, 0))
        top, before = [], []
    todo = (top + before + rest)[:a.players]
    print(f"{len(groups)} players: {len(top)} top, {len(before)} ordinary seen before {CUT}, {len(rest)} only after. Reading {len(todo)}.", flush=True)

    def one(tag):
        if time.time() - t0 > a.minutes * 60:
            return tag, None, None
        u = f"/players/{urllib.parse.quote(tag)}"
        try:
            req = urllib.request.Request(f"{API}{u}/battlelog", headers={"Authorization": "Bearer " + key})
            with urllib.request.urlopen(req, timeout=25, context=CTX) as f:
                log = json.load(f)
        except urllib.error.HTTPError as e:
            log = False if e.code == 404 else get(u + "/battlelog", key)
        except Exception:
            log = get(u + "/battlelog", key)
        return tag, log, get(u, key) if log else None

    P, miss = {}, 0
    with ThreadPoolExecutor(a.workers) as ex:
        for n, (tag, log, pr) in enumerate(ex.map(one, todo), 1):
            if n % 2000 == 0:
                print(n, len(P), "missing", miss, int(time.time() - t0), "s", flush=True)
            if log is None:
                continue
            if log is False:
                P[gid(tag)] = 0
                miss += 1
                continue
            rows = []
            for it in log.get("items", []):
                bt, ev = it.get("battle", {}), it.get("event", {})
                T = bt.get("teams") or [[q] for q in bt.get("players") or []]
                mine = next((s for s in T if any(q.get("tag") == tag for q in s)), None)
                if not mine:
                    rows.append([it.get("battleTime", "")])
                    continue
                me = next(q for q in mine if q.get("tag") == tag)
                b = me.get("brawler") or (me.get("brawlers") or [{}])[0]
                nm = lambda s: [(q.get("brawler") or {}).get("name", "") for q in s]
                en = [q for s in T if s is not mine for q in s]
                rows.append([it.get("battleTime", ""), bt.get("type"), ev.get("mode") or bt.get("mode"), ev.get("map"),
                             {"victory": "W", "defeat": "L", "draw": "D"}.get(bt.get("result")) or bt.get("rank"), b.get("name"), b.get("power"), b.get("trophies"),
                             int((bt.get("starPlayer") or {}).get("tag") == tag) if bt.get("starPlayer") else None, bt.get("duration"),
                             nm([q for q in mine if q is not me]), nm(en), [(q.get("brawler") or {}).get("trophies") for q in en]])
            f = None
            if pr:
                bs = pr.get("brawlers") or []
                f = {"tr": pr.get("trophies"), "hi": pr.get("highestTrophies"), "xp": pr.get("expLevel"), "w3": pr.get("3vs3Victories"), "solo": pr.get("soloVictories"),
                     "p11": sum(x.get("power") == 11 for x in bs), "n": len(bs), "p3": sum((x.get("trophies") or 0) >= 3000 for x in bs),
                     "rk": {k: v for k, v in pr.items() if "anked" in k and isinstance(v, (int, str))},
                     "top": sorted(((x.get("trophies") or 0, x.get("name")) for x in bs), reverse=True)[:6]}
            P[gid(tag)] = {"s": sorted(groups[tag]), "l": rows, "f": f}
    save_json("cheat.json", {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "p": P})
    print(f"Done: {len(P)} players, {miss} missing, {int(time.time() - t0)} s")


if __name__ == "__main__":
    main()
