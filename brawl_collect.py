#!/usr/bin/env python3
"""
brawl_collect.py v3 - build a big high-rank dataset for the Draft Helper.

Pulls the top players from the global leaderboard AND many country leaderboards,
reads each player's recent battles, keeps only competitive Ranked 3v3 games,
and merges them into collected.json (runs add up, duplicates are skipped).
Then writes brawl_meta.json for the Draft Helper: win rates per brawler,
per map, head-to-head records, and teammate pairs.
v3 also keeps top players' trophy-ladder games (3v3, 5v5 and showdown
placements) for the Push tab, and saves the current event rotation.

Uses bs_key.txt (or the BS_API_KEY environment variable) next to this script.

Run:                python3 brawl_collect.py
Quick run (global only):   python3 brawl_collect.py --quick
Only count recent games:   python3 brawl_collect.py --days 7
Pick countries:            python3 brawl_collect.py --countries US,BR,MX
"""
import argparse
import json
import os
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

API = os.environ.get("BS_API_BASE", "https://api.brawlstars.com/v1").rstrip("/")
HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(HERE, "collected.json")
TSTORE = os.path.join(HERE, "collected_trophy.json")
OUT = os.path.join(HERE, "brawl_meta.json")
MODES = {"gemGrab", "brawlBall", "heist", "bounty", "hotZone", "knockout"}
COUNTRIES = ["US", "BR", "MX", "CA", "AR", "CL", "CO", "PE", "GB", "FR", "DE", "ES", "IT", "PL",
             "NL", "BE", "PT", "TR", "RU", "UA", "SA", "AE", "EG", "MA", "IN", "ID", "PH", "MY",
             "TH", "VN", "KR", "JP", "AU"]
try:
    CTX = ssl.create_default_context()
except Exception:
    CTX = None
lock = threading.Lock()


def load_key():
    key = os.environ.get("BS_API_KEY", "").strip()
    path = os.path.join(HERE, "bs_key.txt")
    if not key and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            key = f.read().strip()
    if not key:
        key = input("Paste your Brawl Stars API key: ").strip()
        if key and input("Save it to bs_key.txt? (y/n): ").strip().lower().startswith("y"):
            with open(path, "w", encoding="utf-8") as f:
                f.write(key)
    if not key:
        sys.exit("No API key given.")
    return key


class Fatal(Exception):
    pass


def get(path, key):
    req = urllib.request.Request(API + path, headers={"Authorization": "Bearer " + key})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=25, context=CTX) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            if e.code == 403:
                raise Fatal("HTTP 403: key refused. Your IP probably changed. Check api.ipify.org "
                            "and add that IP to your key at developer.brawlstars.com.")
            return None  # 404 etc: skip this player or country
        except urllib.error.URLError as e:
            if "CERTIFICATE_VERIFY_FAILED" in str(e.reason):
                raise Fatal("SSL certificates are missing for this Python. On a Mac: open Finder > "
                            "Applications > Python 3.x and double-click 'Install Certificates.command'.")
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return None


def is_competitive(t):
    t = (t or "").lower()
    return "ranked" in t and t != "ranked"  # plain "ranked" is the trophy ladder


def parse_time(s):
    try:
        return datetime.strptime(s, "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=timezone.utc)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="global top 200 only")
    ap.add_argument("--countries", default=",".join(COUNTRIES))
    ap.add_argument("--days", type=int, default=21, help="only count games from the last N days in the summary")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--boards-only", action="store_true", help="just record which leaderboard each player is on")
    a = ap.parse_args()
    key = load_key()

    store = {}
    if os.path.exists(STORE):
        with open(STORE, encoding="utf-8") as f:
            store = json.load(f)
    before = len(store)
    tstore = {}
    if os.path.exists(TSTORE):
        with open(TSTORE, encoding="utf-8") as f:
            tstore = json.load(f)
    tbefore = len(tstore)

    boards = ["global"] + ([] if a.quick else [c.strip().upper() for c in a.countries.split(",") if c.strip()])
    print(f"Reading {len(boards)} leaderboard(s)...")
    tags = {}
    try:
        for b in boards:
            d = get(f"/rankings/{urllib.parse.quote(b)}/players?limit=200", key)
            for p in (d or {}).get("items", []):
                tags[p["tag"]] = b
    except Fatal as e:
        sys.exit(str(e))
    # Remember each player's country board (lets us look at one region, e.g. NA, on its own)
    bpath = os.path.join(HERE, "boards.json")
    try:
        with open(bpath, encoding="utf-8") as f:
            B = json.load(f)
    except (OSError, ValueError):
        B = {}
    B.update({t: b for t, b in tags.items() if b != "global"})
    with open(bpath, "w", encoding="utf-8") as f:
        json.dump(B, f, separators=(",", ":"))
    if a.boards_only:
        print(f"Saved boards for {len(B)} players")
        return
    print(f"{len(tags)} unique top players. Pulling battle logs with {a.workers} workers...")

    types, added, tadded, done = Counter(), 0, 0, 0
    t0 = time.time()

    def trophy_game(tag, it, bt, ev, mode):
        # trophy-ladder games: team modes (3v3/5v5) and showdown placements
        nonlocal tadded
        mp = ev.get("map", "")
        if not mp or not mode:
            return
        if "showdown" in mode.lower():
            rank = bt.get("rank")
            groups = bt.get("players") or bt.get("teams")
            if not rank or not groups:
                return
            me = None
            for g in groups:
                for q in (g if isinstance(g, list) else [g]):
                    if q.get("tag") == tag:
                        me = q
            if not me:
                return
            bid = "sd|" + it.get("battleTime", "") + "|" + tag
            if bid in tstore:
                return
            with lock:
                tstore[bid] = {"m": mode, "map": mp, "t": it.get("battleTime", ""), "sd": 1,
                               "b": me.get("brawler", {}).get("name", ""), "bt": me.get("brawler", {}).get("trophies"),
                               "top": 1 if rank <= len(groups) / 2 else 0}
                tadded += 1
            return
        teams = bt.get("teams")
        if not teams and mode.lower() == "duels" and len(bt.get("players") or []) == 2:
            # Duels: two players, three brawlers each. Treat each player's three brawlers as a "team".
            teams = [[dict(q, brawler=b) for b in (q.get("brawlers") or [])] for q in bt["players"]]
            if any(len(t) != 3 for t in teams):
                return
        if not teams or len(teams) != 2 or bt.get("result") not in ("victory", "defeat"):
            return
        ptags = sorted(q.get("tag", "") for t in teams for q in t)
        bid = it.get("battleTime", "") + "|" + ",".join(ptags)
        mine = next((t for t in teams if any(q.get("tag") == tag for q in t)), None)
        if mine is None:
            return
        if bid in tstore:
            g0 = tstore[bid]
            if "aw" in g0 and tag not in g0.get("as", []):
                with lock:
                    g0.setdefault("as", []).append(tag)
                    g0["aw" if bt["result"] == "victory" else "al"] += 1
            return
        other = teams[1] if mine is teams[0] else teams[0]
        win, lose = (mine, other) if bt["result"] == "victory" else (other, mine)
        with lock:
            tstore[bid] = {"m": mode, "map": mp, "t": it.get("battleTime", ""),
                           "w": [q.get("brawler", {}).get("name", "") for q in win],
                           "l": [q.get("brawler", {}).get("name", "") for q in lose],
                           # each player's trophies on the brawler they used: lets the helper compare like with like
                           "wt": [q.get("brawler", {}).get("trophies") for q in win],
                           "lt": [q.get("brawler", {}).get("trophies") for q in lose],
                           "wp": [q.get("brawler", {}).get("power") for q in win],
                           "lp": [q.get("brawler", {}).get("power") for q in lose],
                           # which side the sampled top player was on (they win more than average, which biases stats)
                           "aw": 1 if mine is win else 0, "al": 0 if mine is win else 1, "as": [tag],
                           # the sampled player's own trophy change and their trophies on that brawler before the game:
                           # together they give the real gain/loss table at every trophy level
                           # (not for Duels: three brawlers per side, so one change can't be tied to one brawler)
                           "ch": None if mode.lower() == "duels" else bt.get("trophyChange"),
                           "ct": None if mode.lower() == "duels" else next((q.get("brawler", {}).get("trophies") for q in mine if q.get("tag") == tag), None),
                           "cw": 1 if mine is win else 0}
            tadded += 1

    def one(tag):
        return tag, get(f"/players/{urllib.parse.quote(tag)}/battlelog", key)

    try:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(one, t) for t in tags]
            for fu in as_completed(futs):
                tag, log = fu.result()
                done += 1
                if done % 200 == 0:
                    el = time.time() - t0
                    print(f"  {done}/{len(tags)} players, {added} new Ranked games, "
                          f"about {int(el / done * (len(tags) - done))}s left")
                if not log:
                    continue
                for it in log.get("items", []):
                    bt, ev = it.get("battle", {}), it.get("event", {})
                    mode = bt.get("mode") or ev.get("mode")
                    if (bt.get("type") or "").lower() == "ranked":
                        types["trophy ladder"] += 1
                        trophy_game(tag, it, bt, ev, mode)
                        continue
                    teams = bt.get("teams")
                    if mode not in MODES or not teams or len(teams) != 2:
                        continue
                    types[bt.get("type", "")] += 1
                    if not is_competitive(bt.get("type")) or bt.get("result") not in ("victory", "defeat"):
                        continue
                    ptags = sorted(q.get("tag", "") for t in teams for q in t)
                    bid = it.get("battleTime", "") + "|" + ",".join(ptags)
                    mine = next((t for t in teams if any(q.get("tag") == tag for q in t)), None)
                    if mine is None:
                        continue
                    if bid in store:
                        # same game seen from another sampled player: count them on their side too
                        g0 = store[bid]
                        if "aw" in g0 and tag not in g0.get("as", []):
                            with lock:
                                g0.setdefault("as", []).append(tag)
                                g0["aw" if bt["result"] == "victory" else "al"] += 1
                        continue
                    other = teams[1] if mine is teams[0] else teams[0]
                    win, lose = (mine, other) if bt["result"] == "victory" else (other, mine)
                    with lock:
                        store[bid] = {
                            "m": mode, "map": ev.get("map", ""), "t": it.get("battleTime", ""),
                            "w": [q.get("brawler", {}).get("name", "") for q in win],
                            "l": [q.get("brawler", {}).get("name", "") for q in lose],
                            "aw": 1 if bt["result"] == "victory" else 0, "al": 0 if bt["result"] == "victory" else 1,
                            "as": [tag],
                        }
                        added += 1
    except Fatal as e:
        print(str(e))
    except KeyboardInterrupt:
        print("\nStopped early. Saving what was collected...")

    keep = datetime.now(timezone.utc) - timedelta(days=int(os.environ.get("BS_KEEP_DAYS", "40")))
    store = {k: g for k, g in store.items() if (parse_time(g.get("t", "")) or keep) >= keep}
    tstore = {k: g for k, g in tstore.items() if (parse_time(g.get("t", "")) or keep) >= keep}
    with open(STORE, "w", encoding="utf-8") as f:
        json.dump(store, f)
    with open(TSTORE, "w", encoding="utf-8") as f:
        json.dump(tstore, f)
    events = []
    try:
        rot = get("/events/rotation", key) or []
        for e in rot:
            ev = e.get("event", {})
            events.append({"start": e.get("startTime", ""), "end": e.get("endTime", ""),
                           "mode": ev.get("mode", ""), "map": ev.get("map", "")})
    except Fatal as e:
        print(str(e))

    cutoff = datetime.now(timezone.utc) - timedelta(days=a.days)
    games = [g for g in store.values() if (parse_time(g.get("t", "")) or cutoff) >= cutoff]

    allb = defaultdict(lambda: [0, 0])
    maps = defaultdict(lambda: {"mode": "", "b": defaultdict(lambda: [0, 0]), "n": 0})
    h2h = defaultdict(lambda: [0, 0])   # "a|b" (a<b): [games, a's wins]
    syn = defaultdict(lambda: [0, 0])   # "a|b" (a<b) as teammates: [games, wins]
    for g in games:
        M = maps[g["map"]]
        M["mode"], M["n"] = g["m"], M["n"] + 1
        for side, res in ((g["w"], 1), (g["l"], 0)):
            for b in side:
                allb[b][0] += 1; allb[b][1] += res
                M["b"][b][0] += 1; M["b"][b][1] += res
            for i, x in enumerate(side):
                for y in side[i + 1:]:
                    if x != y:
                        k = x + "|" + y if x < y else y + "|" + x
                        syn[k][0] += 1; syn[k][1] += res
        for x in g["w"]:
            for y in g["l"]:
                if x == y:
                    continue
                k = x + "|" + y if x < y else y + "|" + x
                h2h[k][0] += 1
                h2h[k][1] += 1 if x < y else 0
    tmaps = defaultdict(lambda: {"mode": "", "sd": 0, "n": 0, "b": defaultdict(lambda: [0, 0])})
    tn = 0
    for g in tstore.values():
        if (parse_time(g.get("t", "")) or cutoff) < cutoff:
            continue
        tn += 1
        T = tmaps[g["m"] + "|" + g["map"]]
        T["mode"], T["n"] = g["m"], T["n"] + 1
        if g.get("sd"):
            T["sd"] = 1
            T["b"][g["b"]][0] += 1
            T["b"][g["b"]][1] += g["top"]
            continue
        for side, res in ((g["w"], 1), (g["l"], 0)):
            for b in side:
                T["b"][b][0] += 1
                T["b"][b][1] += res
    out = {
        "source": "brawl_collect.py",
        "version": 3,
        "events": events,
        "trophy": {"games": tn, "maps": {k: v for k, v in tmaps.items() if v["n"] >= 10}},
        "exportedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "days": a.days,
        "battles": len(games),
        "all": allb,
        "maps": {k: {"mode": v["mode"], "n": v["n"], "b": v["b"]} for k, v in maps.items()},
        "h2h": {k: v for k, v in h2h.items() if v[0] >= 3},
        "syn": {k: v for k, v in syn.items() if v[0] >= 3},
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))

    per_map = sorted(((v["n"], k) for k, v in out["maps"].items()), reverse=True)
    print(f"\nBattle types seen in 3v3 modes: {dict(types)}")
    print(f"Added {added} new Ranked games. Dataset holds {len(store)} total "
          f"({len(store) - before} new this run); {len(games)} from the last {a.days} days go into the summary.")
    if per_map:
        print(f"Games per map: most {per_map[0][0]} ({per_map[0][1]}), fewest {per_map[-1][0]} ({per_map[-1][1]}).")
    print(f"Trophy-ladder games: {tadded} new, {len(tstore)} total ({tn} in the summary, {len(out['trophy']['maps'])} maps). "
          f"Event rotation: {len(events)} events.")
    print(f"Saved {OUT} - import it in the Draft Helper under My brawlers > Import from game.")


if __name__ == "__main__":
    main()
