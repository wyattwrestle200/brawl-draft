#!/usr/bin/env python3
"""Players like you, not pros.

Every other dataset here comes from top players' battle logs, and top players win most of their games (CLAUDE.md
lesson 1). This collector samples ordinary players instead, starting from the people in Wyatt's own lobbies and
spreading out through their lobbies ("snowball" sampling). Nobody is chosen for winning, so the sampled players win
about half their games and the numbers need almost no correction.

It keeps two stores, apart from the top-player data:
  peer_ranked.json  Ranked games, with every player's rank (brawler "trophies" in a Ranked battle is the rank, 1-22)
  peer_ladder.json  trophy-ladder games, with every brawler's trophies
and peer_pool.json, the players it knows about (rank, when last read).

Each run reads up to --players battle logs: Legendary players first (ranks 16-18, the meta Wyatt plays in), then
players whose rank isn't known yet, so the pool keeps finding more of them.
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

from brawl_collect import Fatal, get, is_competitive, load_key

HERE = os.path.dirname(os.path.abspath(__file__))
POOL, RANKED, LADDER = (os.path.join(HERE, f) for f in ("peer_pool.json", "peer_ranked.json", "peer_ladder.json"))
LEGEND = range(16, 19)  # Legendary I-III
NEAR = range(14, 21)  # worth reading to find more Legendary players (Mythic II to Masters II)


def load(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=250)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--days", type=int, default=21)
    a = ap.parse_args()
    key = load_key()
    now = datetime.now(timezone.utc)
    nows = now.strftime("%Y%m%dT%H%M%S")
    pool, R, L = load(POOL, {}), load(RANKED, {}), load(LADDER, {})

    # Seeds: Wyatt himself (his lobbies are Legendary-level by definition)
    me = (load(os.path.join(HERE, "brawl_export.json"), {}).get("player") or {}).get("tag")
    if me:
        pool.setdefault(me, {"r": None, "last": ""})
        pool[me]["last"] = ""  # always re-read him: his newest lobbies are the best seeds

    def score(t, p):
        r = p.get("r")
        if p.get("last", "") > (now - timedelta(hours=3)).strftime("%Y%m%dT%H%M%S"):
            return None  # read recently; its log won't have much new
        if t == me:
            return 0
        if r in LEGEND:
            return 1
        if r in (15, 19):
            return 2  # right next to Legendary: their lobbies are full of Legendary players
        if r in NEAR:
            return 3
        if r is None:
            return 4
        if r == 0:
            return 5  # read before, plays no Ranked: still a source of ladder games
        return None

    def one(t):
        return t, get(f"/players/{urllib.parse.quote(t)}/battlelog", key)

    def read(pick):
      nr = nl = 0
      try:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for fu in as_completed([ex.submit(one, t) for t in pick]):
                tag, log = fu.result()
                pool[tag]["last"] = nows
                for it in (log or {}).get("items", []):
                    bt, ev = it.get("battle", {}), it.get("event", {})
                    teams = bt.get("teams")
                    duel = False
                    if not teams and str(bt.get("mode") or ev.get("mode", "")).lower() == "duels" \
                            and len(bt.get("players") or []) == 2:
                        # Duels: one player a side with three brawlers, kept in the order they play them
                        teams = [[dict(q, brawler=b) for b in (q.get("brawlers") or [])] for q in bt["players"]]
                        duel = True
                        if any(len(t) != 3 for t in teams):
                            continue
                    if not teams or len(teams) != 2 or bt.get("result") not in ("victory", "defeat"):
                        continue
                    mine = next((s for s in teams if any(q.get("tag") == tag for q in s)), None)
                    if mine is None:
                        continue
                    other = teams[1] if mine is teams[0] else teams[0]
                    win, lose = (mine, other) if bt["result"] == "victory" else (other, mine)
                    ty = (bt.get("type") or "").lower()
                    t = it.get("battleTime", "")
                    gid = t + "|" + ",".join(sorted(q.get("tag", "") for s in teams for q in s))
                    nm = lambda s: [q.get("brawler", {}).get("name", "") for q in s]
                    tr = lambda s: [q.get("brawler", {}).get("trophies") for q in s]
                    rec = {"m": bt.get("mode") or ev.get("mode", ""), "em": ev.get("mode", ""), "map": ev.get("map", ""),
                           "t": t, "w": nm(win), "l": nm(lose), "wt": tr(win), "lt": tr(lose),
                           "as": [tag], "aw": 1 if mine is win else 0, "al": 0 if mine is win else 1,
                           # where the sampled player sits in their team (their own pick is left out of win rates)
                           "ap": next(i for i, q in enumerate(mine) if q.get("tag") == tag)}
                    if is_competitive(ty):
                        store = R
                        # in a Ranked battle, "trophies" is the player's rank: remember everyone's rank
                        for q in win + lose:
                            r = q.get("brawler", {}).get("trophies")
                            if isinstance(r, int) and 1 <= r <= 22 and q.get("tag"):
                                p = pool.setdefault(q["tag"], {"r": None, "last": ""})
                                p["r"] = r
                    elif duel:
                        store = L
                        rec["ap"] = None  # the whole side is the sampled player's own three picks
                        for q in win + lose:
                            if q.get("tag") and q["tag"] not in pool and len(pool) < 60000:
                                pool[q["tag"]] = {"r": None, "last": ""}
                    elif ty == "ranked":
                        store = L
                        for q in win + lose:  # ladder lobbies: new players of unknown rank to explore
                            if q.get("tag") and q["tag"] not in pool and len(pool) < 60000:
                                pool[q["tag"]] = {"r": None, "last": ""}
                    else:
                        continue
                    g0 = store.get(gid)
                    if g0:
                        if tag not in g0["as"]:  # seen from another sampled player: note their side too
                            g0["as"].append(tag)
                            g0["aw" if mine is win else "al"] += 1
                        continue
                    store[gid] = rec
                    if store is R:
                        nr += 1
                    else:
                        nl += 1
      except Fatal as e:
        sys.exit(str(e))
      return nr, nl

    nr = nl = 0
    budget, done = a.players, set()
    # several rounds, so a small pool (the first runs) can grow within one run: each round reads the players the
    # last round found
    for rnd in range(5):
        cand = [(s, random.random(), t) for t, p in pool.items() if t not in done and (s := score(t, p)) is not None]
        cand.sort()
        pick = [t for _, _, t in cand[:budget]]
        if not pick:
            break
        print(f"Round {rnd + 1}. Pool: {len(pool)} players ({sum(1 for p in pool.values() if p.get('r') in LEGEND)} "
              f"Legendary). Reading {len(pick)} battle logs...")
        got = read(pick)
        nr, nl = nr + got[0], nl + got[1]
        done.update(pick)
        budget -= len(pick)
        for t in pick:
            if pool[t].get("r") is None:
                pool[t]["r"] = 0  # read, and no Ranked game showed their rank
        if budget <= 0:
            break


    keep = (now - timedelta(days=a.days)).strftime("%Y%m%dT%H%M%S")
    R = {k: g for k, g in R.items() if g["t"] >= keep}
    L = {k: g for k, g in L.items() if g["t"] >= keep}
    # drop players we have read and who turned out far from Legendary, so the pool stays useful
    pool = {t: p for t, p in pool.items() if p.get("r") in (None, 0) or p["r"] in NEAR or t == me}
    if len(pool) > 60000:  # keep the Legendary-ish ones and the newest finds
        pool = dict(sorted(pool.items(), key=lambda kv: (kv[1].get("r") not in NEAR, kv[1].get("last", "")))[:60000])
    save(POOL, pool)
    save(RANKED, R)
    save(LADDER, L)
    legend = sum(1 for g in R.values() if all(x in LEGEND for x in g["wt"] + g["lt"] if isinstance(x, int)))
    print(f"Peer Ranked games: {nr} new, {len(R)} total ({legend} all-Legendary). "
          f"Peer ladder games: {nl} new, {len(L)} total.")


if __name__ == "__main__":
    main()
