#!/usr/bin/env python3
"""hacker_watch.py - how much cheating is there in Legendary and Masters, day by day? (.github/workflows/hacker-watch.yml, once a day)

Three daily numbers, all from public battle logs. Only totals are saved: no tags, no names, nothing about any single player.
  look   Share of players with the look of the accounts that disappeared in the Dec 20-21 ban wave: account level under 150, and Bea, Pierce, Charlie or
         Amber in 30%+ of their last Ranked rounds. It catches the obvious ones only: 83 of the 659 that disappeared (13%) had it.
         Read the day after they were seen.
  quiet  Share of players seen that day who then didn't play at all for two full days. A ban wave makes it jump. Read three days later.
  dodge  How much more accounts under level 150 win than the draft predicts for each straight-shooting enemy they face. It doesn't depend on which
         brawler cheaters like this month, so it still works if they switch. Noisy: used over seven days.
  qf     Of the players checked for "quiet": how many had those four brawlers in 30%+ of their Ranked rounds, among those who stopped and those who kept playing.
         In the December wave the ones who vanished used them several times as often. On Dec 27 "quiet" doubled over the holidays with nothing else moving, so a
         jump alone is no longer called a ban wave.

hackers.json: {"v": 1, "at": time, "days": {"20261221": {"look": {rank: [players, with the look]}, "quiet": {rank: [players, quiet]},
              "dodge": {"lo"/"hi": 4 x [rounds, won, expected, variance] for 0-3 straight shooters}}}, "view": what the page shows}
"""
import argparse
import json
import math
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from store import load_store, save_json

FOUR = {"BEA", "PIERCE", "CHARLIE", "AMBER"}
# main attack flies in a straight line; written down before looking at any result (Dec 28)
LINE = {"PIPER", "BROCK", "MANDY", "BELLE", "NANI", "ANGELO", "COLT", "RICO", "BYRON", "BO", "PAM", "CHESTER", "SPIKE", "MAISIE", "GUS", "PEARL", "8-BIT", "BEA", "PIERCE",
        "CARL", "JESSIE", "MAX", "STU", "NORI", "JANET", "BONNIE", "GRAY", "R-T", "LOLA", "EVE", "SURGE", "COLETTE", "CLANCY", "HANK"}
RANKED = ("soloRanked", "teamRanked")
MC = {"gemGrab": "GG", "brawlBall": "BB", "heist": "HE", "bounty": "BO", "hotZone": "HZ", "knockout": "KO"}
MIX = {16: .50, 17: .32, 18: .14, 19: .04}  # fixed blend of ranks, so a day with more Masters lobbies doesn't look like more cheating
LOOK_N = {16: 3500, 17: 3000, 18: 2200, 19: 700}
QUIET_N = {16: 2500, 17: 1800, 18: 1200, 19: 500}
KNOWN_WAVES = ["20261220", "20261221"]
MIN_DAY = 1500  # players read before a day counts


def add(d, n):
    return (datetime.strptime(d, "%Y%m%d") + timedelta(days=n)).strftime("%Y%m%d")


def has_look(rounds, level):
    """rounds: the brawlers this player used in the Ranked rounds of their battle log. None = too few to say."""
    if len(rounds) < 8:
        return None
    return bool(level and level < 150 and sum(b in FOUR for b in rounds) >= .3 * len(rounds))


def four_heavy(rounds):
    """Any account level: is this somebody who mostly plays the four? None = too few rounds."""
    return None if len(rounds) < 8 else sum(b in FOUR for b in rounds) >= .3 * len(rounds)


def wave_like(qf):
    """Did the players who stopped use the four clearly more often than the ones who kept playing? qf = {"q": [n, k], "a": [n, k]}"""
    (n, k), (m, j) = qf["q"], qf["a"]
    if n < 60 or m < 500:
        return False
    a, b = (k + .5) / (n + 1), (j + .5) / (m + 1)
    return a > 2 * b and math.log(a / b) > 2.5 * math.sqrt(1 / (k + .5) + 1 / (j + .5))


def is_quiet(days, d, lag=2):
    """days: the day of every game in the battle log. Quiet = nothing in the `lag` days after d."""
    after = [x for x in days if x > d]
    return not after or (min(after) > add(d, lag) and min(days) <= d)


def scorer(lw):
    up = {x.upper(): x for x in lw["b"]}
    k = lambda a, b: a + "|" + b if a < b else b + "|" + a

    def side(X, mp, md):
        return sum(lw["b"].get(x, 0) + lw["d"].get(x + "|" + md, 0) + lw["m"].get(x + "|" + mp, 0) for x in X) + sum(lw["s"].get(k(X[i], X[j]), 0) for i, j in ((0, 1), (0, 2), (1, 2)))

    def p(T, E, mp, md):
        T, E = [up.get(x) for x in T], [up.get(x) for x in E]
        if None in T + E:
            return None
        z = side(T, mp, md) - side(E, mp, md) + sum(lw["h"].get(k(a, b), 0) * (1 if a < b else -1) for a in T for b in E if a != b)
        return 1 / (1 + math.exp(-z))
    return p


def read_log(tag, log):
    """Battle log -> (day of every game, Ranked rounds as (day, mode, map, won, own team with this player first, enemies, own rank))."""
    days, rk = [], []
    for it in log.get("items", []):
        b, ev = it.get("battle", {}), it.get("event", {})
        d = it.get("battleTime", "")[:8]
        days.append(d)
        if b.get("type") not in RANKED or b.get("result") not in ("victory", "defeat"):
            continue
        T = b.get("teams") or []
        mine = next((s for s in T if any(q.get("tag") == tag for q in s)), None)
        if len(T) != 2 or not mine:
            continue
        me = next(q for q in mine if q.get("tag") == tag)
        nm = lambda q: (q.get("brawler") or {}).get("name", "")
        rk.append((d, ev.get("mode") or b.get("mode"), ev.get("map"), b["result"] == "victory", [nm(me)] + [nm(q) for q in mine if q is not me],
                   [nm(q) for q in T[0 if T[1] is mine else 1]], (me.get("brawler") or {}).get("trophies") or 0))
    return days, rk


def dodge_add(tab, rounds, day, level, pred):
    for d, md, mp, won, T, E, r in rounds:
        if d != day or md not in MC or len(T) != 3 or len(E) != 3 or r < 16:
            continue
        p = pred(T, E, mp, MC[md])
        if p is None:
            continue
        c = tab["lo" if level < 150 else "hi"][sum(e in LINE for e in E)]
        c[0] += 1
        c[1] += int(won)
        c[2] += p
        c[3] += p * (1 - p)


def new_dodge():
    return {"lo": [[0, 0, 0., 0.] for _ in range(4)], "hi": [[0, 0, 0., 0.] for _ in range(4)]}


# ---------- what the page shows
def mixed(c):
    """Rank-balanced share and its standard error from {rank: [n, k]}."""
    s = v = w = 0.
    for r, m in MIX.items():
        n, k = c.get(str(r), [0, 0])
        if n < 100:
            continue
        q = (k + .5) / (n + 1)
        s, v, w = s + m * k / n, v + m * m * q * (1 - q) / n, w + m
    return (s / w, math.sqrt(v) / w) if w > .5 else (None, None)


def slope(cells):
    """Extra win points per straight shooter, from the four cells (one Newton step of a logistic fit, plenty this close to zero)."""
    a = b = c = u = w = 0.
    for x, (n, won, e, v) in enumerate(cells):
        a, b, c, u, w = a + v, b + v * x, c + v * x * x, u + won - e, w + (won - e) * x
    det = a * c - b * b
    return (25 * (a * w - b * u) / det, 25 * math.sqrt(a / det)) if det > 1 else (None, None)


def pool(days, key):
    o = {}
    for x in days:
        for r, (n, k) in x.get(key, {}).items():
            c = o.setdefault(r, [0, 0])
            c[0] += n
            c[1] += k
    return o


def view(H):
    D = H["days"]
    ds = sorted(D)
    q = {d: mixed(D[d]["quiet"]) for d in ds if D[d].get("quiet")}
    waves = set(KNOWN_WAVES)
    for d, (s, e) in q.items():
        near = sorted(q[x][0] for x in q if x != d and x not in KNOWN_WAVES and add(d, -10) <= x <= add(d, 10))
        if len(near) >= 4 and s > 1.5 * near[len(near) // 2] and s - near[len(near) // 2] > 4 * e and wave_like(D[d].get("qf") or {"q": [0, 0], "a": [0, 0]}):
            waves.add(d)
    out = []
    for d in ds:
        s, e = mixed(D[d]["look"]) if D[d].get("look") else (None, None)
        g = q.get(d, (None, None))[0]
        out.append([d, None if s is None else round(1000 * s, 2), None if s is None else round(1000 * e, 2), None if g is None else round(100 * g, 2), int(d in waves)])
    calm = [d for d in ds if D[d].get("look") and d > max(waves & set(ds), default="0")]  # since the last wave
    now = calm[-3:]
    before = calm[:-3][-7:]
    V = {"days": out[-90:], "waves": sorted(waves & set(ds)), "dir": None}
    if now:
        s, e = mixed(pool([D[d] for d in now], "look"))
        V["now"] = [round(1000 * s, 2), round(1000 * e, 2)]
        if len(before) >= 3:
            s0, e0 = mixed(pool([D[d] for d in before], "look"))
            z = (s - s0) / math.hypot(e, e0)
            V["dir"] = "up" if z > 2.5 else "down" if z < -2.5 else "flat"
            V["was"] = round(1000 * s0, 2)
    V["ranks"] = pool([D[d] for d in calm[-7:]], "look")
    V["rdays"] = len(calm[-7:])
    dg = [D[d]["dodge"] for d in ds if D[d].get("dodge")][-7:]
    if dg:
        add_ = lambda g: [[sum(x[g][i][j] for x in dg) for j in range(4)] for i in range(4)]
        lo, hi = add_("lo"), add_("hi")
        a, b = slope(lo), slope(hi)
        if a[0] is not None and b[0] is not None:
            V["dodge"] = {"days": len(dg), "lo": [round(x, 2) for x in a], "hi": [round(x, 2) for x in b], "n": sum(c[0] for c in lo)}
    return V


# ---------- the daily run
def main():
    from brawl_collect import API, CTX, get, load_key
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--redo", action="store_true", help="count yesterday, and who went quiet three days ago, again")
    a = ap.parse_args()
    key, t0 = load_key(), time.time()
    with open("hackers.json", encoding="utf-8") as f:
        H = json.load(f)
    with open("lw.json", encoding="utf-8") as f:
        pred = scorer(json.load(f))
    seen = {}
    for g in load_store("peer_ranked.json").values():
        r = max([x or 0 for x in (g.get("wt") or []) + (g.get("lt") or [])] or [0])
        c = seen.setdefault(g["t"][:8], {})
        for t in g.get("as") or []:
            c[t] = max(r, c.get(t, 0))
    today = datetime.now(timezone.utc).strftime("%Y%m%d")
    days = H["days"]
    if a.redo:
        for d, k in ((add(today, -1), "look"), (add(today, -3), "quiet")):
            print("before the redo:", d, k, days.get(d, {}).get(k), days.get(d, {}).get("dodge") if k == "look" else "")
            days.get(d, {}).pop(k, None)
    # newest day first; a missed run is caught up on while the logs still reach back that far
    look = [d for d in (add(today, -1), add(today, -2)) if not days.get(d, {}).get("look") and d in seen][:2]
    quiet = [d for d in (add(today, -3), add(today, -4), add(today, -5)) if not days.get(d, {}).get("quiet") and d in seen][:2]
    jobs = []
    for kind, ds, quota in (("look", look, LOOK_N), ("quiet", quiet, QUIET_N)):
        for d in ds:
            for r, n in quota.items():
                ts = sorted(t for t, x in seen[d].items() if x == r)
                random.Random(d + kind).shuffle(ts)
                jobs += [(kind, d, r, t) for t in ts[:n]]
    print(f"look at {look}, check who went quiet on {quiet}: {len(jobs)} players", flush=True)

    def one(j):
        if time.time() - t0 > a.minutes * 60:
            return j, None, None
        u = f"/players/{urllib.parse.quote(j[3])}"
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{API}{u}/battlelog", headers={"Authorization": "Bearer " + key}), timeout=25, context=CTX) as f:
                log = json.load(f)
        except urllib.error.HTTPError as e:
            log = False if e.code == 404 else get(u + "/battlelog", key)
        except Exception:
            log = get(u + "/battlelog", key)
        return j, log, get(u, key) if log and j[0] == "look" else None

    N, gone, fail = {}, 0, 0
    random.Random(1).shuffle(jobs)  # if time runs out, every day and rank loses the same share
    with ThreadPoolExecutor(a.workers) as ex:
        for i, ((kind, d, r, tag), log, pr) in enumerate(ex.map(one, jobs), 1):
            if i % 3000 == 0:
                print(i, int(time.time() - t0), "s", flush=True)
            if not log or (kind == "look" and not pr):
                gone, fail = gone + (log is False), fail + (log is not False)
                continue
            gd, rk = read_log(tag, log)
            o = N.setdefault((kind, d), {"c": {}, "dodge": new_dodge(), "qf": {"q": [0, 0], "a": [0, 0]}})
            c = o["c"].setdefault(str(r), [0, 0])
            if kind == "quiet":
                if gd:
                    c[0] += 1
                    z = is_quiet(gd, d)
                    c[1] += z
                    y = four_heavy([x[4][0] for x in rk])
                    if y is not None:
                        f = o["qf"]["q" if z else "a"]
                        f[0] += 1
                        f[1] += y
                continue
            lv = pr.get("expLevel") or 0
            y = has_look([x[4][0] for x in rk], lv)
            if y is not None:
                c[0] += 1
                c[1] += y
            if lv:
                dodge_add(o["dodge"], rk, d, lv, pred)
    for (kind, d), o in sorted(N.items()):
        n = sum(c[0] for c in o["c"].values())
        print(kind, d, "players", n, "found", sum(c[1] for c in o["c"].values()), o["c"], "" if n >= MIN_DAY else "too few, not kept")
        if n < MIN_DAY:
            continue
        x = days.setdefault(d, {})
        x[kind] = o["c"]
        if kind == "quiet":
            x["qf"] = o["qf"]
            print("the four among those who stopped / kept playing:", o["qf"], "ban wave" if wave_like(o["qf"]) else "no sign of a ban wave")
        if kind == "look":
            x["dodge"] = {k: [[c[0], c[1], round(c[2], 1), round(c[3], 1)] for c in v] for k, v in o["dodge"].items()}
    H["at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    H["view"] = view(H)
    save_json("hackers.json", H)
    print(f"Done in {int(time.time() - t0)} s: {gone} accounts not found, {fail} not read. Now {H['view'].get('now')} per 1,000, {H['view']['dir']}, dodge {H['view'].get('dodge')}")


if __name__ == "__main__":
    main()
