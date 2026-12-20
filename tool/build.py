#!/usr/bin/env python3
"""Rebuild the Brawl Stars Draft Helper page from your latest data.

Run from your brawl folder:  python3 tool/build.py            (rebuild the whole page)
                         or  python3 tool/build.py --data tool/data.json   (only the data file the page loads)
Reads  tool/index.html, brawl_meta.json, brawl_export.json, collected.json
Writes tool/index.html (previous version kept as tool/index.prev.html)
Also switches the Ranked map pool when a new season's maps show up in recent games.
"""
import json, os, re, shutil, sys
from collections import Counter
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAGE = os.path.join(HERE, "index.html")
MC = {"gemGrab": "GG", "brawlBall": "BB", "heist": "HE", "bounty": "BO", "hotZone": "HZ", "knockout": "KO"}


def js(o):
    return json.dumps(o, separators=(",", ":"), ensure_ascii=True).replace("</", "<\\/")


def replace_const(h, name, value, end=";\n"):
    i = h.index(f"const {name}=") if f"const {name}=" in h else h.index(f"var {name}=")
    kw = "const " if h[i:i + 6] == "const " else "var "
    j = h.index(end, i)
    return h[:i] + f"{kw}{name}={value}" + h[j:]


def main():
    data_out = sys.argv[sys.argv.index("--data") + 1] if "--data" in sys.argv else None
    D = {}
    SEEN = {}  # map -> modes seen in the last 3 hours of games
    TMN = Counter()
    TOPLAD = {}
    h = open(PAGE, encoding="utf-8").read()
    raw = re.search(r'const RAW="([^"]*)"', h).group(1)
    low = {x.split("|")[0].lower(): x.split("|")[0] for x in raw.split(";")}
    miss = set()

    def m(n):
        r = low.get(n.lower())
        if not r:
            miss.add(n)
            r = n.title()
        return r

    out = {"changed": []}
    meta = json.load(open(os.path.join(ROOT, "brawl_meta.json"), encoding="utf-8"))
    # Ranked aggregate -> HR0
    hr = {"at": meta["exportedAt"], "n": meta["battles"], "all": {m(k): v for k, v in meta["all"].items()},
          "maps": {k: {"md": MC.get(v["mode"], "GG"), "n": v["n"], "b": {m(b): x for b, x in v["b"].items()}}
                   for k, v in meta["maps"].items() if v["mode"] in MC}, "h2h": {}, "syn": {}}
    # Sampling bias: Ranked games are found through top players, whose side wins more often (about 60%). Brawlers they
    # favour look a little better than they are. Once enough games record which side the sampled player was on,
    # compare each brawler's win rate on that side and on the other side, average them on the log-odds scale
    # (which cancels the side effect) and shift that brawler's win counts by the difference. Shrunk by sample size.
    try:
        since = (datetime.now(timezone.utc) - timedelta(days=21)).strftime("%Y%m%dT%H%M%S")
        side = {}
        tagged = 0
        for g in json.load(open(os.path.join(ROOT, "collected.json"), encoding="utf-8")).values():
            if g.get("aw") is None or g.get("t", "") < since or g.get("aw") == g.get("al"):
                continue
            tagged += 1
            anch_won = g["aw"] > g["al"]
            for team, won in ((g["w"], 1), (g["l"], 0)):
                on_anchor = (won == 1) == anch_won
                for x in team:
                    v = side.setdefault(m(x), [0, 0, 0, 0])   # anchor-side games, wins, other-side games, wins
                    v[0 if on_anchor else 2] += 1
                    v[1 if on_anchor else 3] += won
        out["ranked_games_with_side"] = tagged
        if tagged >= 15000:
            import math
            lg = lambda p: math.log(p / (1 - p))
            adj = {}
            for b, (ga, wa, gn, wn) in side.items():
                if ga < 50 or gn < 50:
                    continue
                pa, pn = (wa + 1) / (ga + 2), (wn + 1) / (gn + 2)
                bal = 1 / (1 + math.exp(-(lg(pa) + lg(pn)) / 2))
                d = ((wa + wn) / (ga + gn) - bal) * (ga + gn) / (ga + gn + 300)
                adj[b] = d
            for b, d in adj.items():
                if b in hr["all"]:
                    v = hr["all"][b]
                    hr["all"][b] = [v[0], int(round(v[1] - d * v[0]))]
                for M in hr["maps"].values():
                    if b in M["b"]:
                        v = M["b"][b]
                        M["b"][b] = [v[0], int(round(v[1] - d * v[0]))]
            hr["bias_adj"] = {b: round(d, 4) for b, d in adj.items() if abs(d) >= 0.002}
            out["ranked_bias_corrected"] = len(adj)
    except (OSError, ValueError, KeyError) as e:
        out["bias_error"] = str(e)
    for k, v in meta.get("h2h", {}).items():
        if v[0] < 5:
            continue
        a, b = [m(x) for x in k.split("|")]
        if a < b:
            hr["h2h"][a + "|" + b] = v
        else:
            hr["h2h"][b + "|" + a] = [v[0], v[0] - v[1]]
    for k, v in meta.get("syn", {}).items():
        if v[0] < 5:
            continue
        a, b = sorted(m(x) for x in k.split("|"))
        hr["syn"][a + "|" + b] = v
    D["hr"] = hr
    if not data_out:
        h = replace_const(h, "HR0", js(hr))
    out["changed"].append(f"ranked games {hr['n']}")
    # Trophy ladder -> TR0
    tr = meta.get("trophy")
    if tr and tr.get("maps"):
        tm = {}
        for k, X in tr["maps"].items():
            if X["n"] < 5:
                continue
            tm[k] = {"mode": X["mode"], "map": k.split("|", 1)[1], "sd": 1 if X.get("sd") else 0, "n": X["n"],
                     "b": {m(n): v for n, v in X["b"].items() if v[0] >= 2}}
        D["tr"] = {"at": meta["exportedAt"], "games": tr["games"], "maps": tm}
        # Same games split by each player's trophies on the brawler they used (bands: <1000, 1000-1999, 2000+).
        # A brawler new to the game is played at low trophies against weak players, so its raw ladder win rate
        # is inflated; the page compares within the band that matches the user's own trophies on that brawler.
        try:
            band = lambda t: 0 if t < 1000 else (1 if t < 2000 else 2)
            since = (datetime.now(timezone.utc) - timedelta(days=21)).strftime("%Y%m%dT%H%M%S")
            nb = 0
            BB, BA = {}, {}
            for g in json.load(open(os.path.join(ROOT, "collected_trophy.json"), encoding="utf-8")).values():
                if g.get("t", "") < since:
                    continue
                key = g.get("m", "") + "|" + g.get("map", "")
                if g.get("sd"):
                    if not isinstance(g.get("bt"), int):
                        continue
                    rows = [(g.get("b", ""), g["bt"], g.get("top", 0))]
                else:
                    if not (isinstance(g.get("wt"), list) and isinstance(g.get("lt"), list)):
                        continue
                    rows = [(x, t, 1) for x, t in zip(g["w"], g["wt"])] + [(x, t, 0) for x, t in zip(g["l"], g["lt"])]
                nb += 1
                for x, t, won in rows:
                    if not isinstance(t, int):
                        continue
                    k = band(t)
                    for store, kk in ((BB.setdefault(key, {}), m(x)), (BA, m(x))):
                        v = store.setdefault(kk, [[0, 0], [0, 0], [0, 0]])
                        v[k][0] += 1
                        v[k][1] += won
            for key, bb in BB.items():
                if key in tm:
                    tm[key]["bb"] = {x: v for x, v in bb.items() if sum(a[0] for a in v) >= 3}
            D["tr"]["banded"] = nb
            D["tr"]["ball"] = BA
            out["ladder_banded_games"] = nb
        except (OSError, ValueError) as e:
            out["banded_error"] = str(e)
        # Trophy gain/loss by trophy level (from the sampled players' own changes) and the team comps
        # people run on each 3v3 map, for the Push tab's trophies-per-game, prestige tracker and comp rater.
        try:
            since = (datetime.now(timezone.utc) - timedelta(days=21)).strftime("%Y%m%dT%H%M%S")
            NB = 40   # 100-trophy bins up to 4000
            cw = [[] for _ in range(NB)]
            cl = [[] for _ in range(NB)]
            comps = {}
            team_modes = {"gemGrab", "brawlBall", "heist", "bounty", "hotZone", "knockout"}
            recent = (datetime.now(timezone.utc) - timedelta(hours=3)).strftime("%Y%m%dT%H%M%S")
            week = (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y%m%dT%H%M%S")
            for g in json.load(open(os.path.join(ROOT, "collected_trophy.json"), encoding="utf-8")).values():
                if g.get("t", "") >= recent and g.get("map"):
                    SEEN.setdefault(g["map"], Counter())[g.get("m", "")] += 1
                if g.get("t", "") < since or g.get("sd"):
                    continue
                if "aw" in g:
                    TMN[g.get("m", "")] += 1
                    # top players' ladder games from the last 7 days where we know which side they were on: the Meta
                    # tab's Ladder view compares each side with its own average, which cancels their ~90% win rate
                    # Skip the top player's own brawler: their edge is biggest on brawlers they're pushing from low
                    # trophies (lesson 4), so only their teammates and opponents are counted. Their slot is the one on
                    # their side whose trophies match theirs ("ct"); games where that's unclear are left out.
                    side_t = g.get("wt") if g.get("aw") else g.get("lt")
                    slot = [i for i, x in enumerate(side_t or []) if x == g.get("ct")]
                    if g.get("t", "") >= week and len(g.get("w", [])) == 3 and len(g.get("l", [])) == 3 \
                            and g.get("aw", 0) + g.get("al", 0) == 1 and len(slot) == 1:
                        mine_side = "w" if g.get("aw") else "l"
                        M = TOPLAD.setdefault(g.get("m", ""), {"n": 0, "b": {}, "maps": {}})
                        M["n"] += 1
                        M["maps"][g.get("map", "")] = M["maps"].get(g.get("map", ""), 0) + 1
                        for key, won in (("w", 1), ("l", 0)):
                            anch = key == mine_side
                            for i, x in enumerate(g[key]):
                                if anch and i == slot[0]:
                                    continue
                                v = M["b"].setdefault(m(x), [0, 0, 0, 0])
                                v[0 if anch else 2] += 1
                                v[1 if anch else 3] += won
                ch, ct = g.get("ch"), g.get("ct")
                if isinstance(ch, int) and isinstance(ct, int) and ct >= 0:
                    (cw if g.get("cw") else cl)[min(NB - 1, ct // 100)].append(ch)
                if g.get("m") in team_modes and len(g.get("w", [])) == 3 and len(g.get("l", [])) == 3:
                    c = comps.setdefault(g["m"] + "|" + g.get("map", ""), {})
                    for side in (g["w"], g["l"]):
                        k = "|".join(sorted(m(x) for x in side))
                        c[k] = c.get(k, 0) + 1
            # Most common value, not the median: the sampled top players win long streaks, and streak bonuses
            # would inflate a median win. The mode is the plain gain or loss at that trophy level.
            med = lambda a: Counter(a).most_common(1)[0][0] if a else None
            D["tmn"] = dict(TMN)  # anchor-tagged ladder games per mode (what the ladder model can learn from)
            D["tcurve"] = {"bin": 100, "w": [med(a) for a in cw], "l": [med(a) for a in cl],
                           "nw": [len(a) for a in cw], "nl": [len(a) for a in cl]}
            for key, c in comps.items():
                if key in tm and sum(c.values()) >= 100:
                    tm[key]["cp"] = sorted(([k, v] for k, v in c.items()), key=lambda x: -x[1])[:30]
            out["trophy_curve_games"] = sum(map(len, cw)) + sum(map(len, cl))
        except (OSError, ValueError) as e:
            out["curve_error"] = str(e)
        if not data_out:
            h = replace_const(h, "TR0", js(D["tr"]))
        out["changed"].append(f"ladder games {tr['games']}")
    # Your account -> ME0
    ex = os.path.join(ROOT, "brawl_export.json")
    if os.path.exists(ex):
        e = json.load(open(ex, encoding="utf-8"))
        me = {k: e.get(k) for k in ("source", "exportedAt", "player", "trophies", "brawlers", "events", "battles", "ranked")}
        for b in me["brawlers"] or []:
            b.pop("extra", None)
        # The game's rotation feed sometimes names the wrong mode for an event (Dec 20: it listed Tag Team on
        # False Sense Of Security while every game played there was Duels). Trust the games: if the last 3 hours of
        # games on an event's map are clearly another mode, relabel the event.
        for b in me.get("battles") or []:
            if b.get("map") and b.get("mode"):
                SEEN.setdefault(b["map"], Counter())[b["mode"]] += 5
        for ev in me.get("events") or []:
            c = SEEN.get(ev.get("map"))
            if not c or ev.get("mode") in c:
                continue
            mo, k = c.most_common(1)[0]
            # Only toward Duels: its games have a shape no other mode has (one player, three brawlers a side). Other
            # mismatches are the battle log reusing old mode names for newer modes (Air Hockey games come back as
            # brawlBall, Present Plunder as trophyThieves, Brawl Arena as siege, deathmatch as wipeout).
            if mo == "duels" and k >= 10 and k >= 0.8 * sum(c.values()):
                out.setdefault("relabelled", []).append(f"{ev['map']}: {ev['mode']} -> {mo}")
                ev["listed"], ev["mode"] = ev["mode"], mo
        D["me"] = me
        if not data_out:
            i = h.index("const ME0=")
            j = h.index("\n", i)
            h = h[:i] + "const ME0=" + js(me) + ";" + h[j:]
        out["changed"].append(f"account synced {e.get('exportedAt')}, {e.get('trophies')} trophies")
    # Ranked map pool: detect it from top players' recent Ranked games, and notice when Ranked is between seasons
    col = os.path.join(ROOT, "collected.json")
    if os.path.exists(col):
        games = [g for g in json.load(open(col, encoding="utf-8")).values() if g.get("m") in MC and g.get("t")]
        now = datetime.now(timezone.utc)

        def ts(g):
            try:
                return datetime.strptime(g["t"][:15], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            except Exception:
                return None
        recent = sorted(x for x in (ts(g) for g in games) if x and x > now - timedelta(hours=72))
        newest = recent[-1] if recent else None
        gap_start = None
        for a, b in zip(recent, recent[1:]):
            if b - a >= timedelta(hours=6):
                gap_start = b
        since = max(now - timedelta(hours=20), gap_start or now - timedelta(hours=20))
        per = {k: {} for k in MC.values()}
        for g in games:
            t = ts(g)
            if t and t >= since:
                d = per[MC[g["m"]]]
                d[g["map"]] = d.get(g["map"], 0) + 1
        ok, pool = True, {}
        for md, d in per.items():
            tot = sum(d.values())
            top = sorted(d.items(), key=lambda x: -x[1])[:4]
            if tot < 60 or len(top) < 4 or min(c for _, c in top) < 8 or sum(c for _, c in top) < 0.85 * tot:
                ok = False
                break
            pool[md] = [n for n, _ in top]
        cur = json.loads(re.sub(r'(\w+):', r'"\1":', re.search(r"const POOL=(\{[^}]*\})", h).group(1)))
        fresh = os.environ.get("COLLECTED_FRESH") == "1" if "COLLECTED_FRESH" in os.environ else (datetime.now().timestamp() - os.path.getmtime(col)) < 6 * 3600
        if not fresh:
            live = True                      # stale data: keep the current list rather than guess
        elif newest is None or now - newest > timedelta(hours=3):
            live = False                     # collector just ran and nobody is playing Ranked: between seasons
        elif gap_start and gap_start > now - timedelta(hours=20):
            live = ok                        # a new season just started: show maps once its pool is clear
        else:
            live = True
        use = pool if (ok and live) else cur
        if ok and live and any(set(pool[k]) != set(cur.get(k, [])) for k in pool):
            new = "{" + ",".join(f'{k}:{json.dumps(pool[k])}' for k in ["GG", "BB", "HE", "BO", "HZ", "KO"]) + "}"
            if not data_out:
                h = re.sub(r"const POOL=\{[^}]*\}", "const POOL=" + new, h, count=1)
            out["changed"].append("NEW RANKED MAP POOL " + json.dumps(pool))
            out["pool_changed"] = True
        out["pool"] = D["pool"] = use
        D["pool_live"] = out["pool_live"] = live
        out["newest_ranked_game"] = newest.isoformat() if newest else None
        out["season_gap_start"] = gap_start.isoformat() if gap_start else None
    if miss:
        out["unmatched_names"] = sorted(miss)
    if data_out:
        try:
            with open(os.path.join(ROOT, "ranked_history.json"), encoding="utf-8") as f:
                RK = json.load(f)
            D["rk"] = {"snaps": RK.get("snaps", [])[-400:], "games": RK.get("games", [])[-1500:]}
            # Your trophy-ladder record per brawler and per brawler+map (all games kept, summarised)
            lb, lbm, du = {}, {}, {}
            # Duels: one result per match, shared by the three brawlers you brought. Kept apart from 3v3 records.
            for g in RK.get("ladder", []):
                if g.get("lineup"):
                    for x in g["lineup"]:
                        v = du.setdefault(m(x), [0, 0])
                        v[0] += 1
                        v[1] += 1 if g.get("result") == "victory" else 0
            LAD = [g for g in RK.get("ladder", []) if g.get("me") and not g.get("lineup")]
            for g in LAD:
                b = m(g.get("me", ""))
                won = 1 if g.get("result") == "victory" else 0
                for store, k in ((lb, b), (lbm, b + "|" + g.get("map", ""))):
                    v = store.setdefault(k, [0, 0])
                    v[0] += 1
                    v[1] += won
            D["rk"]["lad"] = {"b": lb, "bm": lbm, "n": len(LAD)}
            D["rk"]["du"] = {"b": du, "n": sum(1 for g in RK.get("ladder", []) if g.get("lineup"))}
            D["rk"]["lg"] = [[g.get("time", ""), g.get("mode", ""), g.get("map", ""), m(g.get("me", "")),
                              1 if g.get("result") == "victory" else 0] for g in LAD[-600:]]
            if isinstance(D.get("me"), dict) and D["me"].get("ranked"):
                D["rk"]["acct"] = D["me"]["ranked"]
        except (OSError, ValueError):
            pass
        # Meta trend: Ranked win and pick rates per brawler in 3-day buckets over the last 21 days
        try:
            now = datetime.now(timezone.utc)
            B = 7
            tot = [0] * B
            tb = {}
            for g in json.load(open(os.path.join(ROOT, "collected.json"), encoding="utf-8")).values():
                if g.get("m") not in MC or len(g.get("w", [])) != 3 or len(g.get("l", [])) != 3:
                    continue
                try:
                    t = datetime.strptime(g["t"][:15], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
                k = B - 1 - int((now - t).total_seconds() // (3 * 86400))
                if not 0 <= k < B:
                    continue
                tot[k] += 1
                for side, won in ((g["w"], 1), (g["l"], 0)):
                    for x in side:
                        v = tb.setdefault(m(x), [[0, 0] for _ in range(B)])[k]
                        v[0] += 1
                        v[1] += won
            D["trend"] = {"at": now.isoformat(timespec="seconds"), "days": 3, "tot": tot, "b": tb}
        except (OSError, ValueError, KeyError):
            pass
        try:
            with open(os.path.join(ROOT, "lm.json"), encoding="utf-8") as f:
                LMd = json.load(f)
            if (datetime.now(timezone.utc) - datetime.fromisoformat(LMd["at"])).days <= 3:
                D["lm"] = LMd
        except (OSError, ValueError, KeyError):
            pass
        try:
            with open(os.path.join(ROOT, "lw.json"), encoding="utf-8") as f:
                LWd = json.load(f)
            if (datetime.now(timezone.utc) - datetime.fromisoformat(LWd["at"])).days <= 3:
                D["lw"] = LWd
                out["lw"] = LWd.get("check")
        except (OSError, ValueError, KeyError):
            pass
        # Players like you (peer_collect.py): Ranked games where the lobby is Legendary, and trophy-ladder games, from
        # ordinary players found through Wyatt's own lobbies. Per mode and brawler: [games, wins] on the sampled
        # player's side and on the other side, so the page can average the two and cancel the sampled player's edge.
        try:
            since21 = (datetime.now(timezone.utc) - timedelta(days=21)).strftime("%Y%m%dT%H%M%S")
            P = {"ranked": {}, "ladder": {}}
            for kind, fn in (("ranked", "peer_ranked.json"), ("ladder", "peer_ladder.json")):
                path = os.path.join(ROOT, fn)
                if not os.path.exists(path):
                    continue
                aw = al = 0
                for g in json.load(open(path, encoding="utf-8")).values():
                    if g.get("t", "") < since21 or len(g.get("w", [])) != 3 or len(g.get("l", [])) != 3:
                        continue
                    if kind == "ranked":
                        rk = [x for x in g.get("wt", []) + g.get("lt", []) if isinstance(x, int)]
                        # a Legendary lobby: every rank known, at least 4 of 6 Legendary, nobody outside Mythic III-Masters I
                        if len(rk) != 6 or sum(16 <= x <= 18 for x in rk) < 4 or min(rk) < 15 or max(rk) > 19:
                            continue
                        mo = MC.get(g.get("m"))
                    else:
                        mo = g.get("em") or g.get("m")
                    if not mo:
                        continue
                    M = P[kind].setdefault(mo, {"n": 0, "b": {}, "maps": {}})
                    M["n"] += 1
                    M["maps"][g.get("map", "")] = M["maps"].get(g.get("map", ""), 0) + 1
                    aw += 1 if g.get("aw") else 0
                    al += 1 if g.get("al") else 0
                    for side, won in ((g["w"], 1), (g["l"], 0)):
                        anch = bool(g.get("aw") if won else g.get("al"))
                        for i, x in enumerate(side):
                            if anch and g.get("ap") == i and len(g.get("as", [])) == 1:
                                continue  # the sampled player's own pick (see the top-player note above)
                            v = M["b"].setdefault(m(x), [0, 0, 0, 0])
                            v[0 if anch else 2] += 1
                            v[1 if anch else 3] += won
                P[kind + "_anchor"] = round(aw / (aw + al), 3) if aw + al else None
            pool = os.path.join(ROOT, "peer_pool.json")
            if os.path.exists(pool):
                PP = json.load(open(pool, encoding="utf-8"))
                P["pool"] = len(PP)
                P["pool_legend"] = sum(1 for p in PP.values() if p.get("r") in (16, 17, 18))
            P["ladder_top"] = TOPLAD
            for kind in ("ranked", "ladder", "ladder_top"):
                for M in P[kind].values():
                    M["maps"] = dict(sorted(M["maps"].items(), key=lambda kv: -kv[1])[:8])
            D["peer"] = P
            out["peer"] = {k: sum(M["n"] for M in P[k].values()) for k in ("ranked", "ladder")} | {
                "anchor_ranked": P.get("ranked_anchor"), "anchor_ladder": P.get("ladder_anchor"), "pool": P.get("pool")}
        except (OSError, ValueError) as e:
            out["peer_error"] = str(e)
        # Red-flag checks: catch suspicious numbers before they reach the page. Results go in the build log and
        # data.json ("checks"); the page shows a warning only for flags marked serious.
        try:
            flags, serious = [], []
            for b, v in D["hr"]["all"].items():
                if v[0] >= 400 and not 0.40 <= v[1] / v[0] <= 0.60:
                    flags.append(f"Ranked: {b} at {v[1] / v[0]:.0%} over {v[0]} games")
            for mp, M in D["hr"]["maps"].items():
                for b, v in M["b"].items():
                    if v[0] >= 300 and not 0.36 <= v[1] / v[0] <= 0.64:
                        flags.append(f"Ranked {mp}: {b} at {v[1] / v[0]:.0%} over {v[0]} games")
            if D.get("pool_live") and any(len(v) != 4 for v in D.get("pool", {}).values()):
                serious.append("Ranked map pool does not have 4 maps in every mode")
            tc = D.get("tcurve")
            if tc:
                for i, (w, l, nw, nl) in enumerate(zip(tc["w"], tc["l"], tc["nw"], tc["nl"])):
                    # gains shrink near the top of the ladder (+4 at 2800-2999, +2 at 3000+ as of Dec 2026)
                    if nw >= 30 and w is not None and not (3 if i < 25 else 1) <= w <= 25:
                        flags.append(f"Trophy gain {w} at {i * 100}-{i * 100 + 99} looks wrong")
                    if nl >= 30 and l is not None and not -20 <= l <= 0:
                        flags.append(f"Trophy loss {l} at {i * 100}-{i * 100 + 99} looks wrong")
            ck = (D.get("lw") or {}).get("check") or {}
            if ck and not 0.52 <= ck.get("holdout_acc", 0.55) <= 0.62:
                serious.append(f"Results model accuracy {ck.get('holdout_acc')} is outside the normal range")
            newest = out.get("newest_ranked_game")
            if newest and (datetime.now(timezone.utc) - datetime.fromisoformat(newest)).total_seconds() > 6 * 3600 and D.get("pool_live"):
                flags.append("No new Ranked games in 6 hours while the pool is live")
            D["checks"] = {"flags": flags[:40], "serious": serious, "n": len(flags)}
            out["checks"] = {"flags": len(flags), "serious": serious, "sample": flags[:5]}
        except (KeyError, ValueError, TypeError) as e:
            out["checks_error"] = str(e)
        D["at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if not (D.get("hr", {}).get("n", 0) > 5000 and len(D["hr"].get("maps", {})) >= 20):
            sys.exit("data looks wrong; data.json not written")
        with open(data_out, "w", encoding="utf-8") as f:
            f.write(js(D))
        out["data_file"] = data_out
        out["data_bytes"] = os.path.getsize(data_out)
        print(json.dumps(out))
        return
    if len(h) < 300000 or "</script>" not in h[-2000:]:
        sys.exit("build looks wrong; page not written")
    shutil.copyfile(PAGE, os.path.join(HERE, "index.prev.html"))
    open(PAGE, "w", encoding="utf-8").write(h)
    out["bytes"] = len(h)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
