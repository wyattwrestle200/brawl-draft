#!/usr/bin/env python3
"""
brawl_sync.py - export your Brawl Stars roster and recent battles for the Draft Helper.

Setup (once):
  1. Make a key at https://developer.brawlstars.com with your computer's public IP.
  2. Put the key in a file named  bs_key.txt  next to this script (just the key, one line).
     Or set the environment variable BS_API_KEY instead.

Run (Mac / Linux):   python3 brawl_sync.py "#YOURTAG"
Run (Windows):       py brawl_sync.py "#YOURTAG"

It writes brawl_export.json next to this script. In the Draft Helper, open
My brawlers > Import from game and pick that file.

The battle log only holds your last 25 battles, so run it after each ranked
session. The Draft Helper merges new battles and skips ones it already has.

Uses only the Python standard library. Never share bs_key.txt or paste the key anywhere.
"""
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

API = os.environ.get("BS_API_BASE", "https://api.brawlstars.com/v1").rstrip("/")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "brawl_export.json")


def load_key():
    key = os.environ.get("BS_API_KEY", "").strip()
    if key:
        return key
    path = os.path.join(HERE, "bs_key.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            key = f.read().strip()
    if not key:
        key = input("Paste your Brawl Stars API key: ").strip()
        if not key:
            sys.exit("No API key given.")
        if input("Save it to bs_key.txt so you don't have to paste it again? (y/n): ").strip().lower().startswith("y"):
            with open(path, "w", encoding="utf-8") as f:
                f.write(key)
    return key


def get(path, key):
    req = urllib.request.Request(API + path, headers={"Authorization": "Bearer " + key, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20, context=ssl.create_default_context()) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        reason = ""
        try:
            reason = json.loads(body).get("reason", "")
        except ValueError:
            pass
        hints = {
            403: "Key refused. Usually your public IP changed (new wifi, VPN, or your ISP). "
                 "Check it at ifconfig.me and update the key's allowed IPs, or make a new key.",
            404: "Player not found. Check the tag (it's on your profile, starts with #).",
            429: "Too many requests. Wait a minute and run it again.",
            503: "The API is down for maintenance. Try again later.",
        }
        sys.exit(f"HTTP {e.code} {reason}\n{hints.get(e.code, body[:300])}")
    except urllib.error.URLError as e:
        msg = str(e.reason)
        if "CERTIFICATE_VERIFY_FAILED" in msg:
            sys.exit("SSL certificates are missing for this Python. On a Mac, open Finder > Applications > "
                     "Python 3.x and double-click 'Install Certificates.command', then run this again.")
        sys.exit("Could not reach the API: " + msg)


KNOWN = {"id", "name", "power", "rank", "trophies", "highestTrophies", "gadgets", "starPowers", "hyperCharges", "gears", "buffies", "buffie", "prestigeLevel", "currentWinStreak", "maxWinStreak"}


def names_of(x):
    out = []
    for v in x or []:
        if isinstance(v, dict):
            n = " ".join(w[:1].upper() + w[1:].lower() for w in str(v.get("name") or "").split())
            if v.get("level"):
                n = f"{n} (level {v['level']})"
            out.append(n)
        else:
            out.append(str(v))
    return out


def count(items):
    return len(items) if isinstance(items, list) else 0


RANKED_LOG = os.path.join(HERE, "ranked_history.json")


def track_ranked(ranked, battles):
    """Keep a running record of Ranked progress: a snapshot whenever Rank Score changes, plus every
    Ranked game seen in the battle log (it only holds the last 25 battles, so each sync adds the new ones)."""
    try:
        with open(RANKED_LOG, encoding="utf-8") as f:
            H = json.load(f)
    except (OSError, ValueError):
        H = {"snaps": [], "games": []}
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if ranked.get("rankedElo") is not None:
        last = H["snaps"][-1] if H["snaps"] else None
        snap = {"t": now, "s": ranked.get("rankedSeasonId"), "r": ranked.get("rankedRank"),
                "nm": ranked.get("rankedRankName"), "elo": ranked.get("rankedElo")}
        if not last or (last["elo"], last["s"]) != (snap["elo"], snap["s"]):
            H["snaps"].append(snap)
    seen = {g["time"] for g in H["games"]}
    for b in battles:
        t = (b.get("type") or "").lower()
        if "ranked" in t and t != "ranked" and b["time"] not in seen:
            H["games"].append({k: b.get(k) for k in ("time", "mode", "map", "result", "me", "allies", "enemies", "change")}
                              | {"s": ranked.get("rankedSeasonId")})
    # Trophy-ladder games too: far more of them, so personal records on every brawler fill in faster
    lad = H.setdefault("ladder", [])
    lseen = {g["time"] for g in lad}
    for b in battles:
        if (b.get("type") or "").lower() == "ranked" and b["time"] not in lseen and b.get("result") in ("victory", "defeat"):
            lad.append({k: b.get(k) for k in ("time", "mode", "map", "result", "me", "change", "bt", "chg", "lineup", "enemies", "xb", "xn")
                        if b.get(k) is not None and (k != "enemies" or b.get("lineup"))})
    now_xb = {b["time"]: b for b in battles if b.get("xb") is not None}
    for g in lad:                                   # games saved before the bot check existed
        g.pop("eb", None), g.pop("en", None)        # the first version asked for the wrong page (see count_bots)
        if g.get("xb") is None and g["time"] in now_xb:
            g["xb"], g["xn"] = now_xb[g["time"]]["xb"], now_xb[g["time"]]["xn"]
    lad.sort(key=lambda g: g["time"])
    H["ladder"] = lad[-5000:]
    H["games"].sort(key=lambda g: g["time"])
    H["snaps"], H["games"] = H["snaps"][-2000:], H["games"][-3000:]
    with open(RANKED_LOG, "w", encoding="utf-8") as f:
        json.dump(H, f, indent=1)


def new_upgrades(old, new, t):
    """What got better on each brawler between two exports: [time, brawler, what]."""
    O, out = {b["name"]: b for b in old}, []
    bf = lambda b: {k for k, v in b["buffies"].items() if v} if isinstance(b.get("buffies"), dict) else set()
    for b in new:
        o = O.get(b["name"])
        if not o:
            out.append([t, b["name"], "Unlocked"])
            continue
        if b["power"] > o["power"]:
            out.append([t, b["name"], f"Power {b['power']}"])
        for f, w in (("gadgetNames", "gadget"), ("starPowerNames", "star power"), ("hyperChargeNames", "hypercharge"), ("gears", "gear")):
            for x in b.get(f) or []:
                if x not in (o.get(f) or []) and len(b[f]) > len(o.get(f) or []):
                    out.append([t, b["name"], f"{x.split(' (')[0]} {w}"])
        for k in sorted(bf(b) - bf(o)):
            out.append([t, b["name"], {"gadget": "Gadget", "starPower": "Star power", "hyperCharge": "Hypercharge"}[k] + " Buffie"])
    return out


# found by comparing older exports by hand, before this log existed (Dec 30)
UPG_SEED = [["2026-12-29T19:23:52+00:00", "DRACO", "Power 11"], ["2026-12-29T19:23:52+00:00", "GALE", "Star power Buffie"],
            ["2026-12-30T18:07:28+00:00", "8-BIT", "Gadget Buffie"], ["2026-12-30T18:07:28+00:00", "8-BIT", "Hypercharge Buffie"],
            ["2026-12-30T18:07:28+00:00", "DRACO", "Shredding star power"], ["2026-12-30T18:07:28+00:00", "DRACO", "Damage gear"]]


def log_upgrades(brawlers):
    """Compare with the last export and keep the last 200 upgrades in ranked_history.json."""
    try:
        with open(OUT, encoding="utf-8") as f:
            old = json.load(f)["brawlers"]
        with open(RANKED_LOG, encoding="utf-8") as f:
            H = json.load(f)
    except (OSError, ValueError, KeyError):
        return
    got = new_upgrades(old, brawlers, datetime.now(timezone.utc).isoformat(timespec="seconds")) if brawlers and old else []
    if got or "upg" not in H:
        H["upg"] = (H.get("upg", UPG_SEED) + got)[-200:]
        with open(RANKED_LOG, "w", encoding="utf-8") as f:
            json.dump(H, f, indent=1)
    if got:
        print("New upgrades:", ", ".join(f"{n} {w}" for _, n, w in got))


CTX = ssl.create_default_context()


def count_bots(battles, key):
    """How many of the enemies in each ladder game have no battle log: that's what bots look like (Dec 23: they come as a whole
    enemy team). Their player page does exist, so it has to be the battle log. Adds xb = bots, xn = enemies looked up. Games checked on an earlier run are skipped."""
    try:
        with open(RANKED_LOG, encoding="utf-8") as f:
            had = {g["time"] for g in json.load(f).get("ladder", []) if g.get("xb") is not None}
    except (OSError, ValueError):
        had = set()
    todo = [b for b in battles if (b.get("type") or "").lower() == "ranked" and b["time"] not in had and b.get("_e")]

    def missing(tag):
        req = urllib.request.Request(API + "/players/" + urllib.parse.quote(tag) + "/battlelog", headers={"Authorization": "Bearer " + key})
        for _ in range(3):
            try:
                with urllib.request.urlopen(req, timeout=12, context=CTX) as f:
                    f.read()
                return 0
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return 1
            except Exception:
                pass
            time.sleep(1)
        return None

    tags = sorted({t for b in todo for t in b["_e"]})
    with ThreadPoolExecutor(6) as ex:
        G = dict(zip(tags, ex.map(missing, tags)))
    for b in todo:
        v = [G[t] for t in b["_e"]]
        if None not in v:
            b["xb"], b["xn"] = sum(v), len(v)
    if todo:
        print(f"Bot check: {sum(1 for b in todo if b.get('xb') and b['xb'] == b['xn'])} of {len(todo)} new ladder games were against bots")


def main():
    tagf = os.path.join(HERE, "bs_tag.txt")
    saved = ""
    if os.path.exists(tagf):
        with open(tagf) as f:
            saved = f.read().strip()
    tag = sys.argv[1] if len(sys.argv) > 1 else (saved or input("Your player tag (from your profile, e.g. #2PP0J8L): "))
    tag = tag.strip().upper().replace("O", "0")
    if not tag.strip("#"):
        sys.exit("No player tag given.")
    if not tag.startswith("#"):
        tag = "#" + tag
    key = load_key()
    if tag != saved:
        with open(tagf, "w") as f:
            f.write(tag + "\n")
        print(f"Saved your tag {tag} to bs_tag.txt, so next time you can just run it.")
    enc = urllib.parse.quote(tag)

    player = get(f"/players/{enc}", key)
    brawlers = [{
        "name": b.get("name", ""),
        "power": b.get("power", 1),
        "gadgets": count(b.get("gadgets")),
        "starPowers": count(b.get("starPowers")),
        "hyperCharges": count(b.get("hyperCharges")),
        "trophies": b.get("trophies", 0),
        "highestTrophies": b.get("highestTrophies", 0),
        "streak": b.get("currentWinStreak"),  # live win streak on this brawler: each win pays 10 + this, up to 20
        "maxStreak": b.get("maxWinStreak"),
        "gadgetNames": names_of(b.get("gadgets")),
        "starPowerNames": names_of(b.get("starPowers")),
        "hyperChargeNames": names_of(b.get("hyperCharges")),
        "gears": names_of(b.get("gears")),
        "buffies": b.get("buffies") or b.get("buffie") or [],
        "extra": {k: v for k, v in b.items() if k not in KNOWN},
    } for b in player.get("brawlers", [])]
    events = []
    for e in get("/events/rotation", key) or []:
        ev = e.get("event", {})
        events.append({"start": e.get("startTime", ""), "end": e.get("endTime", ""),
                       "mode": ev.get("mode", ""), "map": ev.get("map", "")})

    log = get(f"/players/{enc}/battlelog", key)
    battles = []
    for item in log.get("items", []):
        bt = item.get("battle", {})
        teams = bt.get("teams")
        mode = bt.get("mode") or item.get("event", {}).get("mode", "")
        if not teams and str(mode).lower() == "duels" and len(bt.get("players") or []) == 2:
            # Duels: each side is one player with three brawlers
            P = bt["players"]
            mine1 = next((p for p in P if p.get("tag") == tag), None)
            if mine1 is None:
                continue
            opp = P[1] if mine1 is P[0] else P[0]
            nm = lambda p: [b.get("name", "") for b in (p.get("brawlers") or [])]
            battles.append({"_e": [opp.get("tag")] if opp.get("tag") else [],
                            "time": item.get("battleTime", ""), "mode": mode, "map": item.get("event", {}).get("map", ""),
                            "type": bt.get("type", ""), "result": bt.get("result", ""), "me": "",
                            "lineup": nm(mine1), "enemies": nm(opp), "change": bt.get("trophyChange"),
                            "bt": [b.get("trophies") for b in (mine1.get("brawlers") or [])],
                            "chg": [b.get("trophyChange") for b in (mine1.get("brawlers") or [])]})
            continue
        if not teams or len(teams) != 2:
            continue  # showdown and other non-3v3 modes
        mine = next((t for t in teams if any(p.get("tag") == tag for p in t)), None)
        if mine is None:
            continue
        theirs = teams[1] if mine is teams[0] else teams[0]
        me = next(p for p in mine if p.get("tag") == tag)
        battles.append({
            "_e": [p["tag"] for p in theirs if p.get("tag")],
            "time": item.get("battleTime", ""),
            "mode": bt.get("mode") or item.get("event", {}).get("mode", ""),
            "map": item.get("event", {}).get("map", ""),
            "type": bt.get("type", ""),
            "result": bt.get("result", ""),
            "me": me.get("brawler", {}).get("name", ""),
            "allies": [p.get("brawler", {}).get("name", "") for p in mine if p is not me],
            "enemies": [p.get("brawler", {}).get("name", "") for p in theirs],
            "change": bt.get("trophyChange"),
            "bt": me.get("brawler", {}).get("trophies"),
        })

    ranked = {k: player.get(k) for k in ("rankedSeasonId", "rankedRank", "rankedRankName", "rankedElo",
              "highestSeasonRankedRank", "highestSeasonRankedRankName", "highestSeasonRankedElo",
              "highestAllTimeRankedRank", "highestAllTimeRankedRankName", "highestAllTimeRankedElo")}
    try:
        count_bots(battles, key)
    except Exception as e:                          # a nice-to-have: never let it stop the account sync
        print("Bot check skipped:", type(e).__name__)
    for b in battles:
        b.pop("_e", None)                           # other players' tags are never saved
    track_ranked(ranked, battles)
    log_upgrades(brawlers)                          # before the old export is replaced

    out = {
        "source": "brawl_sync.py",
        "exportedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "player": {"name": player.get("name", ""), "tag": tag},
        "trophies": player.get("trophies", 0),
        "brawlers": brawlers,
        "battles": battles,
        "events": events,
        "ranked": ranked,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

    types = sorted({b["type"] for b in battles})
    print(f"Saved {OUT}")
    print(f"{player.get('name', '')}: {len(brawlers)} brawlers, {len(battles)} 3v3 battles "
          f"(battle types seen: {', '.join(types) or 'none'}), {len(events)} events in rotation")


if __name__ == "__main__":
    main()
