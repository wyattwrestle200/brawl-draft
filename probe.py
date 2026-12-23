"""One-off: do parties get bot games? Is Wyatt's own check right?"""
import json, random, collections as C, urllib.parse, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from brawl_collect import API, CTX, get, load_key
key = load_key()
def st(path):
    try:
        with urllib.request.urlopen(urllib.request.Request(API + path, headers={"Authorization": "Bearer " + key}), timeout=20, context=CTX) as f: return 200, json.load(f)
    except urllib.error.HTTPError as e: return e.code, None
    except Exception: return 0, None
q = urllib.parse.quote
def bot(T, O):
    if sum(T) / len(T) >= 2000: return False
    r = (sum(T) / len(T) + 20) / (sum(O) / len(O) + 20)
    return (max(T) - min(T)) / (max(T) + 50) <= .25 and .85 <= r <= 1.2
def games(tag, log):
    R = []
    for it in (log or {}).get("items", []):
        bt = it.get("battle", {}); T = bt.get("teams")
        if (bt.get("type") or "").lower() != "ranked" or not T or len(T) != 2 or len(T[0]) != 3 or len(T[1]) != 3: continue
        m = next((s for s in T if any(p.get("tag") == tag for p in s)), None)
        if not m or bt.get("result") not in ("victory", "defeat"): continue
        o = T[1] if m is T[0] else T[0]; tr = lambda s: [p["brawler"].get("trophies") or 0 for p in s]
        R.append(dict(t=it["battleTime"], w=bt["result"] == "victory", mates=[p["tag"] for p in m if p["tag"] != tag], foes=[p["tag"] for p in o], et=tr(o), mt=tr(m), me=next(p["brawler"]["trophies"] for p in m if p["tag"] == tag)))
    R.sort(key=lambda r: r["t"])
    c = C.Counter(x for r in R for x in r["mates"]); n = 0
    for r in R:
        r["party"] = 1 + sum(c[x] >= 3 for x in r["mates"]); r["once"] = all(c[x] == 1 for x in r["mates"]); r["run"] = n; n = 0 if r["w"] else n + 1
        r["bot"] = bot(r["et"], r["mt"])
    return R
me = json.load(open("brawl_export.json"))["player"]["tag"]
mine = games(me, st(f"/players/{q(me)}/battlelog")[1])
print("HIS GAMES: party size, losses before, looks like bots by trophies, spread of enemy trophies, lookups")
bots = []
for r in mine:
    print(r["t"][4:13], "party", r["party"], "run", r["run"], r["bot"], r["et"], r["mt"], [st(f"/players/{q(x)}")[0] for x in r["foes"]])

print("HIS, by battle log:")
for r in mine: print(r["t"][4:13], r["run"], r["bot"], r["et"], [st(f"/players/{q(x)}/battlelog")[0] for x in r["foes"]])
seeds = list(json.load(open("peer_pool.json"))); random.Random(5).shuffle(seeds)
with ThreadPoolExecutor(12) as ex: L = list(ex.map(lambda t: (t, games(t, get(f"/players/{q(t)}/battlelog", key))), seeds[:1500]))
A = [r for _, R in L for r in R]
import statistics as S
fo = [r["foes"][0] for r in A if r["bot"]][:260] + [r["foes"][0] for r in A if not r["bot"]][:260]
with ThreadPoolExecutor(12) as ex: Z = list(ex.map(lambda t: (st(f"/players/{q(t)}/battlelog")[0], *st(f"/players/{q(t)}")), fo))
for lab, code in (("no battle log", 404), ("has a log", 200)):
    P = [p for c, s_, p in Z if c == code and p]
    print(lab, len([1 for z in Z if z[0] == code]), "profiles", len(P))
    if P:
        for k in ("trophies", "highestTrophies", "expLevel", "3vs3Victories", "soloVictories"):
            v = sorted(p.get(k) or 0 for p in P); print("  ", k, [v[int(len(v) * f)] for f in (.05, .25, .5, .75, .95)])
        print("   in a club", round(sum(bool((p.get("club") or {}).get("tag")) for p in P) / len(P), 2), "brawlers", S.median(len(p.get("brawlers") or []) for p in P))
