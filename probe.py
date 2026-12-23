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
seeds = list(json.load(open("peer_pool.json"))); random.Random(3).shuffle(seeds)
with ThreadPoolExecutor(12) as ex: L = list(ex.map(lambda t: (t, games(t, get(f"/players/{q(t)}/battlelog", key))), seeds[:9000]))
A = [r for _, R in L for r in R]
print("logs", len(L), "games", len(A))
s = [f for r in A if r["bot"] for f in r["foes"][:1]][:150]
with ThreadPoolExecutor(12) as ex: z = list(ex.map(lambda t: (st(f"/players/{q(t)}")[0], st(f"/players/{q(t)}/battlelog")[0]), s))
print("(player page, battle log) status for likely bots", C.Counter(z))
for lab, f in (("solo", lambda r: r["party"] == 1 and r["once"]), ("duo", lambda r: r["party"] == 2), ("trio", lambda r: r["party"] == 3)):
    for lo, hi in ((250, 1000), (1000, 2000)):
        out = []
        for k in range(5):
            x = [r for r in A if f(r) and lo <= r["me"] < hi and min(r["run"], 4) == k]
            out.append(f"{len(x)}: {sum(r['bot'] for r in x) / max(1, len(x)):.3f}")
        print(lab, lo, out)
