#!/usr/bin/env python3
"""train_lw.py - nightly "results model" for the draft helper.

Fits a regularized logistic regression on recent Ranked games, from top players and from Legendary lobbies
(adding those took Legendary winners called from 56.4% to 57.3% on unseen players, Dec 22):
brawler strength, brawler x map, brawler x mode, head-to-head matchups and
teammate synergy. It is checked on the newest 15% of games (trained only on
older ones), with the sampled player's side hidden, and written to lw.json only
if the brawlers alone beat a coin flip by a clear margin there. The page blends it with its own model (weights fitted in a
backtest: about 55.5% -> 55.9% of winners called on held-out games).

Needs numpy, scipy and scikit-learn. Reads collected.json and tool/index.html.
"""
import json
import os
import random
import re
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

from store import legendary_lobby, load_store, save_json

HERE = os.path.dirname(os.path.abspath(__file__))
MC = {"gemGrab": "GG", "brawlBall": "BB", "heist": "HE", "bounty": "BO", "hotZone": "HZ", "knockout": "KO"}
C = 0.08
SCALE = {"B": 1.0, "M": 0.15, "D": 0.2, "H": 0.25, "S": 0.05, "P": 1.0,     # tuned on a time-split backtest
         "A": 1.0, "K": float(os.environ.get("LW_K", "0.3")), "Q": float(os.environ.get("LW_Q", "0.2"))}   # team comp: class counts per mode / per map
CLS = {}
COMP = os.environ.get("LW_COMP", "0") == "1"   # off: did not improve held-out accuracy (Dec 19 test)
DAYS = 21
CHG = {}    # brawlers whose balance changed (patch_watch.py): name -> moment. Each gets its own strength from then on.
GATE = 0.6890   # held-out log loss must beat this (coin flip is 0.6931)


def feats(g):
    f = {}

    def add(k, v):
        f[k] = f.get(k, 0) + v
    A, B, mp, md = g["w"], g["l"], g["map"], g["md"]
    # Games are found through top players' battle logs, and those players win more than average. The count of
    # sampled players on each side is a nuisance term: fitting it keeps their extra wins off their brawlers.
    if g.get("aw") is not None:
        add(("A", "x"), (g.get("aw") or 0) - (g.get("al") or 0))
    for s, T in ((1, A), (-1, B)):
        for n in T:
            add(("B", n), s)
            add(("M", n, mp), s)
            add(("D", n, md), s)
            if n in CHG and g["t"] >= CHG[n]:
                add(("P", n), s)
        if COMP and CLS:
            cnt = {}
            for n in T:
                c = CLS.get(n)
                if c:
                    cnt[c] = cnt.get(c, 0) + 1
            for c in "dtmhcas":
                b = min(cnt.get(c, 0), 2)
                add(("K", md, c, str(b)), s)
                add(("Q", mp, c, str(b)), s)
        for i in range(3):
            for j in range(i + 1, 3):
                a, b = sorted((T[i], T[j]))
                if a != b:
                    add(("S", a, b), s)
    for a in A:
        for b in B:
            if a == b:
                continue
            if a < b:
                add(("H", a, b), 1)
            else:
                add(("H", b, a), -1)
    return f


def matrix(games, idx, grow):
    rows, cols, vals, y = [], [], [], []
    r = 0
    for g in games:
        f = feats(g)
        for sign, lab in ((1, 1), (-1, 0)):
            for k, v in f.items():
                if k not in idx:
                    if not grow:
                        continue
                    idx[k] = len(idx)
                rows.append(r)
                cols.append(idx[k])
                vals.append(sign * v * SCALE[k[0]])
            y.append(lab)
            r += 1
    return sp.csr_matrix((vals, (rows, cols)), shape=(r, len(idx))), np.array(y)


def fit(games):
    idx = {}
    X, y = matrix(games, idx, True)
    m = LogisticRegression(C=C, fit_intercept=False, max_iter=3000)
    m.fit(X, y)
    return m, idx


def load_changes(since):
    """Balance changes inside the training window. On 8 planted patches this beat one strength for the whole window every
    time after a day (log loss 0.0027 better, about all there was to gain); training only on newer games was worse."""
    try:
        with open(os.path.join(HERE, "patch.json"), encoding="utf-8") as f:
            return {c["n"]: c["t"] for c in json.load(f).get("changes", []) if c["t"] > since}
    except (OSError, ValueError, KeyError):
        return {}


def main():
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(HERE, "lw.json")
    page = open(os.path.join(HERE, "tool", "index.html"), encoding="utf-8").read()
    raw = re.search(r'const RAW="([^"]*)"', page).group(1)
    low = {x.split("|")[0].lower(): x.split("|")[0] for x in raw.split(";")}
    CLS.update({x.split("|")[0]: x.split("|")[1] for x in raw.split(";")})
    nm = lambda n: low.get(n.lower(), n.title())
    since = (datetime.now(timezone.utc) - timedelta(days=DAYS)).strftime("%Y%m%dT%H%M%S")
    CHG.update(load_changes(since))
    G, seen = [], set()
    for fn in ("collected.json", "peer_ranked.json"):
        for k, g in load_store(os.path.join(HERE, fn)).items():
            if k in seen or g.get("m") not in MC or len(g.get("w", [])) != 3 or len(g.get("l", [])) != 3 or g.get("t", "") < since:
                continue  # the same game can be in both files: count it once
            if fn == "peer_ranked.json" and not legendary_lobby(g):
                continue
            seen.add(k)
            G.append({"t": g["t"], "md": MC[g["m"]], "map": g.get("map") or "", "w": [nm(x) for x in g["w"]], "l": [nm(x) for x in g["l"]],
                      "aw": g.get("aw"), "al": g.get("al"), "leg": fn == "peer_ranked.json"})
    G.sort(key=lambda g: g["t"])
    if len(G) < 5000:
        print(json.dumps({"lw": "skipped", "reason": f"only {len(G)} games"}))
        return
    cut = int(len(G) * 0.85)
    m, idx = fit(G[:cut])
    # Hide which side the sampled player was on: in a real draft nobody tells you, and knowing it alone scores
    # 0.687, which used to be enough to pass this gate with no brawler knowledge at all.
    Xv, yv = matrix([dict(g, aw=None) for g in G[cut:]], idx, False)
    p = m.predict_proba(Xv)[:, 1][0::2]
    leg = np.array([g["leg"] for g in G[cut:]])
    ll = float(-np.mean(np.log(np.clip(p, 1e-9, 1))))
    acc = float((p > 0.5).mean())
    report = {"games": len(G), "legendary_games": sum(g["leg"] for g in G), "holdout": len(G) - cut,
              "holdout_logloss": round(ll, 5), "holdout_acc": round(acc, 4)}
    for k, sel in (("acc_top", ~leg), ("acc_legendary", leg)):
        if sel.sum() >= 500:
            report[k] = round(float((p[sel] > 0.5).mean()), 4)
    if ll >= GATE:
        report["lw"] = "not shipped (did not beat the gate)"
        print(json.dumps(report))
        return
    m, idx = fit(G)
    W = {"B": {}, "M": {}, "D": {}, "H": {}, "S": {}, "K": {}, "Q": {}, "A": {}, "P": {}}
    coef = m.coef_[0]
    for k, i in idx.items():
        w = float(coef[i]) * SCALE[k[0]]
        if abs(w) < 0.004:
            continue
        key = "|".join(k[1:])
        W[k[0]][key] = round(w, 4)
    for n in CHG:      # what ships is the strength now, after the change
        W["B"][n] = round(W["B"].get(n, 0) + W["P"].get(n, 0), 4)
    if CHG:
        report["changed"] = {n: W["P"].get(n, 0) for n in CHG}
    report["anchor_effect"] = W["A"].get("x")   # log-odds per sampled top player on a side
    # What people at Wyatt's rank pick on each map: the draft look-ahead uses it to guess the other five picks.
    share = {}
    for g in G:
        if g["leg"]:
            M_ = share.setdefault(g["map"], {"n": 0, "b": {}})
            M_["n"] += 1
            for x in g["w"] + g["l"]:
                M_["b"][x] = M_["b"].get(x, 0) + 1
    share = {mp: {"n": v["n"], "b": {x: c for x, c in v["b"].items() if c >= 5}} for mp, v in share.items() if v["n"] >= 800}
    report["maps_with_legendary_picks"] = len(share)
    res = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n": len(G), "k": 3.2, "tec": 0.3125,   # tec = 1/k: the page's score is this model plus your own record
           
           "check": report, "b": W["B"], "m": W["M"], "d": W["D"], "h": W["H"], "s": W["S"], "ck": W["K"], "cq": W["Q"], "leg": share,
           "chg": {n: W["P"].get(n, 0) for n in CHG}}
    save_json(out, res)
    report["lw"] = "shipped"
    report["weights"] = {k: len(v) for k, v in W.items()}
    report["bytes"] = os.path.getsize(out)
    print(json.dumps(report))


MINGAIN = 0.003   # a mode gets numbers only if brawlers improve log loss by this much on unseen players
MAXTOP = 400000   # newest top-player ladder games to train on (keeps the nightly run short)


def ladder_model(out_path):
    """Trophy-ladder strength per brawler, mode and map, with the sampling bias taken out.

    Games come from top players (who win about 7 ladder games in 10 here) and from ordinary players found through
    Wyatt's lobbies (peer_ladder.json). Which side the sampled player was on is fitted as its own term, separately for
    the two groups and per lobby trophy band. Both groups matter: on ordinary players' lobbies the old numbers (Ranked
    strength plus a top-player map fit) gained 0.010 log loss over knowing nothing about brawlers, this gains 0.030, and
    adding Ranked strength on top gains nothing (Dec 22).

    Modes use the event's real name. The battle log reuses old names (Air Hockey comes back as brawlBall, Deathmatch as
    wipeout), but peer_ladder.json has both, so each map's real mode is known.

    A mode is listed in "ok" only if brawlers improve predictions on players the model has never seen."""
    page = open(os.path.join(HERE, "tool", "index.html"), encoding="utf-8").read()
    raw = re.search(r'const RAW="([^"]*)"', page).group(1)
    low = {x.split("|")[0].lower(): x.split("|")[0] for x in raw.split(";")}
    nm = lambda n: low.get(n.lower(), n.title())
    since = (datetime.now(timezone.utc) - timedelta(days=DAYS)).strftime("%Y%m%dT%H%M%S")
    chg = load_changes(since)
    top, peer = (load_store(os.path.join(HERE, f)) for f in ("collected_trophy.json", "peer_ladder.json"))
    em = {}
    for g in peer.values():
        if g.get("map") and g.get("em") and g.get("m") != "duels":
            em.setdefault(g["map"], {}).setdefault(g["em"], 0)
            em[g["map"]][g["em"]] += 1
    em = {mp: max(c, key=c.get) for mp, c in em.items()}
    G, DU, seen = [], [], set()
    for src, S in (("t", top), ("p", peer)):
        for k, g in S.items():
            w, l = g.get("w", []), g.get("l", [])
            if k in seen or g.get("sd") or g.get("aw") is None or g.get("t", "") < since or not w or len(w) != len(l):
                continue
            seen.add(k)
            f = lambda T: [x for x in T or [] if isinstance(x, int)]
            wt, lt = f(g.get("wt")), f(g.get("lt"))
            band = min(3, int(sum(wt + lt) / len(wt + lt)) // 500) if wt + lt else 0
            a, who = g["aw"] - g["al"], (g.get("as") or [""])[0]
            W, L = [nm(x) for x in w], [nm(x) for x in l]
            if g["m"] == "duels":
                if abs(a) == 1 and wt and lt:
                    DU.append((W, L, a, (sum(wt) / len(wt) - sum(lt) / len(lt)) / 100, who))
                continue
            mp = g.get("map") or ""
            G.append((g["t"], em.get(mp, g["m"]), mp, W, L, a, band, src, who))
    G.sort(key=lambda g: g[0])
    tops = [g for g in G if g[7] == "t"][-MAXTOP:]
    G = tops + [g for g in G if g[7] == "p"]
    rep = {"ladder_games": len(G), "from_ordinary_players": len(G) - len(tops), "duels_games": len(DU)}
    if len(G) < 8000:
        rep["ladder_model"] = "waiting for more games tagged with the sampled player's side"
        return rep

    def mat(games, idx, grow, brawlers=True):
        rows, cols, vals, y = [], [], [], []
        for r, (t, mo, mp, W, L, a, band, src, who) in enumerate(games):
            flip = r % 2 == 1   # half the rows are seen from the losing side
            A, B = (L, W) if flip else (W, L)
            s0 = -a if flip else a
            f = {("A", src): s0, ("AT", src, band): s0}
            if brawlers:
                for s, T in ((1, A), (-1, B)):
                    for n in T:
                        f[("LB", n, mo)] = f.get(("LB", n, mo), 0) + s
                        f[("LM", n, mo, mp)] = f.get(("LM", n, mo, mp), 0) + s * 0.5
                        if n in chg and t >= chg[n]:   # its balance changed: its own strength from then on
                            f[("LP", n)] = f.get(("LP", n), 0) + s
            for k, v in f.items():
                if k not in idx:
                    if not grow:
                        continue
                    idx[k] = len(idx)
                rows.append(r)
                cols.append(idx[k])
                vals.append(v)
            y.append(0 if flip else 1)
        return sp.csr_matrix((vals, (rows, cols)), shape=(len(games), len(idx))), np.array(y)

    def fit(games, brawlers=True):
        idx = {}
        X, y = mat(games, idx, True, brawlers)
        return LogisticRegression(C=0.05, fit_intercept=True, max_iter=3000).fit(X, y), idx

    def loss(p, y):
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    # Test on whole players held out, not on newer games from the same players: a model can learn a player's habits
    # and look good on their next games while knowing nothing about brawlers (that is how Duels fooled the old check).
    who = sorted({g[8] for g in G})
    random.Random(7).shuffle(who)
    fold = {p: i % 3 for i, p in enumerate(who)}
    gains, modes, tot = [], [], [0.0, 0.0]
    for k in range(3):   # every game is tested once, by a model that never saw its player
        tr, te = [g for g in G if fold[g[8]] != k], [g for g in G if fold[g[8]] == k]
        L = []
        for b in (False, True):
            m, idx = fit(tr, b)
            X, y = mat(te, idx, False, b)
            L.append(loss(m.predict_proba(X)[:, 1], y))
            tot[b] += float(L[-1].sum())
        gains.append(L[0] - L[1])
        modes += [g[1] for g in te]
    gains, modes = np.concatenate(gains), np.array(modes)
    rep["ladder_ll"] = [round(t / len(G), 5) for t in tot]
    gain = {mo: (round(float(gains[modes == mo].mean()), 4), int((modes == mo).sum())) for mo in sorted(set(modes))}
    ok = [mo for mo, (g, n) in gain.items() if n >= 800 and g >= MINGAIN]
    m, idx = fit(G)
    w = {k: float(m.coef_[0][i]) for k, i in idx.items()}
    use, mn = {}, {}
    for g in G:
        mn[g[1]] = mn.get(g[1], 0) + 1
        for x in g[3] + g[4]:
            use[(x, g[1])] = use.get((x, g[1]), 0) + 1

    def centred(W, cnt):
        """Log-odds against the average pick, so 0 means 50%."""
        n = sum(cnt[x] for x in W) or 1
        mean = sum(W[x] * cnt[x] for x in W) / n
        return {x: W[x] - mean for x in W}
    B = {}
    for mo in ok:
        cnt = {x: c for (x, y), c in use.items() if y == mo}
        for x, v in centred({x: w.get(("LB", x, mo), 0.0) + w.get(("LP", x), 0.0) for x in cnt}, cnt).items():
            if cnt[x] >= 30:
                B[x + "|" + mo] = round(v, 4)
    M = {f"{k[1]}|{k[2]}|{k[3]}": round(v * 0.5, 4) for k, v in w.items() if k[0] == "LM" and k[2] in ok and abs(v * 0.5) >= 0.01}

    # Duels: one player a side, so the sampled player's own three picks say more about the player than the brawlers.
    # Only the opponent's three are scored.
    if len(DU) >= 3000:
        br = {b: i for i, b in enumerate(sorted({x for W, Lo, *_ in DU for x in W + Lo}))}

        def dmat(R, brawlers):
            X = np.zeros((len(R), 3 + len(br)))
            for r, (W, Lo, a, gap, who_) in enumerate(R):
                gap = max(-10.0, min(10.0, gap * a))   # sampled player's trophies minus the opponent's
                X[r, 0], X[r, 1], X[r, 2] = 1, gap, abs(gap)
                if brawlers:
                    for x in (Lo if a > 0 else W):
                        X[r, 3 + br[x]] -= 1
            return X
        y = np.array([1 if r[2] > 0 else 0 for r in DU])
        ppl = sorted({r[4] for r in DU})
        g_ = []
        for k in range(5):
            h = set(random.Random(k).sample(ppl, len(ppl) // 5))
            t_ = np.array([r[4] in h for r in DU])
            ll = []
            for b in (False, True):
                X = dmat(DU, b)
                d = LogisticRegression(C=0.05, fit_intercept=False, max_iter=3000).fit(X[~t_], y[~t_])
                ll.append(loss(d.predict_proba(X[t_])[:, 1], y[t_]).mean())
            g_.append(ll[0] - ll[1])
        gain["duels"] = (round(float(np.mean(g_)), 4), len(DU))
        mn["duels"] = len(DU)
        if min(g_) > 0 and np.mean(g_) >= MINGAIN:
            d = LogisticRegression(C=0.05, fit_intercept=False, max_iter=3000).fit(dmat(DU, True), y)
            cnt = {b: 0 for b in br}
            for W, Lo, a, *_ in DU:
                for x in (Lo if a > 0 else W):
                    cnt[x] += 1
            for x, v in centred({b: float(d.coef_[0][3 + i]) for b, i in br.items()}, cnt).items():
                if cnt[x] >= 60:
                    B[x + "|duels"] = round(v, 4)
            ok.append("duels")
    rep["gain_by_mode"] = gain
    if not ok or rep["ladder_ll"][1] > rep["ladder_ll"][0] - 0.001:
        rep["ladder_model"] = "not shipped (brawlers added nothing on unseen players)"
        return rep
    save_json(out_path, {"v": 2, "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n": len(G) + len(DU),
                         "ok": ok, "gain": gain, "m": M, "b": B, "mn": mn, "em": em})
    rep.update({"ladder_model": "shipped", "ok": ok, "strengths": len(B), "map_fits": len(M)})
    return rep


if __name__ == "__main__":
    main()
    if "--ladder" in sys.argv:
        print(json.dumps(ladder_model(sys.argv[sys.argv.index("--ladder") + 1])))
