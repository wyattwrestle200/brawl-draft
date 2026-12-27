#!/usr/bin/env python3
"""train_nx.py - the pick logic since Dec 27, run right after train_lw.py. Needs torch (CPU).

One model learns from Ranked rounds and real 3v3 trophy games together. On top of a strength per brawler, mode and map it gives every
brawler a short learned "style" profile, so brawlers that play alike share what is known about counters and about maps; strengths may
also change with trophies. Several copies are averaged. It ends up as the same kind of tables the page already used.

It replaces train_lw.py's tables only where it beats them on the newest rounds / on players it never saw. Results on Dec 27: see CLAUDE.md
lesson 37. If anything here fails, the old tables stay.

  lw.json: b, d, m = strength against the usual field (overall, by mode, by map); h = matchups with that average taken out; s = pairs
  lm.json: b, m = strength against the usual ladder field, real opponents only; t = how it changes per 700 trophies (0 at 1000)
"""
import json
import math
import os
import re
import time
import zlib
from collections import Counter
from datetime import datetime, timedelta, timezone

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_lw as T
from map_fx import botlike
from store import legendary_lobby, load_store, save_json

HERE = os.path.dirname(os.path.abspath(__file__))
COPIES, EPOCHS, K, KM, KS = 4, 10, 16, 4, 4
SHRINK = .95        # on unseen rounds the draft percentages were about 5% too sure of themselves
# How tightly each part is held toward 0 (tuned on a separate split, Dec 27)
LAM = dict(b=6, d=90, m=350, e=15, f=5, u=30, v=30, H=400, S=3000, q=20, bL=30, dL=90, mL=350, t1=60, t2=120, pc=12)
MAXL = 700000


class Net(nn.Module):
    def __init__(s, n, nm, nd, nc):
        super().__init__()
        z = lambda *a: nn.Parameter(torch.zeros(*a))
        r = lambda *a: nn.Parameter(torch.randn(*a) * .05)
        s.b, s.d, s.m, s.bL, s.dL, s.mL = z(n), z(n, nd), z(n, nm), z(n), z(n, nd), z(n, nm)
        s.e, s.f, s.u, s.v, s.q = r(n, KM), r(nm, KM), r(n, K), r(n, K), r(n, KS)
        s.H, s.S, s.t1, s.t2, s.c, s.lk, s.pc = z(n, n), z(n, n), z(n), z(n, nd), z(nc), z(1), z(n + 1)
        s.register_buffer("qs", torch.linspace(-1, 1, KS))

    def side(s, X, m, d, l, t, P):
        z = s.b[X] + s.d[X, d[:, None]] + s.m[X, m[:, None]] + (s.e[X] * s.f[m][:, None]).sum(-1) + s.pc[P] * (P > 0)
        z = z + l[:, None] * (s.bL[X] + s.dL[X, d[:, None]] + s.mL[X, m[:, None]]) + t[:, None] * (s.t1[X] + s.t2[X, d[:, None]])
        r = z.sum(1)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            r = r + s.S[X[:, i], X[:, j]] + s.S[X[:, j], X[:, i]]
        q = s.q[X]
        return r + .5 * ((q.sum(1) ** 2 - (q ** 2).sum(1)) * s.qs).sum(1)

    def forward(s, D, i, cov=True):
        X, Y, m, d, l, t = (D[k][i] for k in ("A", "B", "m", "d", "l", "t"))
        r = s.side(X, m, d, l, t, D["PA"][i]) - s.side(Y, m, d, l, t, D["PB"][i])
        h = (s.u[X].sum(1) * s.v[Y].sum(1) - s.u[Y].sum(1) * s.v[X].sum(1)).sum(1)
        h = h + (s.H[X[:, :, None], Y[:, None, :]] - s.H[Y[:, None, :], X[:, :, None]]).sum((1, 2))
        r = r + h * (1 + l * s.lk)
        return r + D["c"][i] @ s.c if cov else r


def fit(D, tri, n, nm, nd, seed, ep=EPOCHS, bs=4096, lr=.01):
    torch.manual_seed(seed)
    net = Net(n, nm, nd, D["c"].shape[1])
    P, tri = dict(net.named_parameters()), torch.as_tensor(tri)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr * 2, total_steps=ep * math.ceil(len(tri) / bs))
    for _ in range(ep):
        for i in torch.split(tri[torch.randperm(len(tri))], bs):
            loss = F.softplus(-net(D, i)).mean() + sum(LAM[k] * (P[k] ** 2).sum() for k in LAM) / 2 / len(tri)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


def tables(net, dm, chg):
    """Plain tables: strength on every map (Ranked, ladder), trophy slope, matchups (h[a,b] = -h[b,a]) and pairs."""
    with torch.no_grad():
        pc = torch.zeros(len(net.b))
        for i in chg:
            pc[i] = net.pc[i + 1]       # what counts is the strength now, after the change
        R = (net.b + pc)[:, None] + net.d[:, dm] + net.m + net.e @ net.f.T
        L = R + net.bL[:, None] + net.dL[:, dm] + net.mL
        H = net.u @ net.v.T + net.H
        q = net.q * net.qs
        return [x.numpy() for x in (R, L, net.t1[:, None] + net.t2[:, dm], H - H.T, net.S + net.S.T + q @ net.q.T)] + [float(net.lk)]


def mean_tables(L):
    return [np.mean([t[i] for t in L], 0) for i in range(6)]


def score(R, H, S, A, B, m):
    f = lambda X: R[X, m[:, None]].sum(1) + S[X[:, 0], X[:, 1]] + S[X[:, 0], X[:, 2]] + S[X[:, 1], X[:, 2]]
    return f(A) - f(B) + H[A[:, :, None], B[:, None, :]].sum((1, 2))


def ll(z):
    return np.logaddexp(0, -z)


def main():
    t0 = time.time()
    torch.set_num_threads(os.cpu_count() or 2)
    page = open(os.path.join(HERE, "tool", "index.html"), encoding="utf-8").read()
    raw = re.search(r'const RAW="([^"]*)"', page).group(1)
    key = lambda x: re.sub(r"[^A-Z0-9]", "", x.upper())
    names = [x.split("|")[0] for x in raw.split(";")]
    ix = {key(n): i for i, n in enumerate(names)}
    since = (datetime.now(timezone.utc) - timedelta(days=T.DAYS)).strftime("%Y%m%dT%H%M%S")
    chg = {ix[key(n)]: t for n, t in T.load_changes(since).items() if key(n) in ix}
    team = lambda X: [ix.get(key(x), -1) for x in X]

    rows, seen = [], set()      # time, ladder?, ordinary player?, mode, map, winners, losers, side covariates, trophies, sampled player
    for fn in ("collected.json", "peer_ranked.json"):
        peer = fn[0] == "p"
        for k, g in load_store(os.path.join(HERE, fn)).items():
            if k in seen or g.get("m") not in T.MC or len(g.get("w", [])) != 3 or len(g.get("l", [])) != 3 or g.get("t", "") < since or (peer and not legendary_lobby(g)):
                continue
            seen.add(k)
            a = (g.get("aw") or 0) - (g.get("al") or 0) if g.get("aw") is not None else 0
            rows.append((g["t"], 0, peer, g["m"], g.get("map") or "", team(g["w"]), team(g["l"]), {int(peer): a}, 0.0, ""))
    top, ord_ = (load_store(os.path.join(HERE, f)) for f in ("collected_trophy.json", "peer_ladder.json"))
    em = {}
    for g in ord_.values():
        if g.get("map") and g.get("em") and g.get("m") != "duels":
            em.setdefault(g["map"], Counter())[g["em"]] += 1
    em = {mp: c.most_common(1)[0][0] for mp, c in em.items()}
    lad = []
    for src, S in (("t", top), ("p", ord_)):
        for k, g in S.items():
            w, l, wt, lt = (g.get(x) or [] for x in ("w", "l", "wt", "lt"))
            if k in seen or g.get("sd") or g["m"] == "duels" or not len(w) == len(l) == len(wt) == len(lt) == 3 or g.get("t", "") < since or g.get("aw") is None:
                continue
            wt, lt, a, b = [x or 0 for x in wt], [x or 0 for x in lt], g["aw"], g["al"]
            seen.add(k)
            if (a and not b and botlike(lt, wt)) or (b and not a and botlike(wt, lt)):
                continue                # bot games have their own model (bot_model.py)
            av = sum(wt + lt) / 6
            lad.append((g["t"], 1, src == "p", em.get(g.get("map"), g["m"]), g.get("map") or "", team(w), team(l),
                        {2 + (4 if src == "p" else 0) + min(3, int(av) // 500): a - b, 10: (sum(wt) - sum(lt)) / 3000}, (av - 1000) / 700, (g.get("as") or [""])[0]))
    lad.sort(key=lambda r: r[0])
    rows = sorted((r for r in rows if -1 not in r[5] + r[6]), key=lambda r: r[0])
    lad = [r for r in lad[-MAXL:] if -1 not in r[5] + r[6]]
    nR = len(rows)
    if nR < 50000 or len(lad) < 50000:
        print(json.dumps({"nx": "skipped", "ranked": nR, "ladder": len(lad)}))
        return
    ALL = rows + lad
    modes, maps = sorted({r[3] for r in ALL}), sorted({r[4] for r in ALL})
    di, mi = {x: i for i, x in enumerate(modes)}, {x: i for i, x in enumerate(maps)}
    dm = [0] * len(maps)
    for r in ALL:
        dm[mi[r[4]]] = di[r[3]]
    c = np.zeros((len(ALL), 11), np.float32)
    for i, r in enumerate(ALL):
        for k, v in r[7].items():
            c[i, k] = v
    after = lambda j: torch.tensor([[x + 1 if x in chg and r[0] >= chg[x] else 0 for x in r[j]] for r in ALL])
    D = {"A": torch.tensor([r[5] for r in ALL]), "B": torch.tensor([r[6] for r in ALL]), "m": torch.tensor([mi[r[4]] for r in ALL]), "d": torch.tensor([di[r[3]] for r in ALL]),
         "l": torch.tensor([float(r[1]) for r in ALL]), "t": torch.tensor([float(np.clip(r[8], -1.4, 1.6)) for r in ALL]), "c": torch.tensor(c), "PA": after(5), "PB": after(6)}
    A, B, M, dm = D["A"].numpy(), D["B"].numpy(), D["m"].numpy(), np.array(dm)
    size = (len(names), len(maps), len(modes))
    rep = {"ranked": nR, "ladder": len(lad)}

    # Check 1, Ranked: the newest 15% of rounds, Legendary lobbies, against train_lw.py's model trained on the same rounds.
    cut = int(nR * .85)
    who = np.array([zlib.crc32((r[9] or str(i)).encode()) % 4 for i, r in enumerate(ALL)])
    isp = np.array([bool(r[1] and r[2] and r[9]) for r in ALL])
    held = isp & (who == 0) & (c[:, 6:10].sum(1) != 0)          # Check 2, ladder: a quarter of the ordinary players, never trained on
    early = np.array([r[0] < rows[cut][0] for r in ALL])
    tr = np.where((np.arange(len(ALL)) < cut) | ((np.arange(len(ALL)) >= nR) & early & ~held))[0]
    tb = tables(fit(D, tr, *size, 0), dm, chg)
    te = np.array([i for i in range(cut, nR) if rows[i][2]])
    G = [{"t": r[0], "md": T.MC[r[3]], "map": r[4], "w": [names[x] for x in r[5]], "l": [names[x] for x in r[6]], "aw": sum(r[7].values()) if r[7] else None, "al": 0} for r in rows]
    T.CHG.update({names[i]: t for i, t in chg.items()})
    m_, idx = T.fit(G[:cut])
    X_, _ = T.matrix([dict(G[i], aw=None) for i in te], idx, False)
    old = float(ll((X_ @ m_.coef_[0])[0::2]).mean())
    z = score(tb[0], tb[3], tb[4], A[te], B[te], M[te])
    new = float(ll(z).mean())
    rep["ranked_ll"] = {"old": round(old, 5), "new": round(new, 5), "winners_called": round(float((z > 0).mean()), 4), "rounds": len(te)}
    okR = new < old - 1e-4

    lt_ = np.where(held)[0]
    p_ = os.path.join(HERE, "lm.json")
    lm = json.load(open(p_, encoding="utf-8")) if os.path.exists(p_) else {"ok": [], "b": {}, "m": {}}
    zo = np.zeros((len(names), len(maps)))
    for mp, j in mi.items():
        for i, n in enumerate(names):
            zo[i, j] = lm["b"].get(f"{n}|{modes[dm[j]]}", 0) + lm["m"].get(f"{n}|{modes[dm[j]]}|{mp}", 0)
    tL = tb[1]
    zn = score(tL, tb[3] * (1 + tb[5]), tb[4], A[lt_], B[lt_], M[lt_]) + D["t"].numpy()[lt_] * (tb[2][A[lt_], M[lt_][:, None]].sum(1) - tb[2][B[lt_], M[lt_][:, None]].sum(1))
    zc = zo[A[lt_], M[lt_][:, None]].sum(1) - zo[B[lt_], M[lt_][:, None]].sum(1)
    from sklearn.linear_model import LogisticRegression
    f_ = np.where(np.arange(len(lt_)) % 2, 1, -1)

    def adj(x):         # refit what is known about the lobby, so only brawler knowledge is compared
        X = np.c_[c[lt_], x] if x is not None else c[lt_]
        m = LogisticRegression(C=10, fit_intercept=False, max_iter=500).fit(X * f_[:, None], f_ > 0)
        return float(ll(X @ m.coef_[0]).mean())
    rep["ladder_ll"] = {"nothing": round(adj(None), 5), "old": round(adj(zc), 5), "new": round(adj(zn), 5), "games": len(lt_)}
    # The old model has already trained on these players, so it gets a head start here. On equal terms the new one won clearly (lesson 37).
    okL = rep["ladder_ll"]["new"] < rep["ladder_ll"]["old"] + .001
    rep["check_seconds"] = int(time.time() - t0)
    if not (okR or okL):
        rep["nx"] = "not shipped"
        print(json.dumps(rep))
        return

    tb = mean_tables([tables(fit(D, np.arange(len(ALL)), *size, s), dm, chg) for s in range(COPIES)])
    R, L, TR, H, S, lk = tb
    n = len(names)

    def shares(idx_, j=None, base=None, k=0):
        q = np.bincount(np.r_[A[idx_].ravel(), B[idx_].ravel()], minlength=n).astype(float)
        return (q + (k * base if base is not None else 0)) / max(1, q.sum() + k)
    if okR:
        leg = np.array([i for i in range(nR) if rows[i][2]])
        q = shares(leg)
        # Take the average matchup and pairing out of h and s and put it into strength: a finished draft scores exactly the same, but
        # "strength" now means strength against what people actually pick, and a matchup means better or worse than that.
        r, s_ = H @ q, S @ q
        s0 = float(q @ s_)
        Hc, Sc = H - r[:, None] + r[None], S - s_[:, None] - s_[None] + s0
        Rc = R + 3 * r[:, None] + 2 * s_[:, None]
        Rc, Hc, Sc = SHRINK * Rc, SHRINK * Hc, SHRINK * Sc
        rm = sorted({M[i] for i in leg})
        cnt = Counter(int(M[i]) for i in leg)
        Rc = Rc - np.array([shares(leg[M[leg] == j], base=q, k=300) @ Rc[:, j] if cnt.get(j) else 0 for j in range(len(maps))])
        wt = np.array([cnt[j] for j in rm], float)
        b = (Rc[:, rm] * wt).sum(1) / wt.sum()
        out = json.load(open(os.path.join(HERE, "lw.json"), encoding="utf-8"))
        W = {"b": {}, "d": {}, "m": {}, "h": {}, "s": {}}
        md = {j: T.MC.get(modes[dm[j]]) for j in rm}
        for i, nm in enumerate(names):
            if q[i] == 0:
                continue
            W["b"][nm] = round(float(b[i]), 4)
            for mo in set(md.values()):
                js = [j for j in rm if md[j] == mo]
                dv = float((Rc[i, js] * [cnt[j] for j in js]).sum() / sum(cnt[j] for j in js) - b[i])
                W["d"][f"{nm}|{mo}"] = round(dv, 4)
                for j in js:
                    W["m"][f"{nm}|{maps[j]}"] = round(float(Rc[i, j] - b[i] - dv), 4)
        for i in range(n):
            for j in range(n):
                if i != j and names[i] < names[j] and q[i] and q[j]:
                    if abs(Hc[i, j]) >= .004:
                        W["h"][f"{names[i]}|{names[j]}"] = round(float(Hc[i, j]), 3)
                    if abs(Sc[i, j]) >= .004:
                        W["s"][f"{names[i]}|{names[j]}"] = round(float(Sc[i, j]), 3)
        out.update(W, nx=1, n=nR, at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        out["check"].update({"holdout_logloss": round(new, 5), "acc_legendary": rep["ranked_ll"]["winners_called"], "old_logloss": round(old, 5)})
        save_json(os.path.join(HERE, "lw.json"), out)
    if okL:
        li = np.arange(nR, len(ALL))
        q0 = shares(li)
        lm["t"], Hl = {}, H * (1 + lk)
        per = Counter(M[li].tolist())
        for mo in modes:
            js = [j for j in per if modes[dm[j]] == mo]
            if not js or sum(per[j] for j in js) < 800:
                continue            # too few games here: the old numbers for this mode stay
            for x in ("b", "m"):
                lm[x] = {k: v for k, v in lm[x].items() if k.split("|")[1] != mo}
            C_, TC = {}, {}
            for j in js:
                qj = shares(li[M[li] == j], base=q0, k=300)
                v = L[:, j] + 3 * Hl @ qj + 2 * S @ qj
                C_[j], TC[j] = v - qj @ v, TR[:, j] - qj @ TR[:, j]
            w = np.array([per[j] for j in js], float)
            bv, tv = sum(C_[j] * per[j] for j in js) / w.sum(), sum(TC[j] * per[j] for j in js) / w.sum()
            for i, nm in enumerate(names):
                if q0[i] == 0:
                    continue
                lm["b"][f"{nm}|{mo}"], lm["t"][f"{nm}|{mo}"] = round(float(bv[i]), 4), round(float(tv[i]), 4)
                for j in js:
                    x = float(C_[j][i] - bv[i])
                    if abs(x) >= .01:
                        lm["m"][f"{nm}|{mo}|{maps[j]}"] = round(x, 4)
            if mo not in lm["ok"] and sum(per[j] for j in js) >= 1500:
                lm["ok"].append(mo)
        lm.update(nx=1, at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        save_json(p_, lm)
    rep.update({"nx": "shipped", "draft": okR, "push": okL, "seconds": int(time.time() - t0)})
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
