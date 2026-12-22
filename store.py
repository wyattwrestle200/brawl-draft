"""Shared helpers for the saved game files.

The files live on the state branch, and GitHub refuses any file over 100 MB, so growth has to be bounded:
short hashed keys, a retention window, and a cap on games kept per day (the same games are always the ones kept,
so a game seen again later is treated the same way). Writes go through a temporary file, because a run that is
stopped halfway through writing would otherwise leave a broken file that every later run fails to read.
"""
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone


def gid(raw):
    """Short stable id for a game, from 'battleTime|sorted player tags'."""
    return hashlib.blake2b(raw.encode(), digest_size=8).hexdigest()


def load_store(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        S = json.load(f)
    return {(gid(k) if "|" in k else k): g for k, g in S.items()}  # older files used the full text as the key


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"))
    os.replace(tmp, path)


def prune(S, days, per_day=None, always=None):
    """Drop games older than `days`; keep at most `per_day` a day. Games where always(g) is true don't count."""
    keep = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y%m%dT%H%M%S")
    S = {k: g for k, g in S.items() if g.get("t", "") >= keep}
    if not per_day:
        return S
    by = {}
    for k, g in S.items():
        if not (always and always(g)):
            by.setdefault(g["t"][:8], []).append(k)
    for ks in by.values():
        if len(ks) > per_day:
            for k in sorted(ks)[per_day:]:
                del S[k]
    return S


def legendary_lobby(g):
    """A Ranked game at Wyatt's level: every rank known, 4+ of 6 Legendary (16-18), nobody outside 15-19."""
    r = [x for x in g.get("wt", []) + g.get("lt", []) if isinstance(x, int)]
    return len(r) == 6 and sum(16 <= x <= 18 for x in r) >= 4 and min(r) >= 15 and max(r) <= 19
