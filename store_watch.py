#!/usr/bin/env python3
"""store_watch.py - keeps an eye on the public Supercell Store page for Brawl Stars (every 6 hours).

The offers themselves only show after logging in, and Wyatt's login must never be stored here, so this reads what the page shows
everyone: the bonus for buying there, the Brawl Pass Plus head start, and the banner text. New banner lines are dated so the Shop tab
can say that something changed. If the page can't be read, the last answer is kept.

Writes store.json: {"v", "at", "bonus": 10, "pass": 30, "lines": {text: date first seen}, "new": [[text, date]]}
"""
import html
import json
import os
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone

from store import save_json

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "store.json")
URL = "https://store.supercell.com/brawlstars"
SKIP = re.compile(r"^(log in.*|learn more|support|premium support|questions about.*|chat with us!?|store specials|discover brawl stars store|[+\-]?\d+%?)$", re.I)


def read():
    req = urllib.request.Request(URL, headers={"User-Agent": "brawl-draft personal tool (github.com/wyattwrestle200/brawl-draft)", "Accept-Language": "en-US"})
    with urllib.request.urlopen(req, timeout=25) as f:
        return f.read(3_000_000).decode("utf-8", "replace")


def parse(h):
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", h, flags=re.S)
    L = [re.sub(r"\s+", " ", x).strip() for x in html.unescape(re.sub(r"<[^>]+>", "\n", t)).split("\n")]
    L = [x for x in L if x]
    a = max((i for i, x in enumerate(L) if x.lower().startswith("log in")), default=0)
    b = next((i for i, x in enumerate(L) if i > a and x == "Premium Support"), None)
    if b is None:
        return None
    part = L[a + 1:b]
    num = lambda rx: next((int(m.group(1)) for x in part if (m := re.search(rx, x, re.I))), None)
    return {"bonus": num(r"\+(\d+)% on gems"), "pass": num(r"(\d+)% instant progress") or num(r"instant (\d+)%"),
            "lines": list(dict.fromkeys(x[:160] for x in part if len(x) > 8 and not SKIP.match(x)))}


def main():
    old = {}
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            old = json.load(f)
        if "--force" not in sys.argv and time.time() - datetime.fromisoformat(old["at"]).timestamp() < 5.5 * 3600:
            print("Store page checked recently.")
            return
    now = datetime.now(timezone.utc)
    P = parse(read())
    if not P or not P["lines"] or P["bonus"] is None:
        print("::warning::The store page looks different now: keeping the last answer (store_watch.py needs a look)")
        return
    day = now.strftime("%Y-%m-%d")
    seen = old.get("lines", {})
    lines = {**seen, **{x: day for x in P["lines"] if x not in seen}}
    new = [n for n in old.get("new", []) if (now.date() - datetime.fromisoformat(n[1]).date()).days <= 5 and n[0] in P["lines"]]
    if seen:                                        # the first run only learns what's normal
        new += [[x, day] for x in P["lines"] if x not in seen]
    save_json(OUT, {"v": 1, "at": now.isoformat(timespec="seconds"), "bonus": P["bonus"], "pass": P["pass"], "lines": lines, "new": new[-6:]})
    print(f"Store page: +{P['bonus']}% bonus, {P['pass']}% pass progress, {len(P['lines'])} lines, {len(new)} new")


if __name__ == "__main__":
    main()
