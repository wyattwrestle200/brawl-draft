# Brawl Draft Helper: notes for whoever works on this next

Wyatt's Brawl Stars tool: a Ranked draft helper plus ladder push tools, served from GitHub Pages
(https://wyattwrestle200.github.io/brawl-draft/). Everything here runs without his computer.

## How it runs
- `.github/workflows/update.yml` runs every 30 min and queues its own next run (GitHub's cron is unreliable).
  Steps: `brawl_sync.py` (his account, rank, rotation) → `brawl_collect.py` (top players' battle logs) →
  nightly `train_lw.py` (07:00 UTC) → `tool/build.py --data data.json` → Pages deploy.
- `.github/workflows/deploy-page.yml` republishes `tool/index.html` + `tool/pwa/*` within a minute of a push.
- API calls go through the RoyaleAPI proxy (`bsproxy.royaleapi.dev`) with the `BS_KEY` secret (key whitelisted for
  45.79.218.79). Never print, log or commit the key.
- Collected data lives on the `state` branch (single commit, force-pushed each run). Not in `main`.
- GitHub is the only home now. The old Claude artifact version is retired: don't update it (Wyatt, Dec 20).
- The page is one big `tool/index.html`. Before pushing, syntax-check every `<script>` with `new Function(...)`.

## Lessons (mistakes already made once; check for them in any new feature)
1. **Sampling bias.** Every game is found through a top player's battle log. Their side wins ~60% in Ranked and
   ~90% on the trophy ladder (ladder matches by brawler trophies, not skill). So raw win rates measure *who top
   players use* versus *who their opponents use*. Raw ladder win rates are close to useless: Edgar showed 34% on
   ladder, Vince 72%. Anything built on collected games must remove this: the collector records `aw`/`al` (sampled
   players on the winning / losing side); `train_lw.py` fits it as a covariate; `build.py` corrects Ranked counts once
   enough tagged games exist; the ladder model (`--ladder`, `lm.json`) fits it out of ladder map fits.
2. **Showdown rows are only the sampled player's own placement** (all "anchors"), so top-half rates are inflated
   uniformly (~67%). Compare brawlers to that mean, never to 50%.
3. **Streak bonuses.** Sampled players win long streaks, so medians of their trophy gains are inflated. Use the
   most common value per trophy bin.
4. **New brawlers at low trophies** face weak opponents on ladder. Don't take brawler strength from ladder.
5. **Small samples.** Personal records are blended with 40 games of "average"; a ladder game counts 0.3 of a Ranked
   game. 1-2 should barely move anything; 12-57 should.
6. **Test before shipping model changes** on held-out games split by time (newest games as the test set). Team
   comp features were tested and failed, so they're off. Old Worlds data hurt Season 52 predictions, so it's off.
7. **Modes without a Ranked version** (Search & Destroy, Air Hockey, etc.) have no reliable numbers. Say so. The one
   exception: once a mode has 3,000+ anchor-tagged ladder games, the ladder model's centred brawler×mode strength
   (`lm.json` `b`, `mn`) is used at half strength (this is how Duels gets numbers). Duels trophy changes aren't measured,
   so Duels is left out of per-game trophy maths (Best pushes, Prestige tracker).
8. **Rare picks look better than they are**: few games, mostly played by specialists in spots that suit them
   (Jacky 57-28 in Ranked Gem Grab from 85 games). Shrink small samples hard toward average.
9. Check numbers that look too good (a 65% or 72% win rate is a red flag) against raw counts before trusting them.

10. **The top player's edge depends on lobby trophies** (bigger in low-trophy lobbies). The ladder model fits it per
   500-trophy band (`AT` features), on top of the overall anchor term.
11. **Duels** battles have `players` (one per side, each with `brawlers`), not `teams`. The collector stores the three
   brawlers per side as `w`/`l`; trophy changes aren't stored for Duels. Your Duels games go to `rk.du`, kept apart
   from 3v3 records.

12. **The rotation feed can name the wrong mode** (Dec 20: it listed Tag Team where Duels was running). `build.py`
   relabels an event as Duels when the last 3 hours of games on its map are Duels. Also, the battle log reuses old
   mode names for newer modes (Air Hockey comes back as brawlBall, Present Plunder as trophyThieves, Brawl Arena as
   siege, deathmatch as wipeout), so mode-level ladder counts carry some of those games. Map-level numbers don't.

13. **Meta tab, Ranked: top players** uses actual win rates in top players' Ranked games, shrunk hard (1,000 games
   overall, 600 per mode), not the results model: the model strips out matchups, so counter-picks looked worse than
   they play (Piper was F in Bounty; raw she's ~50%). Ranked anchor edge is small (55/45 on Dec 20) and evenly spread,
   so no correction. Raw tiers matched the stats sites per mode (KO: Mr. P, Brock, Pearl, Edgar; HZ: Chuck, Juju,
   Hank, Bo). Bea is S there on purpose: 55% over ~4,000 top-player games, steady every week; community lists rate
   her low. That's a pro-lobby number; "niche" flags strong brawlers in under 4% of games. Solo Showdown is rough
   (lesson 2). Other modes: no tiers (lesson 7).

14. **Players like you** (`peer_collect.py`, every run): snowball sampling from Wyatt's own lobbies, so the sampled
   players aren't chosen for winning. Stores `peer_ranked.json` (every player's rank: in a Ranked battle, brawler
   "trophies" is the rank 1-22), `peer_ladder.json`, `peer_pool.json`. `build.py` summarises them as `D.peer`; the
   Meta tab's "Ranked: Legendary" (lobbies with 4+ of 6 Legendary, none outside 15-19) and "Ladder" views use them,
   comparing each side with its own average to cancel the sampled player's edge. Ladder also uses the last 7 days of
   top players' anchor-tagged ladder games (`ladder_top`). In both, the sampled player's own pick is left out (their
   edge is biggest on brawlers they push from low trophies; found via `ap`, or for top players the slot whose trophies
   match `ct`). Before that fix Vince showed 64.8% in ladder Knockout. If the rank values ever look like
   trophies instead of 1-22, the Legendary filter breaks: check `pool_legend` in data.json.

## Guardrails
- `build.py` writes red-flag checks to the build log and `data.json` (`checks`): extreme Ranked win rates on big
  samples, odd trophy curves, a broken map pool, model accuracy out of range, stale Ranked data. Serious ones show in
  the page header. Read them after any change.
- The Push tab grades itself against Wyatt's own ladder games ("How these numbers have done for you"). His games don't
  carry the sampling bias, so a large lasting gap means an estimate is off. (While he pushes under-trophied brawlers
  he should beat the numbers.)

## Backtest harness (not in the repo)
Rebuild the page model from games before a date and score games after it: per-game features from `pickParts`
groups, then logistic fit on the groups (current weights vs refit, drop-one checks). Dec 20 result: 56.5% of
winners on 16k Season 52 games; calibration scale 0.091 (page uses `TEC` 0.084–0.09).
