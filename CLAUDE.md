# Brawl Draft Helper: notes for whoever works on this next

Wyatt's Brawl Stars tool: a Ranked draft helper plus ladder push tools, served from GitHub Pages
(https://wyattwrestle200.github.io/brawl-draft/). Everything here runs without his computer.

## How it runs
- `.github/workflows/update.yml` runs every 30 min and queues its own next run (GitHub's cron is unreliable).
  Steps: `brawl_sync.py` (his account, rank, rotation) → `brawl_collect.py` (top players' battle logs) →
  `patch_watch.py` (balance changes) → `train_lw.py` then `train_nx.py` once a day, or right after a balance change → `peer_collect.py` (ordinary players) → `map_fx.py` (weaker lobbies by map) → `tool/build.py --data data.json` → Pages deploy.
  Full collection (every ~6 h) and training go by time since the last one (`last_full.json`, `last_train.json`), not by
  the clock: start times drift ~16 s a run and a clock window got skipped on Dec 21.
- `.github/workflows/deploy-page.yml` republishes `tool/index.html` + `tool/pwa/*` within a minute of a push.
- API calls go through the RoyaleAPI proxy (`bsproxy.royaleapi.dev`) with the `BS_KEY` secret (key whitelisted for
  45.79.218.79). Never print, log or commit the key.
- Collected data lives on the `state` branch (single commit, force-pushed each run). Not in `main`.
  GitHub refuses files over 100 MB, so `store.py` bounds them: hashed keys, retention, a per-day cap. Always write
  data files with `store.save_json` (a run stopped mid-write used to be able to corrupt the only copy).
- GitHub is the only home now. The old Claude artifact version is retired: don't update it (Wyatt, Dec 20).
- The page is one big `tool/index.html`. Before pushing, syntax-check every `<script>` with `new Function(...)`.

## Lessons (mistakes already made once; check for them in any new feature)
1. **Sampling bias.** Every game is found through a top player's battle log. Their side wins ~60% in Ranked and
   ~90% on the trophy ladder (ladder matches by brawler trophies, not skill). So raw win rates measure *who top
   players use* versus *who their opponents use*. Raw ladder win rates are close to useless: Edgar showed 34% on
   ladder, Vince 72%. Anything built on collected games must remove this: the collector records `aw`/`al` (sampled
   players on the winning / losing side); `train_lw.py` fits it as a covariate; `build.py` corrects Ranked counts once
   enough tagged games exist; the ladder model (`--ladder`, `lm.json`) fits it out of the Push numbers.
2. **Showdown rows are only the sampled player's own placement** (all "anchors"), so top-half rates are inflated
   uniformly (~67%). Compare brawlers to that mean, never to 50%.
3. **Streak bonuses.** A win pays a base (+10 under 2000) plus 1 per win in a row, up to +20. Sampled players win long
   streaks, so medians are inflated, and even the most common value was +20 in one bin (doubled Best pushes at 500-599
   until Dec 22). Use the smallest value with 5%+ of wins.
4. **New brawlers at low trophies** face weak opponents on ladder. Don't take brawler strength from ladder.
5. **Small samples.** Personal records are blended with 40 games of "average"; a ladder game counts 0.3 of a Ranked
   game. 1-2 should barely move anything; 12-57 should.
6. **Test before shipping model changes** on held-out games split by time (newest games as the test set). Team
   comp features were tested and failed, so they're off. Old Worlds data hurt Season 52 predictions, so it's off.
7. **A mode gets numbers only if brawlers improve predictions on players the model has never seen** (`lm.json` `ok`,
   `gain`). A game count is not proof: Duels passed 3,000 games on Dec 21 while its numbers were worse than nothing.
   Hold out whole players, never just newer games. Duels trophy changes aren't measured, so Duels is left out of
   per-game trophy maths (Best pushes, Prestige tracker).
8. **Rare picks look better than they are**: few games, mostly played by specialists in spots that suit them
   (Jacky 57-28 in Ranked Gem Grab from 85 games). Shrink small samples hard toward average.
9. Check numbers that look too good (a 65% or 72% win rate is a red flag) against raw counts before trusting them.

10. **The top player's edge depends on lobby trophies** (bigger in low-trophy lobbies). The ladder model fits it per
   500-trophy band (`AT` features), on top of the overall anchor term.
11. **Duels** battles have `players` (one per side, each with `brawlers`), not `teams`. The collector stores the three
   brawlers per side as `w`/`l`; trophy changes aren't stored for Duels. Your Duels games go to `rk.du`, kept apart
   from 3v3 records.

12. **The rotation feed can name the wrong mode** (Dec 20: it listed Tag Team where Duels was running). `build.py`
   relabels an event as Duels when the last 3 hours of games on its map are Duels. The battle log also reuses old mode
   names for newer modes (Air Hockey = brawlBall, Deathmatch = wipeout, Brawl Arena = siege). `peer_ladder.json` stores
   the event's real name (`em`), and the ladder model uses it for every map.

13. **The Meta tab was removed (Wyatt, Dec 20).** Its findings, for reference: tier lists from the results model
   distort counter-picks (Piper looked F in Bounty; raw ~50%), so use actual win rates, shrunk hard; Bea really is 55%
   over ~4,000 top-player Ranked games (community rates her low). Also: it declared a second `renderMeta`, which
   silently replaced the Brawlers tab's "Meta movers". Check for name clashes before adding a function to the page.

14. **Players like you** (`peer_collect.py`, every run): snowball sampling from Wyatt's own lobbies. Tested Dec 22:
   - Results model trained on top players + Legendary lobbies: 57.3% of Legendary winners on unseen players (56.4%
     before). On the page's full draft score that came to better percentages (log loss 0.6824 to 0.6809), not more
     winners called. Raising the blend weight `k` gave nothing clear, so it stays 3.2.
   - Ladder model (`ladder_model`) trained on both groups: three times the information of the old Push numbers in
     ordinary lobbies (log-loss gain 0.030 vs 0.010), also in 1000+ lobbies and on Wyatt's own games. Ranked strength
     adds nothing on top, so Push doesn't use it where the ladder model covers a mode.
   - Vince really is 57-60% there, in 1000+ lobbies too. That is not the old low-trophy artifact (lesson 4).
   - The sampled players still win 68% on ladder. Fit the side out, per group and trophy band.
15. **Duels**: score only the opponent's three brawlers. The sampled player's own picks mostly identify the player.
16. **Check a safety gate against a model that knows nothing.** The results-model gate (0.689) could be passed by the
   sampled player's side alone (0.687). The holdout now hides the side.
17. **Test on the page, not just the model.** `laTeam(A,B)-laTeam(B,A)` in the real page is what Wyatt sees.

18. **Draft score = results model + Wyatt's own record, nothing else** (Dec 22, tested part by part on 12,000 future
   rounds: model alone 0.6794 log loss, the old mix of Worlds, third-party win rates, ban rates, class rules and pick
   rates 0.6818). `modelPick`/`modelBan`; v/k is log-odds, `TEC` = 1/k. Calibrated: said 67%, 68% won. Opponents pick
   mostly by popularity at that rank (`LW.leg` shares), matchups move them only 0.5 per log-odd.
19. **Win streaks**: below 2000 trophies a win pays base + current streak on that brawler (max +10), a loss resets it,
   playing another brawler doesn't. No streak bonus from 2000 up. `streak` comes live from the account.
20. **Push autopilot** (`apPick`, `renderAP`): one target at a time. In simulation, sticking to one brawler on its best
   live map reached the first Prestige 2 in ~138 games; rotating three took 314; chasing most trophies never got there.
   Streak-chasing alone adds only ~4%. `gval` is the Gittins index. Taps update locally until the next sync.
21. **Wyatt's edge** (`myEdge`): he wins ~64% on ladder where the model expects ~51%, but ~50% in Ranked. Push adds the
   edge (replaying his games in order: said 72%, won 72%); ladder records count against his own ladder average.
22. **Ranked is best of three and the battle log lists rounds.** Group them with `rkMatches` before counting wins, streaks
   or Rank Score per win. Model percentages are per round; `bo3(p)` gives the match.
23. **Test on a 390 px phone screen.** During a live draft the answer must be on the first screen; one ranking, not three.

24. **Loss breakdown** (`realReport`, `renderReal`, Ranked tab): every real match is graded after the draft and each loss is tagged: better
   pick was there, good draft but lost, or unsavable. Suggested picks must be Power 11, played by him, and 1.5%+ of Legendary
   picks: on 13,599 rounds newer than the model (Dec 22) picks rarer than that won 47.5% when it said 48.8%, Charlie 50% when
   it said 56%. Results by mode are left out on purpose: Heist looked bad in Ranked (3-6) but he is 10-4 there on ladder. No
   tilt effect in his ladder games either (64% after a loss, 65% after a win).
25. CSS classes clash too (`.whyl` already existed). Grep for a class name before adding it.

26. **Patch watch** (`patch_watch.py`, every run, ~10 s): finds balance changes from results, since the API doesn't report them. It
   compares "won minus expected" per brawler before and after each moment in the last 6 days. No patch fell inside the
   saved data (last ones Nov 3, 11 and 12), so it was tested by planting changes in real games (Dec 22):
   - no patch, two real weeks: strongest false signal 4.3 standard errors, so the alarm is 5.0. Rounds of one match must be
     counted together and the two sources compared separately.
   - 40 planted 12-brawler patches: all caught within 18 h. 40 with 2 brawlers: 30 within 48 h; rare brawlers get missed.
   - Retraining gives each changed brawler its own strength from that moment (`P` in `train_lw.py`, `LP` in the ladder model). That
     recovered nearly all the accuracy lost. Training only on newer games was worse than doing nothing; loosening every
     brawler helped big patches a little and hurt small ones.
   - The first real patch is the real test: compare what it lists with the official notes.
   It replaced "Meta movers", which compared raw win rates and mostly showed noise.
27. The header trophy count-up kept writing the old total over fresh data. Animations must read the current value.

28. **Duels tab** (`duels_model.py` with the daily training → `duels.json`; `renderDz`, `dzTrios`). Three trios for the live map and a
   trophy range (Wyatt's idea, default 500-700), up to two brawlers locked in. Tested on 13,167 Duels, on unseen players:
   - Learn strength from the OPPONENT side only. Learning from the sampled side made Meg a top pick (31 specialists, one with 138
     games); opponents with her win no more than average. The switch also raised the own-trio signal from 4.6 to 6.5 standard errors.
   - Brawler matchups are real. Map fit is small and only probable. Play order, class and trio pairs added nothing.
   - Top brawler far above the trio's average costs ~7 points per 300 trophies in general. Wyatt is 25-13 with a big gap, so it counts half.
   - Credit a match mostly to the first two brawlers played (Pearl was third in a 6-0 run and never came out).
   - Replay of his own Duels: said 65%, won 68% over 41, but it did not rank his trios. Recheck once he has 100+.
   - Power level cost (0.1 log-odds a level) is a guess: battle logs aren't stored with power levels.

29. **The big Duels scrape** (Dec 23: `duels_scrape.py`, workflow "Duels scrape", started once a day by `update.yml` about 3 h after the map changes, or by hand; data on the `duels-data` branch:
   144,993 Duels, 88,457 players, 40k logs in 25 min at 12 workers with one failed call). `big_model` in `duels_model.py` uses it while it has
   15,000+ real games under 21 days old, else falls back to lesson 28's way. It replaces parts of lesson 28:
   - **Bots.** A third of opponents' battle logs return 404 (bots, see lesson 32). Real players beat them 88.9%, each other 50.0%. Share by trio trophies: 44% under
     500, 26% at 500-700, 1% at 1800+. Rank brawlers on real-against-real games only. The same may be true of the ladder: not checked.
   - With both players' skill, power and trophies fitted, brawler slope is 0.83 +- 0.04 on unseen players (was 0.6 +- 0.09). Sprout fell to average.
   - Power 9 instead of 11 costs 0.40 log-odds (10 points) per brawler, not 0.2. The "trophy gap" cost was mostly missing power: now 0.
   - Play order again nothing (slots worth 0.88, 0.94, 0.80 +- 0.04). Map terms nothing measurable (90% of games are one map).
   - Duels pays about +4.7 per brawler for a win and -1.6 for a loss at 500-1000, median 83 seconds a match.

30. (Replaced by lesson 52 for the mic itself; the name matching here still handles typed and dictated text.) **Voice** (Dec 23; he prefers the mic over screen sharing). `vhear`/`vcommit` fill names in while he talks and replay the sentence when the
   phone revises it; taps in between are kept. iPhone (his: 14 Plus): WebKit bug 321436 leaves the mic deaf after the first listen, so
   `webDictation` speaks first, listens one sentence at a time and never calls stop/abort. That workaround comes from reports on the bug, not
   from a test on his phone. Names: `VAL` by hand, `VSN` from a pronunciation dictionary, `S.vl` learned from his taps, `VCOM` everyday
   words never matched. 223 simulated mishearings: 65% right (was 47%), 19% more in one tap, 6% wrong (was 9%).
   Fallback: the keyboard button, which uses the phone's own dictation.
31. Patch watch's first alarm (Dec 23: Bea, Pierce, z 5.1) had no official notes behind it and Pierce slid gradually. The page only says
   "balance change" when 3+ brawlers move within 12 hours of each other. (Until Dec 27 it counted 3 in a week, so Charlie a day later set off a false alarm.)
32. **Bot games on ladder** (Dec 23: `ladder_scrape.py`, workflow "Ladder scrape", every 5 days, data on the `ladder-data` branch; `bot_model.py` →
   `bots.json`; `renderBg`, `bgNext` in Push). 18,628 ladder games with every player looked up; a player whose BATTLE LOG returns 404 is a bot. Checked on 162 of them: level 1,
   0 trophies, 0 wins, one brawler (typical real opponent: 68,000 trophies). Their player PAGE does load, so checking `/players/{tag}` finds nothing.
   - They come as a whole enemy team (3 of 3 missing, almost never 1). Real players beat them 93.5%, each other ~52%.
   - What decides it: losses in a row on ANY brawler (2 in a row: 47-58% up to 2000 trophies; right after a win: 8-21%) and trophies (56% under
     250, ~2% from 2000). Same on a second pull of 7,000 new games. Time of day: nothing. First game after 12 h+: 31% vs 13%.
   - Never test a player with the game they were found through (it is known to hold a real player).
   - Replay of his 396 ladder games: next-game chance 0.6344 log loss vs 0.6373 for the flat average. He won 37 of 48 after 2+ losses.
   - `brawl_sync.py` looks up his own opponents (`xb`/`xn` in the ladder history) from Dec 23 on. Other players' tags are never saved.
   - Parties of three get fewer: 12-14% after a win and ~38% after two losses, solo 19-23% and 54-72% (70,000 games, bots spotted by trophies).
   - His first 22 checked games had 0 bots with about 4 expected (~1 in 100 by luck). Rechecked the right way, still 0. `bgMe` scales his chance
     by his own count (10 games of "normal" added). Settled by Dec 27: 36 bots in 269 checked games (he went 35-1), 133-100 against real players.
   - Bots pick some brawlers more (Rosa, Shelly, El Primo, Nita), so raw opponent win rates lie: Rosa 23% overall, 50% when a real player has her.
     Tested taking bot games out of the ladder model (they can be spotted from trophies alone: enemy spread under 25% and the same average as
     your team, not at 2000+; 97% caught). Ratings move up to 4 points (Brock, Shelly, Piper up), top list the same, unseen real games
     0.6322 vs 0.6327 log loss, slightly worse under 500 trophies. Not worth it, so it's off.
33. **Who queues where** (Dec 24: `map_fx.py` every update → `maps.json`; `mfx`, `renderMfx` in Push). At the same brawler trophies, some maps have weaker
   players. The same player wins ~8 points more than average on Kaboom Canyon and ~4 less on Jedna, both Heist.
   - Evidence: fitted on half the players, size 1.05 and 0.93 (+-0.1) on the other half; same maps agree on different days; full size at 1200+ lobbies;
     top players get about half of it; and it matches who plays each map (r = 0.70) in separate data: 22,532 lobbies with all accounts looked up
     (`lobby_scrape.py`, by hand, `lobby-data` branch).
   - His own 438 ladder games can't confirm or deny it: log loss 0.6392 with, 0.6386 without. Look again at 1,500+.
   - Skill = mostly best Ranked rating and level, not trophies. He is better than 77% of the people met. Skill counts most in Heist, Bomb Heist, Hot Zone
     (1.2-1.3x), least in Air Hockey, Brawl Ball, Knockout (0.7-0.86x). Not used separately: the map effect already contains it.
   - Stronger accounts get stronger opponents at the same brawler trophies (slope 0.23, z 23). Could be hidden matchmaking or region and
     map habits; nothing to act on.
   - Not real or too small to use: time of day (under 1 point), games just below or above 1000 and 2000, win streaks. Weekday can't be told
     from "that day's maps" with four days of data.
   - Compare players only with themselves: raw win rates by mode mostly show who plays the mode.
34. Element ids clash too: `#pmaps` was already the map picker. Grep ids, classes and functions before adding any.
35. **The Shop tab was removed (Wyatt, Dec 28: "the tool is beginning to get a little crowded").** Its value checker and `store_watch.py` are in the git history before that day. Don't bring it back unasked.
   Rates it used, if he asks about an offer in chat (checked Dec 25): 10 coins or 10 Power Points a gem, 5.5 credits, 33 bling; buffies 149/179/199 gems; $9.99 = 170 gems. Supercell's "18x" tags count things he already owns.
   Supercell Store offers need a Supercell ID login: never store his login or a session for it. brawlnetwork.com and brawlqr.com block AI crawlers, so don't read them.
36. **Layout** (Dec 28): five tabs that fit one phone row (Draft, Duels, Push, Ranked, Brawlers), each split into sections by `SUBS`/`applySub`: mark an element `data-in="tab:section"`.
   No page should be longer than about two phone screens. A new feature goes into an existing section, folded, or replaces something; it doesn't get a new tab.
   The Draft map list folds away once a map is tapped (`QOPEN`), and the voice button sits in its heading until then (`renderFlow` moves `#vbar`).

37. **New pick logic** (Dec 27, `train_nx.py`, needs torch CPU, ~4 min; runs after `train_lw.py`, whose tables stay if it loses or fails). One model learns from Ranked rounds and
   real 3v3 trophy games together, with a 16-number style profile per brawler for matchups and strengths that change with trophies; 4 copies averaged. It
   writes the same tables as before, but `h` and `s` are relative to what people actually pick, so `b` means strength against the usual field.
   - 48,121 untouched Legendary rounds: log loss 0.6760 to 0.6743 (z 5.5), winners called 57.45% to 57.84%. About 10% more than the old model knew.
   - Draft choices, judged by a model trained on the other half of the games (7,200 positions, his Power 11s): random 47.1%, most popular 51.4%, old logic 55.4%,
     new 56.0% (+0.58 +-0.04 a round). Playing out 300 endings added nothing over one sum (`fldZ`: average matchup with the picks still to come), so the look-ahead is
     gone. "Hard to counter" is shown, not scored.
   - Rare picks aren't overrated any more (0-0.5% picks: said 44.6%, won 43.9%), so the loss breakdown uses a 0.5% limit instead of 1.5%.
   - Ladder: 51,444 games of unseen players 0.6301 to 0.6218, but mostly from matchups, which you don't know before queueing. For choosing your own brawler it's ~15% more.
   - Tried and no better: neural network on top, weighting recent games more, more copies.
38. **Push win chance** = bot chance x 0.93 + the rest x chance against real players (`pushEst`: `p` with bots, `real` without). `kitZ` = power level and Buffies,
   `myFit` = his edge on real games (bot games left out), `pAt(t)` = the same at another trophy count, used by `gamesTo`. Lists by map show `real`; Autopilot shows `p`.
   - Bots depend on power level (`bots.json` `pw`; log loss on unseen players 0.469 to 0.455): under 250 trophies ~80% on Power 1-6, 33% on Power 11. Two losses in a row on the SAME brawler at 250-999: more again.
   - Push used to ignore brawlers under Power 9. They're his fastest trophies, so "Most trophies" now looks at everything he owns; prestige goals still need Power 9.
   - Replay of 540 of his games in order: 0.6513 to 0.6433 log loss (+-0.0045). All of the gain is under 250 trophies (he won 23 of 23; old said 58%, new 71%). From 500 up the two are level.
   - The cost of a level (0.2 log-odds from 500 trophies) is partly an estimate: people who bring low levels high up are better players, so raw numbers show nothing.

39. **Pros vs the app, and the ban rule** (Dec 27). All 91 World Finals 2026 sets (Nov 20-22, brawlstats.org/en/wf; copy checked: pick and ban totals match the site) are now in `WF`, shown only, not scored.
   - The listed "pick order" is not evidence: BSC rules let teammates swap brawlers after the draft, and in the data the order is indistinguishable from shuffled (brawler by slot p = 0.54,
     last slot no better matchups than the first). There is still no real first-pick data anywhere. Don't build on it.
   - Pro favourites (Ruffs, Gus, Lumi, Byron, Gene) are below average in Ranked, and pro pick counts have no link to Ranked strength (r = -0.03). Never copy the pro meta into the score. The model still called 61% of 90 pro sets.
   - Hank as a first pick everywhere looked wrong but isn't: 1,485 unseen rounds, said 55.4%, won 56.1%, and right in bad matchups too.
   - First picks: scoring "hard to counter" higher made them worse (-0.35 +-0.10), and no better even against simulated enemies who counter much harder. Leave `fldZ` alone.
   - **Bans** (`banTops`, `banVal`, `modelBan`): a ban also takes the brawler from your own team. Points a round against no ban, 700 simulated drafts judged by the other half of the data: strongest brawler -0.27 (420 drafts),
     most popular +0.36, old rule +0.41, new rule +0.58 (+0.175 +-0.029 over the old one), best possible +0.99. Weights: counters to your likely picks 1.08 (0.45 when you pick last), strength 0.42, pairs with your picks -0.75, your own best picks -0.11.
     The simulation assumes opponents pick by popularity plus some reaction to matchups; bans can't be checked on real games, since the battle log has none.

40. **Cheaters and ban waves** (Dec 28, Wyatt's idea: "only cheaters use Bea"). He was largely right.
   - The "patch" that `patch_watch.py` flagged on Dec 21-23 (Bea, Pierce, Charlie) was most likely a ban wave, not a balance change. In Legendary+ lobbies at equal rank, Bea's picks fell 43%, Charlie's 36%, Pierce's 24%, Amber's
     18% (1st, 2nd, 3rd and 6th of 94 brawlers); Bea's edge went from +10 to +4 points, Pierce's from +2 to -2. She is still strong after it.
   - `cheat_scrape.py` (workflow "Silence scrape", by hand, ~27 min for 24,000 players, output is a 2-day artifact): a suspended account's last game sits just before the ban. 735 of 14,083 Legendary+ players seen before
     Dec 21 went silent between Dec 20 12:00 and Dec 21 19:00 UTC, with a hard stop at about 18:45 UTC on Dec 21 (128 last games in that 3 h block, 6 in the next). Normal quitting is about 0.05% per 3 h.
     Bea was in 9x, Pierce 4.5x, Charlie 4.3x as many of their last 25 games as in active players'; people who quit Dec 22-25 don't look like that (Bea 2x). With those three they won 67% of Ranked games.
   - Sharpest pattern: account level under 100 AND the three brawlers in 30%+ of games: 57% vanished (89 players); neither: 3%. Few 3v3 wins for the trophies is the strongest single sign. Cross-validated AUC 0.84.
   - Accounts with that look: 1.5% of players before, 0.7% of players first seen after. No second cut-off through Dec 25. Suspensions have been 31 days, so check again around Jan 21.
   - Going silent is a hint, never proof. Never show, save or name individual players as cheaters: 4 in 10 of the 200 best matches did NOT vanish.

41. **Dodge fingerprint** (Dec 28, second scrape `who=high`: 31,488 more players). Extra Ranked wins over the draft model grow with the number of straight-shooting enemies: accounts that vanished on Dec 20-21
   -0.5 / +2.9 / +7.0 / +10.3 points against 0 / 1 / 2 / 3 of them; active players within 0.3 of zero. Per straight shooter, resampling whole players: +7.0 +-1.5 on Bea, Pierce, Charlie, Amber, +3.4 +-0.7 on every
   other brawler, active -0.1 +-0.2, ordinary quitters -0.7 +-0.6. The straight/splash lists were written by hand before looking.
   - Still going on after the wave: accounts under level 150 with those four in 30%+ of Ranked games are 0.4% of Legendary I, 0.5% II, 1.1% III, 1.9% Masters I; +2.6 +-1.1 per straight shooter (older accounts on
     the same brawlers: +0.3 +-0.9, i.e. honest specialists).
   - Pitch for Supercell (fake shots only a cheat can see) is a private artifact, "A trap for dodge hacks". `pitch/sim.js` + `pitch/stats.js` make its numbers: full-power hack flagged in 10 matches 94%, 20 matches
     100%; 0 of 800,000 honest accounts. All simulated.
   - Wyatt's catch (Dec 28): fake shots do nothing against a hack that watches the screen. `pitch/stats2.js`: moving out of the way within 150 ms of a real shot flags full-power hacks of both kinds within
     5 matches (honest rate 13% by luck, so it must be measured, not assumed). A screen-watcher slowed to human speed passes both checks: the page says so. Which kind is common can't be told from public data.
   - Low-trophy accounts in Legendary+ lobbies: under 10,000 trophies 22% vanished, over 80,000 2%.

42. **How matchmaking behaves** (Dec 28, 18,809 ladder lobbies with all six accounts, 312,478 Ranked matches of 36,893 players, 410,669 ladder games).
   - Official: hidden MMR since Feb 2026 (wins and losses, total trophies, average brawler trophies); a team is matched on its highest member; speed before fairness off-peak; Ranked by Rank Score. Bots, underdog and streak bonuses stop at 2,000.
   - Ladder lobbies are loose: with a 500-1,000 brawler, 36% of opponents are within 300 trophies and 42% are 500+ away. Players in a lobby share brawler trophies (0.36), 3v3 wins, level and best Ranked rank (all ~0.32) about equally.
     What is known about a player explains only 15% of how good their opponents are.
   - Teams aren't balanced: the gap between them is no smaller than a random split of the same six (1.39 vs 1.17, lobbies where the player searched is about average). Favourite's chance: median 61%, 70%+ in 1 match of 5. Calibrated.
     Parties are the likely reason it is wider than random; they can't be seen in this data.
   - No forced losses. Same player, results shuffled as the control: Ranked after two wins 52.3% vs 52.6%, after two losses 49.4% vs 50.4%. Ladder 2000+: 71.4 vs 70.3 and 55.6 vs 57.6, so streaks last slightly longer than luck.
     Opponents' brawler trophies move +19 after two wins and -49 after two losses. Ranked: enemy rank moves 0.01.
   - Ranked, share of enemies at your own rank / one off: Legendary I 84/14, II 80/19, III 66/31 (10% are Masters), Masters I 58/38. Rank numbers: 16 = Legendary I, 19 = Masters I. Off-rank enemies at Legendary I: 14% at 16-24 UTC, 19% at 4-8 UTC.

43. **Hacker watch** (Dec 28, Wyatt's ask; `hacker_watch.py`, workflow "Hacker watch", started once a day by `update.yml` after 09:00 UTC, ~15 min; daily totals on the `hacker-data` branch → `hackers.json` →
   `D.hack`; `renderHw`, `drawHw` in Ranked > Hackers). Totals only: no tags, no names.
   - `look`: level under 150 and Bea/Pierce/Charlie/Amber in 30%+ of the last Ranked rounds (8+ needed), blended over fixed rank shares: 16.0 per 1,000 on Dec 20, 9.0, 4.0, 3.6, 5.9, 4.9, 4.8 on Dec 26. The pattern was learned from the wave, so part of the
     drop is built in; it fits only 83 of the 659 that vanished (13%). If cheaters change brawlers it goes blind: then update `FOUR` from the next wave and say so on the page.
   - `quiet`: no game for two full days after being seen: 2.0-2.8% on normal days, 3.4 and 4.6% on Dec 20 and 21. Needs the same lag every day (Dec 26 looked like 6% only because it was read too early).
   - `dodge`: extra wins per straight shooter for accounts under level 150, only from rounds played on the day itself. Old battle logs can't be used for past days: the logs that still show old days are mostly from people who stopped playing.
   - Dec 20-27 come from the two scrapes (`hackers_seed.json`). Dec 27 counted again by the daily job: 29 of 7,852 against 30 of 6,100.
   - `--redo` counts the newest days again. The history can't be rebuilt, so the workflow stops rather than start over if the branch can't be read.

44. **Duels trios nobody has played** (Dec 28, Wyatt's idea; scripts in `research/new_trios_*.py`, run by hand in a folder holding the state and duels-data files). 702,712 lineups from the big scrape plus the regular games: about half of the
   221,815 possible trios never appear, and 7,414 of the 22,100 he can build from Power 11s.
   - The model holds for them (players it never saw): unseen trios said 24.9 / 45.0 / 54.9 / 72.6%, won 24.6 / 44.7 / 56.2 / 72.5%. Best 3% by brawlers: said 71.2, won 71.6 (1,071 games). An "unseen" term is worth 0.0.
   - Covering the field adds nothing over the sum of strengths and matchups ("best answer to each enemy" z -0.5, "cover field" z -0.1); avoiding one big hole barely shows (z 2.8, overstated because games repeat across folds). Use it as a tie-break only.
   - Given to him (chance against real players, his levels and record): Hank/Pearl/Vince 75%, Angelo/Charlie/Pearl 76%, Charlie/Griff/Pearl 73%, Gus/Tara/Vince 70%, Janet/Rey/Sirius 72%. Not better than the best known trio (Angelo/Gale/Pearl 76%). First check (Dec 29): Hank/Pearl/Vince went 6-1; he hasn't tried the others.

45. **What Duels pays** (Dec 28, 689,924 sides with trophy changes; `pay` in `duels.json`, `dzPay`, `dzFast`). All three brawlers together: about +14 for a win and -2 to -7 for a loss up to 1,000 trophies, +13/-8 at 1,000-1,400, +8/-9 from 2,000.
   - Per match for Wyatt, best trio: about +12 with two brawlers under 250, +10 to +11 at 500-1,000, +7.7 at 1,000-1,400, +3.5 above. His real 3v3 games paid 6.1-6.5 at 500-1,000 (319 games). Both take about 2.4 minutes start to start.
   - Only fresh low-level brawlers and long win streaks beat it, so "Most trophies" still leads with those and shows the Duels trio on its own line. It adds only 4-5 a win to one brawler, so it's slow for prestige goals.
   - `brawl_sync.py` keeps his own Duels trophy changes (`chg`) from Dec 28 on. First 40 (Dec 28-29): 28-12, +7.65 a match, so the +10 to +11 above is too high for him so far.
   - Autopilot kept its first target for good, even when another brawler had become much closer (Hank with 123 games left while Najia had 34). It now switches when another needs under 60% of the games, unless he picked the target himself (`m_p2`).

46. **How few brawlers he needs in Ranked** (Dec 28, `research/main_pool*.py`: 120 simulated drafts on each of the 24 maps, scored by the page's own `recList`, half to choose, half to test). Best pick from all 52 Power 11s 59.1% a round;
   from Hank, Lou, Mr. P, Bibi, Edgar, Najia 58.9%; from his six most used (Vince, Mr. P, Edgar, Lou, Najia, Fang) 56.5%. Same gap without his own record (58.7 / 58.0 / 56.0). The model scores its own picks here, so only the gaps mean anything.
   Vince is his most used in Ranked (18 rounds, 9-9) but ranks 23rd of 52 there; he's a ladder and Duels brawler. He has no Ranked games with Bibi yet.

47. **"My six" switch** (Dec 28, Wyatt said yes; `SIX0`, `roster`, `sixBar`, `PICKC` in Draft, on by default, off in mock drafts). Picks, the map sheet and bans use the six from lesson 46; `CAND` stays the full list (grid, grading, "all my brawlers").
   A brawler outside the six shows only when it's 3+ points better (`SIXGAP`): 1 draft in 40 in 1,440 simulated ones. Win a round there: all Power 11s 59.5%, six only 59.2%, six plus that line 59.4%. He can edit the six (`S.six.l`).
   The six belong to Season 52's maps (`SIXM`): when the pool changes, the page says so. Then rerun `research/main_pool.py` and update both constants.

48. **Checking the six on real matches** (Dec 28 evening to Dec 29): 14-8 overall, Rank Score 6,000 to 6,790 (Legendary II). With the six 8-3, with others 6-5 (Vince 0-2). Too few to prove anything; keep counting.
   "Your record" on a brawler's page used to read only the games the phone happened to import and said "no games" for brawlers he had played. It now reads the full history (`RK`).

49. **What upgrades are worth** (Dec 30: `kit_scrape.py`, workflow "Kit scrape", by hand, 30 min, `kit-data` branch; then `python3 kit_model.py kit_big.json.gz lw.json` writes `kit.json`, which is committed).
   213,428 Ranked rounds, 12,322 players, each compared with themselves on other brawlers (draft strength and best trophies on the brawler taken out). Points a round:
   - Second gear +2.9 +-0.7, two instead of none +3.7 +-0.7. Full Buffie set +2.9 +-0.8, but one or two Buffies nothing clear (third one against two: +3.3 +-0.8). Hypercharge +0.8 +-0.8, second star power +0.5 +-0.7,
     second gadget 0.1 +-0.7. Placebo: a third owned gear, which does nothing in a match, +0.4 +-0.4, so it isn't just "people invest in what they're good at".
   - Knowing the brawler: +1.0 +-0.15 per doubling of its best trophies. The old draft score counted about 0.4.
   - On players not used to fit it: kit slope 0.84 and 0.58 (+-0.15), mastery 1.36 and 0.84. Kit effects are shrunk to 71%.
   - Buffies can't be told apart per brawler (split halves r = -0.5), so the old S-to-D Buffie ratings are no longer used. About 88% of the people who bring a Buffie brawler to Ranked have the full set.
   - Don't measure this on the ladder: under-geared brawlers just sit at lower trophies, and the numbers come out as nonsense. Above 1,000 trophies the ladder does agree roughly (Buffies ~+3, second gear ~+2.5).
   - Now in the draft score (`kitK`, `kitM`, relative to what the average user of that brawler has: `KWT.av`), in Push (`kitZ`) and in the upgrade guide. The six stayed the same.
50. **Upgrade guide** (Dec 30; `upList`, `rkShare`, `upChk` in Brawlers > Upgrades). Ranked list = share of drafts where it's his best pick x points. `rkShare` is a softmax over the 24 maps (`UPT`), checked against 2,880 simulated drafts
   (Mr. P 27.1 vs 27.8%, Lou 14.9 vs 15.8, Najia 14.8 vs 12.9, Hank 12.8 vs 19.8). Trophies list also counts what he brings to Duels. Levels, first gadgets and first star powers are estimates (nobody in Ranked lacks them).
   `brawl_sync.py` logs every upgrade (`upg` in `ranked_history.json`). `KT` was already a variable on the page: hence `KWT`.
51. **False ban wave** (Dec 30): the Hackers page called Dec 27 a ban wave because 5.4% stopped playing. It was the holidays: the ones who stopped played the four hacker brawlers no more than the rest (2.3% vs 1.9%), and the four's pick
   rates didn't move. A jump now needs that check too (`wave_like`, `qf`).

52. **The app's own listener** (Dec 30; Wyatt: "the mic is very buggy ... it just didn't work"). The speak-first workaround for WebKit bug 321436 was never tested on his phone and failed. The page no longer uses the browser's speech recognition
   unless there is no `getUserMedia`: `earDictation` in the page records, `tool/pwa/ear-worker.js` + `ear.wasm` (67 KB, `ear/ear.c`) + `ear.bin` (11.6 MB) turn sound into words on the phone.
   - `ear.bin` = first 12 layers of NVIDIA stt_en_conformer_ctc_small (CC BY 4.0) + a head trained on ~13,000 clips of synthetic speech (1,000 voices, noise, echo) to hear 40 sounds. Names, maps and draft words are spelled in those sounds in `ear.json`.
     Learning whole names instead of sounds needed far more data (14% right after 12 passes): don't go back to that.
   - Scores on voices from a speech program it never trained on (US accents only): single names 92% right + 3.5% one tap away, untouched test set with noise 85% + 3%, wrong name 3-4%, everyday sentences 0 false names in 75. Whole spoken draft in
     Safari's engine (Playwright WebKit) right three times out of three. Not tested: a real iPhone, a real person, the game's sound.
   - Taps on "Did you say" are kept in `S.ve` (sounds → name), so it learns how he says a name.
   - New brawler or map pool: add spellings in `ear/train/vocab.py` / `lex.py`, run `lex.py` (needs piper-tts for espeak), then `python3 ear/pack.py lex.json`. No retraining. `pack.py` also stamps `EARV`; run it after any change to ear files or phones keep the old ones.
   - `ear/build_ear.sh` rebuilds the wasm (pip install ziglang); `ear/export.py` packs weights. `ear/train/e2e*.py` play a spoken draft into the real page.
   - Only 64,000 samples (4 s) are read at a time; background talk of 9+ sounds with no "ban"/"enemy" is ignored on purpose.

53. **Duels lobbies and who to bring** (Jan 1; `seq_scrape.py`, workflow "Duels sequences", by hand, `seq-data` branch: 17,871 players' last games in order, 443,576 games; page: `DZQ`, `dzState`, `dzNowBox`, `dzNew`). Replaces parts of 28, 29 and 45.
   - **Only the trio's HIGHEST brawler matters for who you meet.** Bots carry three brawlers within ~20% of it (R2 0.996), which also spots them without a lookup (99% caught, ~5% false; always take that 5% out). Bands in `duels.json` now go by the highest brawler.
   - **Bot share by the last trophy game** (Duels or 3v3; Ranked doesn't count), 500-999: after 1 loss 47%, 2 losses ~80%, after beating a bot 46%, after beating a real player 2.5%, after a day off 48%. Lasts for hours. 2,000+ in the trio: ~2% always.
     Under 250: ~80% whatever happened, so Power 1-6 brawlers win 82% there, 95% under 100 trophies.
   - Same player against real opponents: highest brawler 1,250-1,500 -2 points, 1,750-2,000 -8, 2,000+ -12. Nothing from map, weekday, switching trio or winning a lot. "Requeue fast after a loss" looked good and was an artifact (bot lobbies fill faster).
   - Simulation: high brawlers (1,000-1,999) only right after a loss earn ~40-60% more per match with them than at random moments. Losing on purpose earns ~30% less. Don't suggest it, and no glitches.
   - **Own side was overstated 2.5x.** `b` says how tough a brawler is to face; the same people compared on different trios gain only 8 points a log-odd from it, against 20 for the enemy side. `ov` is the value of bringing it (adds a part learned only from
     those comparisons, held-out z 5.7-6.9). Map fit keeps 68%, matchups 78%, own level cost 64% (`lo`). Pairs on a team and strength by trophies did nothing: there are no secret combos.
   - Replay of his 153 Duels in order: log loss 0.5977 to 0.5922; by thirds said 65/74/80, won 65/73/80 (old said 69/76/83, won 69/76/73).
   - His own checked Duels: 2 bots in 55 where 6.5 were expected, so `dzState().f` lowers his chance (0.61). Look again later.
   - Duels results now count in Push's losing run too (`bgRun`, `bgMe`). `DZQ` and `DZN` are measured constants: rerun the sequences scrape after a matchmaking change.

54. **Masters plan** (Jan 2; Ranked > Masters plan: `renderMs`, `msSim`, `msRate`, `msMaps`, `MSP`, `msClose`; guide page `tool/pwa/masters.html`, written once, built outside the repo). His goal: Masters (8,250) for the first time, from 7,532.
   - **Season close.** Ranked stops on the third WEDNESDAY about 06:00 UTC and reopens Thursday 08:00. Seen in the logs: nothing ranked from Dec 16 06:08 to Dec 17 08:04 while trophy games went on. Sites say Jan 21; expect Jan 20, 1 AM ET. Supercell posts no date.
   - **Points** (`climb_scrape.py`, by hand, `climb-data`: 6,950 players, scores read every 25 min for 3 h). 2-0 / 2-1 / 1-2 / 0-2 at Legendary I +101/+91/-85/-96, II +98/+91/-96/-102, III +97/+88/-91/-105, Masters +93/+88/-95/-100. Break-even about 52%.
     8,250 and 6,000 catch you once (many sit exactly there), but you can fall out after that; 7,500 and 6,750 don't.
   - **Recent win rate predicts nothing at a given score.** 447 players at 7,400-7,700: next matches 53/51/51/49% after winning <45 / 45-60 / 60-75 / >75% of their last nine (slope -0.06). "Win rate by rank" from battle logs is inflated (L3 59%, Masters 62%): people are read at a peak; forward
     it is 51-52% everywhere. The first version of this plan said 95% and was wrong. So `msRate` = 150 matches at 51% plus his season. Same trap for "wins from losing drafts by rank". Of 111 near his score who never had Masters, 10 made it in three days.
   - **Pick quality is the same at every rank** (+2.4 to +3.0 points a round over the average pick; his +3.1 +-0.6). What the ranks differ in is play. Teammates half a rank above the enemy win 64%, half a rank or more below 42%.
   - **Premades** (`party_scrape.py`, `party-data`, 172,443 matches, hashed teammates): same player, same previous result: with a teammate again -1.7 +-1.0 after a win, -0.5 +-1.3 after a loss. People who always queue together win 60% vs 52%, maybe just better players.
   - No effect: hour of day (under 1 point), playing on after a loss (-0.7 +-0.6), number of brawlers used (about 8 per 10 matches at every rank).
   - His season to Jan 2: 50-38; the six 29-16, others 21-22; drafts at 50%+ 36-17, under 14-21; Hideout 9-0.
   - January patch (expected Jan 5): previews nerf Lou, Mr. P, Edgar, Vince, Surge. After it: check patch watch, rerun `research/main_pool.py`, update `SIX0`, the patch box in `renderMs` (hidden after Jan 6 UTC) and the guide's map tables and calendar.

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
winners on 16k Season 52 games; calibration scale 0.091. (Superseded Dec 22, lesson 18.)
