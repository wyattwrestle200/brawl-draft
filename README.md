# Brawl Stars Draft Helper

A Ranked draft helper for Brawl Stars: bans, first picks, counters, teammate suggestions, ladder push picks and Ranked progress, built from top players' games.

**Open it:** https://wyattwrestle200.github.io/brawl-draft/

## How it stays up to date

`.github/workflows/update.yml` runs every 30 minutes on GitHub:

1. `brawl_sync.py` reads the account's brawlers, Ranked rank and the current map rotation.
2. `brawl_collect.py` pulls recent games from top players (a quick pull each run, the full set across regions four times a day).
3. `tool/build.py --data` turns that into `data.json`, which the page loads.
4. The page and `data.json` are published with GitHub Pages.

Collected games are kept on the `state` branch, replaced each run.

The Brawl Stars API only accepts keys from fixed IP addresses, so requests go through the RoyaleAPI proxy (`bsproxy.royaleapi.dev`). The key is the repository secret `BS_KEY`, made at developer.brawlstars.com with the IP `45.79.218.79`. It is never stored in the code.

To run an update by hand: Actions → Update data → Run workflow (tick "full" for the full collection).

## Voice

The mic in the Draft tab is recognized on the device (`ear/`, `tool/pwa/ear*`); no sound leaves the phone. It contains part of NVIDIA's [stt_en_conformer_ctc_small](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/stt_en_conformer_ctc_small), licensed CC BY 4.0, cut to 12 layers, converted to 8 bits and given a new output layer.
