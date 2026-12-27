# NBA Inside the Game research, 2026-12-27

## Evidence and scope

Official NBA public tables were opened without signing in and captured through the rendered browser UI. For each of 2025-26 and 2026-27 regular seasons, Player Ball Screens was configured as Offense / Totals / All pages, and Player Gravity as All pages. The 2026-27 data is a partial season. The official NBA video player for JJ Redick's Coaches Corner returned `DRM_NO_KEY_SYSTEM (4-74-2006)` after the advert; no protected media was downloaded, no episodes were watched or transcribed. Fourteen public episode descriptions are indexed in `coach_sources.json` solely as scouting hypotheses, not observed plays. Coach assignments refer to the publication dates.

The source is https://www.nba.com/inside-the-game, with methodology https://www.nba.com/news/intro-to-gravity-stat-nba-2025 and https://www.nba.com/news/measuring-the-impact-of-ball-screens-with-aws-machine-learning (published 2026-12-17 for ball screens). Public game Blueprint reports are another candidate; selected sets are not an exhaustive playbook. Raw, date-stamped browser snapshots are retained separately in a private data archive, not added to the public repository. Source URLs and SHA-256 hashes appear in the report.

## Reproduce

From repository root, extract the 4 JSON snapshots into a local folder:

```bash
python -m unittest discover -s nba_inside_game -v
python nba_inside_game/study.py --snapshots /path/to/snapshots --out /tmp/inside-game-full-report.json
```

The report matches two ball handlers with the same screener and defense coverage (or two screeners with the same ball handler). Minimum 20 recorded possessions for each member per cell; common-support weight = min of the two counts. No causal identification: other players, opponent, game context, selection and pace remain confounded. Coverage rows and aggregate ALL rows are never added together; a possession can have multiple screens, so pair-level possession sums and overlap weights aren't independently observed unique team possessions. PPP is rounded at source.

These are season totals, not a game-by-game history. A date-only 2026-12-27 collection must never enter a prediction before 2026-12-28, and actual automated collection with precise timestamps, lineup/injury status and per-game observations is still needed. The 2025-26 table was acquired on 2026-12-27, not as of each 2025-26 game. Treat missing Gravity as unknown. Do not equate role volume with a team's key player ranking. No results estimate improvement in predictive accuracy. No production changes, no model coefficients, no market probabilities.

The compact repository report retains all matched role comparisons (summary), full Lakers strata and sensitivity; the full report is reproducible with the private archive.
