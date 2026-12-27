# Pre-tip information audit
Research/data-quality only. The existing prediction formula, training data and
site rendering are not changed. The audit is run by the existing NBA update
workflow after generating docs/index.html. It reuses existing Odds API data
(no API requests in the auditor). PDF text extraction uses pdftotext.

- ESPN scoreboard: exact event ID, confirmed pre-game state and scheduled UTC tip.
- ESPN team rosters: ID-based roster membership, source timestamp and acquisition.
- Official NBA injury report: latest published PDF at/before capture, matchup and
  NBA Eastern calendar date, report time from PDF header, URL and SHA-256.
- ESPN injury status: team ID and athlete ID parsed from source identifier or
  player links. Official PDF names are matched only to unique current roster
  names. Unmatched and conflicting records stay unresolved. No unlisted player
  is labeled confirmed available; roster membership is not a starting lineup.
- Odds: only same exact line, both sides, bookmaker, source updated time and
  receipt time; pretip timestamp ordering; max source age 45 minutes. Untimed
  cache is retained in the site but excluded from the research comparison.
- A game snapshot is written only while scheduled tip is still in the future
  and ESPN reported "pre"; no result or live odds is read. A gzip snapshot and
  latest compact audit are persisted in prematch_history. Checkpoints select
  the latest observation at/before T-24h, T-6h, T-1h, T-15m subject to explicit
  tolerances; missed checkpoints are null, never backfilled from later data.
- The source freshness windows (rosters/ESPN 45 minutes, NBA report 120 minutes,
  odds 45 minutes) are initial conservative research parameters, not validated
  estimates of availability. The report flags gaps and conflicts, does not
  arbitrarily adjust expected points based on them.

The Odds API free-budget policy is changed from a bundled H1/H2 request to
H1-first (one credit), before optional H2/props/alternate totals. Existing
daily allowance and reserve are retained; cached untimestamped H1 becomes
eligible for refresh with 90-minute failed-attempt backoff. Valid H1 is never
overwritten by an empty/untimestamped response. No budget or plan upgrade.
Not all games can be covered given the API quota; no guarantee of exact
checkpoint capture due to schedule delays and provider availability.

Live audit on 2026-12-27 21:45 UTC: 11 pretip matches, 22 roster feeds;
45 players in current rosters but not in historical site lists; 0 site players
outside the rosters; 15 raw injury status disagreements; 64 H1 price rows
without full timestamps (8 games), 3 games without H1. No fully complete
research snapshots. Some missing players are legitimately inactive or have
insufficient historical minutes. These figures are not proof of prediction
bias. Example PHI-LAC: Joel Embiid NBA Doubtful / ESPN Out; Bradley Beal,
Jordan Miller and Ariel Hukporti absent from the site's historical list, all
listed Out in the official report. NBA PDF 2026-12-27 04:30 PM ET.
