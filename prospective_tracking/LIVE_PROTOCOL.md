# Production shadow validation — activated 27 December 2026

**Protocol:** production-matched-absence-v1, separate from I_OPPORTUNITY and
the retrospective V model. Baseline is the actual published production home-win
probability ph, not a reconstruction of historical model I.

- Runs at 00:15, 02:15, 04:15, 14:15, 16:15, 18:15, 20:15 and 22:15 UTC.
  GitHub cron is best effort. Manually triggered on workflow changes.
- Reads a pinned research implementation, main previsioni/*.json.gz (exact
  published date, oriented teams, start time, and source SHA), latest
  successful NBA daily tracking artifact with checked SHA256, and official
  archived NBA injury reports and schedule. No write to main production data.
- Records forecasts only >=30 min before scheduled tip, with public injury
  report published before freeze and at most 24h old. Last receipt per game
  before cutoff is selected deterministically; if schedule changed, its score
  is skipped unless the new tip matches the receipt. Partial reports remain
  observations and cannot activate a feature or train on inferred absence.
  Key identities use prior appearances, role shares and team-scoped pilot IDs.
- The matched absence feature follows the pre-registered >=3 reference games,
  >=3 matched absence games, >=30 overlapping FGA and shrinkage rules.
  History is reconstructed from currently observed snapshots, not claimed to
  be point-in-time historical forecasts. For dates before collection, coach
  labels are verified only for the six pilots; others are team-season proxies.
- Separate cold-start rule: minimum 80 prior completed frozen games and 10
  feature-supported games before a prospective ridge-regularized logistic
  offset on the PRODUCTION baseline; adjustment capped at ±0.10 logit. No
  retrofitted V/I coefficient transfer. Unsupported and cold-start forecasts
  equal baseline exactly. No automatic deployment.
- Score after genuine final scores, using exact NBA game IDs. Benchmark market
  only when timestamped paired pregame prices fall within 15 minutes of tip;
  median no-vig per book in existing odds_history, or timestamped quote
  summary fallback. Missing close stays missing.
- Gate: independent 300+ completed games and 100+ supported adjusted cases,
  >=8 weeks, positive supported log-loss result with weekly bootstrap upper
  bound <0, no overall log-loss degradation and no >2 pp accuracy degradation.
  Review before change in production.
- Write append-only, checksum-protected receipts, results, compact derived
  history, source manifests and per-game observations to nba-shadow-history.
  Git branch persists beyond artifact expiry; raw external Parquet files
  remain in 90-day daily artifacts (no raw third-party archive republished).
  Historical branch is public like the repository and does not contain
  credentials. The schedule/data source is currently season ending 2027.

First successful run 52136057552: 423 matched prior games; 69,588 matched FGA,
67,335 valid ten-player lineups; 10 frozen live forecasts, 2 observations
without fresh game-specific report; 8 of the 10 reports had rows for only one
team. No eligible correction and no outcomes at first run. See archive branch
run report. These are captured live baseline observations, not accuracy
results. More recent pre-tip executions may replace them for eventual scoring
by the deterministic last-receipt rule.
