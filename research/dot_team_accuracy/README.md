# Dot research: team accuracy (2026-12-29)
Research only; no production changes or additional quote API credits. Base revision `3cdd794dc398201d4ff2d278868805d3eb74d369`. Comparison is an independent reconstruction of the live team's core without absences, not the current website's actual frozen predictions. Past seasons already explored in previous studies; this is a chronological replay rather than a pristine external holdout. Use new prospective games for confirmation.

## Data and reproducibility
`bash fetch.sh` downloads the public SportsDataverse ESPN schedules/team box scores for seasons ending 2023–2027 and the existing public Billmill archived ESPN market statistics for 2026–2027 (no live Odds API). Run `python study.py`, then `python diagnose.py`, `python recency.py`, `python -m unittest test_study -v`. Dependencies: Python 3, numpy, pandas, scipy, scikit-learn, pyarrow. CSVs and Parquet inputs are not committed; the SHA-256 digests in report.json identify the run's source snapshots. Archive updates may change later downloads. Predictions are created locally. Fixed data cutoff: 2026-12-28. Non-neutral regular-season games only; score and identity verified. All features on a date constructed before any day results; fitting expanding monthly on prior dates only. No historical actual-roster proxies that would not be known before tipoff.

## Tests
- CORE: ELO, rolling offense/defense, back-to-back, reconstructed without absences.
- POS_EFF: add estimated possessions per 48 minutes and opponent-adjusted efficiency.
- FOUR_FACTORS: also add opponent-adjusted effective FG%, turnover possessions, offensive rebound and FTA/FGA rates. Fixed shrinkage/ridge. No hyperparameter search on test.
- RECENT180 / RECENT365: preserve core features, exponentially weight regression fit using fixed calendar-day half-lives (weights normalized); also includes fixed ridge regularization, so this is not a pure isolated effect of recency.
- CAL: freeze a two-parameter calibration of core on 2025/26 OOS forecasts, evaluate on 2026/27.
- Opening/closing markets: exact ESPN event, NBA team identity and date; paired American odds from selected archive provider, normalized reciprocal probabilities to remove margin; price timestamps unverified. These are historical opening/closing benchmarks, not contemporaneous comparisons and no evidence of real-money advantage.
- Weekly-block bootstrap paired descriptive 95% CIs, no adjustment for multiple tests. ELO and simple model state update only from earlier games.

## Outcome
5,386 valid matches (2022-10-18 to 2026-12-28), 8 excluded. 1,224 scored games in 2025/26 and 480 in 2026/27. See `report.json`, `diagnostics.json`, `recency.json` for full metrics and intervals. 3 tests pass: invariance to current-day scores; prior result changes next-day prediction; chronological training and exact market join checks.

2026/27 (480 games): CORE 63.96% / log loss 0.62840 / total MAE 14.51. POS_EFF 64.17% / 0.62977 / 14.53; FOUR_FACTORS 63.54% / 0.63055 / 14.53; RECENT180 64.38% / 0.62745 / 14.54; RECENT365 64.58% / 0.62762 / 14.53. Recency confidence intervals include zero, and candidates were worse in 2025/26. CAL 63.54% / 0.63083: no demonstrated improvement. Opening odds normalized without margin 66.88% / 0.61135 / 14.44; closing 66.67% / 0.60734 / 14.02. Closing is stronger in log loss and total errors even when binary accuracy is fractionally lower. Opening comparison is also unfavorable (2026/27 CI includes zero); thus not merely the bookmaker margin. No model promotion.

## Next
Prioritize the information gap: prospective forecast/market captures with exact timestamps and event identity, injury report changes, pregame minutes and lineup availability. Keep existing credit limits; assess only valid simultaneous pairs, record stale/missing rates and how many unique games have valid 6h/3h/60m/30m windows. Evaluate time-matched log loss/Brier and point error, separately by market, for enough new games (predefine >= 200 as initial diagnostic, assess paired weekly intervals) without picking winners from the test set. RECENT365/180 remain research candidates only. Do not mix first-half and full-game estimates or use closing market as if available earlier.
