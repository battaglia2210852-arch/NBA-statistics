# Automated four-model H1 shadow comparison
Protocol H1-four-way-v1. Does not write site/production forecasts, change data
pipeline or request additional Odds API credits. Separate h1-shadow-history
branch stores append-only checksummed game receipts, verified final results,
latest.json and latest.md. Workflow runs every 30 minutes during 16–05 UTC,
plus 08:05 and 12:05 UTC; dispatch on merge/manual. GitHub schedule is best effort.
Independent concurrency group. Coefficients frozen from seasons ending 2025
and 2026; no refit during prospective evaluation. B preselected on 2026 MAE;
C and D additional research challengers with alpha=100. Model archive checksum
in model_manifest.json. All four use the same published H1 mean/sd and exact
game/tip identity. No forecast after scheduled T-30; official report published
at or before T-60, not more than 24h before tip. Actual receipt time is recorded;
latest eligible receipt per game selected deterministically. Unsubmitted or
unmatched official report, missing prior rotation support or lineups with
insufficient retained exposure: affected candidate falls back to baseline,
flagged unsupported, not counted as an independent supported prediction.

A current; B proportional minute redistribution; C existing five-player
lineup mixture; D C with regularized pair-exposure effects. No future boxscore
or actual target-game rotations in inference. Public NBA rotation and event
mirror plus ESPN schedule final lines; require verified five-player intervals
and agreement of NBA PBP/H1/final team scores with ESPN final period scores.
Past Eastern game days only, prior 8–10 accepted team games.
Current published site forecast must be fresh, exact oriented fixture and tip,
historical data aged 1–2 Eastern calendar days. Source URL, acquisition time
and SHA256 preserved. Prospective model freeze uses current official PDF and
unique NBA player names; unknown identity disables the injury adjustment.

Metrics: all games and all-model-supported subset; MAE, RMSE, bias, >=15-point
errors; Brier/logloss at the five common synthetic half-point thresholds
centered on published model mean; 75%+ reliability; paired day bootstrap MAE.
Market comparison uses one exact line at receipt time, paired timestamps and
no-vig consensus by bookmaker (maximum number of books, median tie-break).
Quotes >45 minutes old, missing timestamps, or post-freeze are excluded;
pushes excluded. Not closing-line evidence or a betting recommendation.
The 300 completed /100 common-supported /56 day threshold is a review gate,
not statistical proof. No automatic promotion.

Code: python -m research.h1_shadow.runner --out <ledger>/h1_shadow.
Tests: python -m unittest research.h1_shadow.test_runner. Requires numpy,
pandas, pyarrow and pdftotext. Stops live forecast creation after season
2026/27 for explicit model review; final scoring can continue.
