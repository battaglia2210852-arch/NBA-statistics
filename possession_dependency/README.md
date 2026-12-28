# Full-possession dependency — exploratory research

Extension of the rotation dependency experiment. Reuse the validated five-season
tactical database game IDs, original pregame injury flags and the historical
I_OPPORTUNITY prediction cohort. Re-download the public possession Parquet files
and auxiliary team game logs, hash every input; reject identity, final score or
prior retained possession count discrepancies. Never use a future box score in
a prediction. Retain the I baseline on all original historical evaluation games,
including missing feature cases; this prevents a favorable sample change.

- Exact source possession lineups (both sides, five distinct players each).
  A source possession may span a substitution; this is not continuous tracking.
- Points per 100 offensive/defensive possessions, turnover possession rate,
  free-throw token possession rate, multi-shot token and no-shot rates. The
  last-possession token can describe a clock expiry, not a turnover.
  Event tokens are not FTA or observed rebounding. Use separately score-verified
  official offensive rebounds per 100 possessions if present. Pace per 48 minutes
  requires valid regulation/overtime duration, not a fixed 48-minute assumption.
- Context P: compare earlier actual lineups where every focal key appeared
  against earlier explicit Out and did not play, team/season/coach segment,
  120-day lookback, last 20 games per arm, at least 3 per arm. Normalize each
  game's outcome against opponent's 15 prior games (at least 5), then shrink
  the two-arm differences. Unobserved metrics receive no correction. Other
  simultaneous absences may confound this observational contrast.
- Lineup Q: a monthly, ridge-regularized game-team points/possession model
  weighted by possession count with own team/coach/season, opponent-season,
  venue, offensive player possession shares and defensive player possession
  shares. Only up to 400 days of earlier data; require 100 games. Project
  alternative offense and defense possession-share distributions from the
  same explicit-absence/reference arms. At least 95% player-share support.
  Additive, observational estimates; not individual causal RAPM.
- Candidate R combines both signals with turnover/free-throw/OREB/multishot/
  no-shot context. P/Q/R fit residual winner probability, margin and total
  against historical I_OPPORTUNITY using earlier OOS predictions only, at least
  200 games and 30 support-qualified games, max ±0.35 logit / ±6 points. Zero
  adjustment when unsupported. Weekly-block paired confidence intervals,
  whole cohort, key-out, season, prior 220 subset, correction-eligible groups.
- Every feature uses a two-calendar-day lag as a publication proxy. Raw
  historical source revision timestamps are not known. Coach outside six
  pilots uses a team-season proxy. This does not identify named play calls,
  nor establish a win-probability improvement in prospective operation.
- No changes to main, website, odds collection, or live shadow coefficients.
