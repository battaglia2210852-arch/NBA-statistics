# Rotation dependency v1 (28 December 2026)

Research-only extension of the existing provisional Tactical Dependency Index
(TDI) and the I_OPPORTUNITY historical baseline. The new feature measures the
projected quality change from the actual five-man minute distribution when a
key player is explicitly absent, not a subjective 0–100 score.

- Reuses the frozen 27 December shot snapshot, matched play-by-play, verified
  substitution intervals and previously archived injury flags. Subsequent
  auxiliary-file revisions are hashed, not represented as historical as-of feeds.
- Validates the minutes denominator (48 min plus overtime), rejects overlapping
  player intervals or <95% five-player coverage, checks simultaneous opponent
  lineups for shots. Zero-minute players do not count as played.
- Weekly, ridge-regularized additive shot model (xPTS/FGA, weight = FGA) with
  offensive and defensive player terms, offensive team/coach and defensive
  team terms. A two-calendar-day lag is a publication proxy, not a provable
  archived timestamp; both incomplete and unseen player support are explicit.
- For each pregame confirmed key-player absence, compare actual rotation
  distributions in earlier games where every focal key appeared versus games
  where all were explicitly Out and did not play. Same team/coach, preceding
  60 calendar days, at most 12 games/arm, minimum 3/arm. Relative player-minute
  shifts sum to zero. Do not treat bench time as whole-game absence. Abstain
  on insufficient evidence, including less than 95% modeled player-time.
- The two signed components are delta expected offensive FGA points and
  delta expected FGA points conceded per 100 attempts, with game support
  shrinkage. They are **not** per-possession ratings, causal effects, or
  validated play-type labels. Other changes in roster, matchup, garbage time
  and coach tenure (unverified team-season proxy outside six pilots) may
  confound comparisons. Model is additive; nonlinear lineup synergy not yet
  identified. Historical minute shares are projected as proxies for future
  attempt shares. No injury-minute-return modeling here.
- Compare W_ROTATION_SAFE (±.10 logit, ±2 points caps) and X_ROTATION_WIDE
  (±.35 logit, ±6 points caps) with identical ridge residual estimates from
  earlier matches only. Require 80 prior games plus 10 support-qualified
  games for coefficient estimation; unsupported predictions equal baseline.
  No coefficient transfer into live or production; no extra odds API calls.
- Report identical old 220-game holdout (assert exact game IDs), separately
  key-out, supported and adjustment-eligible subgroups; compare Brier,
  logloss, accuracy, margin and total MAE with weekly-cluster intervals.
  This is reused exploratory validation, not independent evidence. First-half
  totals require separately validated timestamped targets and are not scored.
