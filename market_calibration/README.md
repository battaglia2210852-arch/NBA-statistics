# Possession-market calibration — exploratory closing-price replay

No extra odds API consumption, no production or live-shadow changes. Reuse artifacts
from 52383957443 (possession P) and 51784428775 (closing-market archive).
The historical I and P series are not the probabilities published by the current
website. Original source quote timestamp is unverified: **closing-only benchmark**,
not a matched-time comparison or evidence that these prices could have been obtained
earlier. Exact ESPN ID, date, home/away orientation, season and final score check.
Reject duplicated market IDs, missing/invalid American sides, implausible overround
(outside -10% to +30%), and unsupported providers. Both sides come from the same
fixed-priority archive row. Normalize reciprocal decimal prices to sum to one.
Report missing coverage, do not impute quotes.

Predefined gap is abs(raw I minus no-vig market); large >=10 pp, very large >=15 pp.
Report all, fixed gap buckets, key out, cross of key out and gap, P-eligible,
P-eligible plus gap, and favorite disagreement. Never select on winning outcomes.
Measure accuracy, log loss, Brier, mean bias, calibration bins and descriptive ECE.
Weekly paired block-bootstrap 95% intervals (>=5 distinct weeks), no multiple-test
adjustment; gaps and small support groups are exploratory.

Fixed variants:
- I/P/market raw; each independently logistic recalibrated with shrinkage.
- MARKET_I, MARKET_P: logit market intercept/slope plus nonnegative bounded
  weight on model-minus-market logit disagreement.
- MARKET_I_PLUS_PDELTA: same MARKET_I design plus signed P-minus-I logit residual,
  assessing incremental possession information conditional on market and I.
  Regularization centers market slope at 1, all other coefficients at 0.
  Fixed bounds/penalties; no tuning. Train to outcomes, not bookmaker agreement.

Primary evaluation: all 2026/27 matched games, coefficients **frozen** from
2025/26 outcomes at least two days earlier than first test date. Also 2025/26
expanding-month diagnostic with minimum 200 previous matches and two-day lag,
and raw matched all dates. No evaluation outcome used in its coefficient fit.
Underlying models/holdout have already been explored, so results are not fresh
independent validation. Test P-vs-I raw, P_CAL-vs-I_CAL, MARKET_P-vs-MARKET_I,
incremental MARKET_I_PLUS_PDELTA-vs-MARKET_I and all against raw market. A better
threshold accuracy does not establish probability gains. The market-based models
could only be applied prospectively using quotes actually observed before freeze;
no deployment, profit, CLV or time-of-day conclusions are authorized here.

Artifact stores derived forecast probabilities, source digests, calibration
coefficients/bins, grouped scores and confidence intervals, no raw odds archive.
