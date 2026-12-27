# H1 probability distribution models — 2026-12-27

Research only, no production deployment. Uses the same 2,925 accepted games as
the possession study. 1,105 feature-ready games in 2024/25; 611 2025/26
calibration games (out-of-sample), 618 2025/26 selection games from 2026-01-16,
465 2026/27 replay games (341 with a reconstructed current baseline).
The 2026/27 sample was already inspected in prior research, so this is not
a fresh holdout. New prospective outcomes must validate any candidate.

Run from the working directory described in README.md after extraction:
```bash
pip install numpy pandas scipy scikit-learn xgboost==3.5.0
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python "$SRC/experiment_distribution.py"
PYTHONPATH="$SRC:$PYTHONPATH" python -m unittest test_research test_distribution
```

A: reconstructed current normal forecast; B: empirical standardized residual
distribution (preserves current forecast scale); C: 13 conditional quantiles
via regularized histogram gradient boosting, rearranged to avoid crossing;
D: shallow XGBoost point model and empirical out-of-sample residuals.
Model hyperparameters fixed before running; training uses only earlier
blocks. The empirical calibrators use only earlier out-of-sample residuals.
Five synthetic half-point thresholds anchored at the pregame league average
plus offsets -10,-5,0,5,10, same thresholds for all models. Events within a game
are correlated; inference uses paired day-block bootstrap. Brier and LogLoss
lower is better. CRPS integrates Brier over score thresholds 40.5–199.5.
Point forecasts are distribution medians; interval coverage uses integer
rounding. Odds not used in training. Comparison on 51 archived central lines
is retrospective and lacks reliable acquisition timestamps.

Replay (341 games): A/B/C/D MAE 9.135/9.126/9.282/9.358; Brier
.198807/.198606/.199166/.200753. D selected on development Brier but does not
improve replay. All paired Brier uncertainty intervals include zero.
Current 75%+ synthetic confidence band: mean 80.08%, observed 81.88% over
552 correlated line outcomes in 341 games. Current 80% interval coverage
84.16% (not evidence of universally too-narrow dispersion). These outcomes
are not a test of selected bookmaker offers. On 51 archived central lines,
A mean absolute market probability gap 7.76pp, 15 >=10pp; B 8.02pp/17,
C 10.40pp/22, D 8.40pp/20. On A's 15 large deviations, the direction with
higher model probability averaged 64.5% vs market 50.2%; observed 60% (9/15).
Sample very small; cannot infer stable calibration in this subgroup.
ORL/TOR observed 96, all models still predicted a median around 109–110;
probability Over 100.5 between 75.8% and 80.2%. No model solves the efficiency
surprise. No lineup or injury inputs in these experiments.

Eight unit tests pass (three existing plus five distribution invariants).
Next priority: timestamped pretip snapshots with confirmed roster status,
model/market probability on exactly the same line, and data freshness;
diagnose disagreement conditional on market gap in a prospective sample.
