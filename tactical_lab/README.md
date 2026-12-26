# Tactical Lab — A–F
Research branch only. Six nested models evaluated on the same score-validated/known-report games with monthly expanding training, no market odds among fitting features. Base B is the previous points-only replay, not an exact reproduction of the deployed app. December 25 excluded from fitting/scoring, reported separately. Same historical holdout was examined before: even improved results must be confirmed on untouched future games.

## Feature design
- **C**: recent team pace/style proxies, coach-tenure and season-specific possession changes when the focal player sits or is absent, teammate shot efficiency excluding the player's attempts (six pilots), TDI and coverage. TDI is a provisional 30/25/20/15/10 fixed weighted rubric: creation share, negative shrunk possession delta, replacement creation gap, negative shrunk teammate FGA efficiency, adaptation loss. Missing components are omitted and coverage recorded, not silently equated to zero; prediction uses coverage-weighted TDI. Named play-types are not inferred.
- **D**: ability of non-Out candidate with highest assist share, efficiency gap (points / 2*(FGA+.44FTA)), observed assist share in prior confirmed absences, sample shrink. Candidate can be Questionable; does not encode confirmed lineup.
- **E**: consecutive archived Out reports (earliest 3 vs later), shrunk relative offense difference vs opponent prior defensive PPP, at least three games per stage for effect. Does not claim causality, nor an exact injury duration.
- **F**: opponent prior defensive possession proxies and interaction between historical change in quick-possession share and opponent's quick/long possession PPP. Not verified defensive scheme labels.
- Thirty-team dynamic ranking from prior box appearances; named coach coverage limited to six pilot teams, others team-season. Out names from archived official report at least 30 min before tipoff; historical context used only after date. Role history extends for explicitly Out players with last same-team appearance within 150 observed games; avoids losing long-term injuries simply because recent appearances vanish. No future box outcomes enter predictors.
- Feature and result files archived in Actions. Calibration, Brier, log loss, winner accuracy and margin/total MAE, paired week bootstrap and closing-market benchmark (when available). Closing quotes are a benchmark, not necessarily comparable to 30-minute forecast timing.

## Actual set-play classification
See `execution_impact/ANNOTATION.md` and sampled annotation workflow 51936486207. `annotations.py` validates reviewer, authorized reference and label; distinguishes successful scheme execution from made shot; independent reviewers' agreement/kappa, excludes conflicting labels pending reconciliation, reports frequency and PPP by condition with game-cluster intervals where supported. Quota-sampled frequencies are not population estimates. Run with:
```
python -m tactical_lab.annotations --queue annotation_queue.csv --labels completed_annotations.csv --key evaluation_key.parquet --output report.json
```
No video annotations supplied or fabricated; actual scheme-specific prediction remains blocked until complete authorized possessions are annotated and enough samples collected. Do not deploy until a separate prospective sample confirms benefit.
