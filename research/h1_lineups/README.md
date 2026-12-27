# First-half rotations and projected lineup exposure — 2026-12-27

Complement to key-player-impact/prospective_tracking (which investigates shot
quality and home win probability). This is an independent H1 totals experiment.
Source dataset URLs and SHA-256 manifest: public Bill Mill NBA stats parquet
mirror already used by the key-player-impact branch. ESPNs game IDs are joined
only on NBA Eastern game date and oriented teams; official NBA event first-half
and final team scores must exactly agree with ESPN official period/final
scores. Rotation and event feed matches_box_score must be true. Every positive
elapsed first-half interval must have exactly five distinct players on each
side; stints across quarter breaks are clipped by elapsed time. No optical
tracking or player causal impact is claimed.

Reproduce from a lineups/ working directory sibling to possessions/:
```bash
# SRC = repository research/h1_lineups absolute path
python "$SRC/fetch_lineups.py"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python "$SRC/experiment_lineups.py"
PYTHONPATH="$SRC:$PYTHONPATH" python -m unittest test_lineups
```
Requires numpy, pandas, pyarrow, scipy, sklearn; use possession README to create
ESPN schedules and extracted H1 data. Source releases may be revised; manifest
locks inputs used here. All predictors use previous completed days only.
Training actual H1 minutes are retrospective exposures, potentially endogenous
to game score, fouls or injuries; no actual target-game minutes in forecast.
Official report timestamp must be at least one hour before scheduled tip and
within 24 hours; both teams listed in latest report. This is report publication
not historical receipt timestamp; missing reports are not assumed healthy.

A current reconstructed H1 baseline; B projects minutes from prior observed
lineups using status play rates fitted on earlier seasons only, proportional
redistribution capped at 24 min per player and total 120 team minutes.
C reweights only previously observed five-man lineups by status availability;
unsupported (<10% retained weight) falls back to baseline. D augments C with
regularized player-pair joint exposure effects. No invented lineup or direct
subtraction of a player's scoring average. Offensive and defensive exposures
are fit separately using sparse ridge on earlier game residuals, split baseline
between teams by pregame relative scoring efficiencies. Two fixed shrinkage
values 20/100 selected by 2025/26 MAE. 2026/27 already examined in past research,
not new prospective evidence. Oracle with realized first-half minutes is
explicit hindsight diagnostic, not feasible forecast.

Results: 2,914 verified rotational games out of 2,925, 11 failed source
verification; 1,101 training games 2024/25, 980 2025/26 dev complete-report
games, 291 replay in 2026/27. Selected B_minutes_100 on development (MAE 10.077
versus baseline 10.095). Replay B 8.930 vs 8.998, Brier .198029 vs .199119,
50 vs 51 errors >=15. Paired day-bootstrap 95% difference [-.143,+.014].
C_mix_100 replay 8.896 and D_pairs_100 8.892, unselected exploratory variants,
uncorrected intervals exclude zero but not independent confirmation.
Prior minutes redistribution error 25.29 -> B 19.99, C 21.66 on 570 matched
team-games (half the sum of absolute predicted-actual minute deviations).
A better minute forecast does not automatically produce a better point forecast.
ORL/TOR observed 96: A 109.64, B selected 109.55.

The one-off live shadow adapter freezes the selected B_minutes_100 candidate
trained only 2024/25 & 2025/26; no retraining on replay outcomes. It uses
existing fresh site H1 total and exact tip, latest official PDF published by
T-60, NBA player ID via uniquely normalized current NBA player_seasons names.
Ambiguous/unsubmitted/unsupported returns baseline exactly. Receipt after all
fetches, at least T-30; no live game. Fetch player_seasons_2027.parquet from
https://basketball-data.billmill.org/nba/stats/player_seasons/season=2027/data.parquet
first; pdftotext and frozen h1_absences report parser required. This is a
one-off prospective trial, not automatic production schedule. Evaluate with
exact game ID final first-half scores and pairwise baseline comparison.

Live receipt frozen 2026-12-27 22:09:51 UTC (23:09 Italy): 11 games, 10 supported,
one fallback unchanged (CHA–MIA incomplete NBA submission); PHI–LAC baseline
112.51 -> experimental 110.30. No actual results available at capture. Save
this exact receipt before tip; never regenerate it after outcomes. To score,
refresh source schedule/game_events/team_game_logs separately and execute
score_shadow.py --receipt <original receipt> --path <updated source directory>.
A final event ID, unchanged scheduled tip and verified PBP/final boxscore are
required. It is not a recurring scheduled process.
