# First-half possession research — 2026-12-27

**Shadow research only.** No production model or portfolio changes. Sportsdataverse ESPN PBP contains derived `possession_number` and `offense_team_id`; these are event-feed reconstruction, not optical tracking or independently audited official possession totals. Extractor checks final and halftime scores against ESPN schedule line scores, balances owners, and excludes missing/inconsistent games. The shot-volume proxy is retained as a sanity check.

## Reproduce

Python 3 with numpy, pandas, scipy and scikit-learn (tested numpy 2.x, pandas 2.2.3, sklearn 1.8.0). From the repository root:

```bash
ROOT="$(pwd)"
SRC="$ROOT/research/h1_possessions"
WORK="$(mktemp -d)"
cd "$WORK"
for y in 2025 2026 2027; do
  curl -fL "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_pbp/play_by_play_${y}.csv" -o "pbp${y}.csv"
  curl -fL "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_schedules/nba_schedule_${y}.csv" -o "schedule${y}.csv"
done
cp "$SRC/market_sample.json" market.json
cp "$SRC/quote_sample.json" quote_periods.json
export PYTHONPATH="$ROOT"
python "$SRC/extract_possessions.py" --through 2026-12-26
python "$SRC/experiment.py" --market market.json
python "$SRC/experiment_heads.py"
python "$SRC/probability_report.py"
python "$SRC/test_research.py"
```

The public upstream release files can change; the locked end date and included market sample define the experiment. No future games used. Team form is updated only after the whole game date. Season 2024/25 trains contextual models, season 2025/26 selects hyperparameters, season 2026/27 through Dec 26 is the initial holdout. The follow-up heads/adaptive experiment is explicitly exploratory because its 2027 period was already examined. Current baseline is reproduced from official half scores with the production formula, not a contemporaneous archived forecast; contrast with archived estimates in the 51-game market report. The archived odds do not have acquisition timestamps for most legacy rows, so comparisons are retrospective and not evidence of tradable edge.

## Results

- 2,925 accepted games: 1,231 + 1,229 + 465. 341 2027 games common to the current-season model and new candidates.
- On those 341: current 9.135 MAE; possession model 9.207; selected context ridge 9.198. Paired day-block bootstrap confidence intervals include zero. No primary model change recommended.
- Exploratory adaptive possession model selected on 2026: 9.047 vs 9.135 current on 2027; improvement small, requires new prospective test. Adaptive context variant 9.004, but not the selected variant.
- 51 archived same-line Brier: current .24729, market .24768, possessions .24566, selected context .24488. Legacy odds capture timestamps unavailable; small sample, not proof.
- TOR @ ORL (2026-12-26): predicted 48.23 possessions/team vs 49 actual; predicted mean efficiency 1.136 vs 0.980 realized. Predicted total 109.60 vs 96 actual. Orlando eFG 40.0% versus 54.4% prior 20, turnovers 14 vs 7.4. The error decomposes into +1.74 pace points and -15.34 efficiency points.

Next: validate pre-tip efficiency features (lineups, role/availability, shot quality and turnover pressure) without hindsight. Preserve the current production predictor and retain separate probability benchmarking. Do not select solely on the 51 archived games.
