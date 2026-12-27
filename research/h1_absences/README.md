# Historical pre-tip injury report study — 2026-12-27

Research only, no deployment of injury adjustments. We downloaded 159 fixed
16:30 ET daily report URLs (Jan–Apr 2026 and Oct–Dec 2026, games through
Dec 26); 158 downloaded/parsed. Source URLs and SHA-256 per PDF in
report_manifest.json. These are NBA official issue times in archived PDFs,
not historical acquisition receipts. Eligible scheduled starts >=17:30 ET.
Both teams must have a submitted section; missing sections are not "healthy".
The archive is a selected late-game sample, not all games.

Reproduce in working directories named possessions/ and absence/ as siblings:
use the possession README to create possessions/h1_possessions.json and
schedule2025.csv–schedule2027.csv. From absence/:
```bash
for y in 2025 2026 2027; do
  curl -fL "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_player_boxscores/player_box_${y}.csv" -o "player${y}.csv"
done
# SRC is the absolute directory research/h1_absences in checked-out repository.
# PYTHONPATH includes the repository root, for existing first_half baseline.
python "$SRC/fetch_reports.py"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python "$SRC/experiment_absences.py"
PYTHONPATH="$SRC:$PYTHONPATH" python -m unittest test_absences
```
Requires Python numpy/pandas/scipy/scikit-learn and pdftotext. Public upstream
data may change; compare manifest hash. The parser subset is frozen from
the production audit implementation. No user secrets or Odds API used.

Player boxscores checked against final schedule team points and at least five
participants (2,928 accepted, seven rejected). For each official listed
player use only earlier team-game boxscores, no actual game minutes in
features, no fabricated points for unmatched names. Mean recent exposure
includes games missed; this avoids subtracting a long-injured player's
per-appearance average as if the team had him in its baseline. Status
participation frequencies are diagnostic labels drawn from the final boxscore.
They are not causal player impact estimates. The E model fits status rates
only from training rotation-player records (>=10 recent expected minutes).
Ridge alpha fixed at 150; point-model correction around the current baseline.
The 2027 replay was already examined for previous studies; E is a subsequent
exploratory parsimonious model after initial results, not preregistered.

969 paired games: 360 Jan–Feb train, 307 Mar–Apr validation,
302 2026/27 exploratory replay. 9,964 matched and 988 unmatched report entries.
A current 9.151 MAE; B absence 9.316; C context 9.937; D context+absence 9.808;
E expected availability 9.169. A selected by development MAE. E paired
MAE difference 95% day-bootstrap interval [-0.059,+0.092]. D vs C interval
[-0.334,+0.072]. No demonstrated improvement over current. Synthetic Brier
A .197745, E .198202. ORL–TOR Dec 26 observed 96, A 109.64, E 109.39.
Among 2026/27 listed rotation players (recent mean >=10 min), 264 questionable
entries: 57.2% played; 70 probable: 95.7%; 30 doubtful: 0%; 492 out: 0%;
107 available: 97.2%. Entries repeat players across games, not independent
unique players; status at 16:30 ET may change before tipoff.

Next: validate lineup/replacement impact using the separate technical-player
research, recent role/usage and actual pre-tip status changes. Do not equate
lost individual points with lost team points. Use prospectively frozen
snapshots with later outcome verification before production.
