# NBA Tactical Database v0.1 — research only

## Reproduce
On the `key-player-impact` branch, the workflow **NBA Tactical Database research**
downloads public possession and auxiliary datasets (no paid keys) and the historical
pregame feature artifact produced by run 51928261605. It runs unit tests and creates
an artifact with derived research tables. Nothing is written to the production site.
The full fixed-cutoff experiment ends before 25 December 2026; it is not a continuous
daily collector.

## Data sources and outputs

- Public possession Parquet files: <https://github.com/ramirobentes/nba_data>.
- Public archive of games, teams, players, game statuses, game-level hustle and
  ESPN team stats: <https://github.com/llimllib/nba_data>. Source hashes and sizes
  are stored in the report. Raw source parquet files are not included in the artifact.
- Named coach tenures and evidence: `coaches.json` (six pilot teams only).
  Other teams use team-season, not a purported named coach.
- `team_tactical_game.parquet`: per-game per-team, validated possession count and
  points, early/middle/late clock-duration possessions, share with 3PA/turnover token,
  screen assists per 100 possessions, fraction of made baskets assisted.
- `player_context_game.parquet`: per team, game, player, coaching tenure, separate
  offensive and defensive possession numerators/denominators with player in lineup,
  player not in lineup during same game, or known historical injured/Out absence.
- `pregame_tactical_features.csv`: prior games only, 15 team games, 60 player
  contexts max, role-specific differences shrunk using possession counts.
- `predictions.csv`: matched monthly expanding-window predictions for three models.
- `report.json`: coverage and rejection reasons, source provenance, profiles and
  overall/subgroup accuracy, log loss, Brier and errors.

## Rules and limitations
Game matching uses exact date, home and away teams and final scores. Games with
implausible possession counts or less than 99% valid clock/lineup are excluded. Rows
with invalid clock or lineup are removed. A public possession-level lineup is not
continuous spatial tracking; substitutions within a possession may be attributed
to a single lineup by the source. Quick possession (<=7 seconds) is a duration proxy,
not a verified transition; three-point token does not reveal the preceding set play.
No synthetic Synergy play-type labels, no direct scrape of NBA Stats.

The six named coaches are appointed coaches during documented tenures; individual
games coached by substitutes are not independently checked. Descriptive effects can
be confounded by opponents, other lineup players, roster changes and game state.
Confirmed absence means pregame key Out or historical injury status without a
played possession; unknown absence does not become an injury. Pregame features use
only past dates and contemporaneous injury flags from the previous audit. Comparisons
reuse prior holdout dates, and are exploratory rather than a new independent test.
Even an improved historical model should remain shadow-only until separately tested.
