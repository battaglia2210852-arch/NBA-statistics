#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for season in 2023 2024 2025 2026 2027; do
  curl -fL --retry 2 "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_schedules/nba_schedule_${season}.csv" -o "schedule_${season}.csv"
  curl -fL --retry 2 "https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_nba_team_boxscores/team_box_${season}.csv" -o "team_box_${season}.csv"
done
for season in 2026 2027; do
  curl -fL --retry 2 "https://basketball-data.billmill.org/nba/espn/betting_lines/season=${season}/data.parquet" -o "market_${season}.parquet"
  for dataset in team_seasons games; do
    curl -fL --retry 2 "https://basketball-data.billmill.org/nba/stats/${dataset}/season=${season}/data.parquet" -o "${dataset}_${season}.parquet"
  done
done
