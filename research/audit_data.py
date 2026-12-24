#!/usr/bin/env python3
"""Read-only integrity audit for SportsDataverse NBA player box-score data."""
import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import date

REQUIRED = {
    "game_id", "season", "season_type", "game_date", "athlete_id",
    "team_abbreviation", "opponent_team_abbreviation", "home_away",
    "minutes", "points", "rebounds", "assists",
    "field_goals_attempted", "free_throws_attempted",
    "three_point_field_goals_made", "three_point_field_goals_attempted",
}
SCHEDULE_REQUIRED = {"id", "away_abbreviation", "home_abbreviation", "date"}
NUMERIC = ("minutes", "points", "rebounds", "assists", "field_goals_attempted",
           "free_throws_attempted", "three_point_field_goals_made",
           "three_point_field_goals_attempted")

def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def audit_season(path, season):
    result = {
        "season": season, "file": os.path.basename(path), "rows": 0,
        "regular_season_rows": 0, "games": 0, "teams": 0, "players": 0,
        "date_min": None, "date_max": None, "missing_numeric": {},
        "duplicate_player_game_rows": 0, "bad_home_away_rows": 0,
        "season_label_mismatches": 0, "bad_game_team_counts": 0,
        "opponent_mismatches": 0, "home_away_pair_errors": 0,
        "invalid_key_rows": 0, "invalid_key_samples": [],
    }
    dates, teams, players = [], set(), set()
    games = defaultdict(dict)
    seen_player_game = set()
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        missing = sorted(REQUIRED - fields)
        if missing:
            raise ValueError(f"{path}: colonne mancanti: {missing}")
        for row in reader:
            result["rows"] += 1
            if str(row.get("season_type", "")).strip() != "2":
                continue
            result["regular_season_rows"] += 1
            gid = str(row.get("game_id", "")).strip()
            team = str(row.get("team_abbreviation", "")).strip()
            opp = str(row.get("opponent_team_abbreviation", "")).strip()
            athlete = str(row.get("athlete_id", "")).strip()
            ha = str(row.get("home_away", "")).strip().lower()
            if not gid or not team or not opp or not athlete:
                result["invalid_key_rows"] += 1
                if len(result["invalid_key_samples"]) < 10:
                    result["invalid_key_samples"].append({
                        "row": result["rows"],
                        "missing": [k for k, v in (("game_id", gid), ("team_abbreviation", team),
                                                     ("opponent_team_abbreviation", opp), ("athlete_id", athlete)) if not v],
                        "values": {k: row.get(k) for k in ("game_id", "season_type", "game_date",
                                                           "athlete_id", "team_abbreviation",
                                                           "opponent_team_abbreviation", "home_away")}
                    })
                continue
            if ha not in ("home", "away"):
                result["bad_home_away_rows"] += 1
            if str(row.get("season", "")).strip() not in (str(season), str(float(season))):
                result["season_label_mismatches"] += 1
            key = (gid, athlete)
            if key in seen_player_game:
                result["duplicate_player_game_rows"] += 1
            seen_player_game.add(key)
            teams.add(team)
            players.add(athlete)
            d = str(row.get("game_date", "")).strip()[:10]
            try:
                date.fromisoformat(d)
                dates.append(d)
            except ValueError:
                raise ValueError(f"{path}: game_date non valida '{d}'")
            bucket = games[gid]
            entry = bucket.setdefault(team, {"opp": opp, "home_away": ha, "points": 0.0, "players": 0})
            if entry["opp"] != opp or entry["home_away"] != ha:
                result["opponent_mismatches"] += 1
            entry["players"] += 1
            for field in NUMERIC:
                x = number(row.get(field))
                if x is None:
                    result["missing_numeric"][field] = result["missing_numeric"].get(field, 0) + 1
                elif field == "points":
                    entry["points"] += x
    result["games"] = len(games)
    result["teams"] = len(teams)
    result["players"] = len(players)
    result["date_min"] = min(dates) if dates else None
    result["date_max"] = max(dates) if dates else None
    for gid, sides in games.items():
        if len(sides) != 2:
            result["bad_game_team_counts"] += 1
            continue
        vals = list(sides.items())
        (t1, a), (t2, b) = vals
        if a["opp"] != t2 or b["opp"] != t1:
            result["opponent_mismatches"] += 1
        if {a["home_away"], b["home_away"]} != {"home", "away"}:
            result["home_away_pair_errors"] += 1
    return result, games

def audit_schedule(path, season_games):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        missing = sorted(SCHEDULE_REQUIRED - fields)
        if missing:
            raise ValueError(f"{path}: colonne calendario mancanti: {missing}")
        rows = list(reader)
    by_id = {str(r["id"]).strip(): r for r in rows}
    missing_games, matchup_mismatches = [], []
    for gid, sides in season_games.items():
        if gid not in by_id:
            missing_games.append(gid)
            continue
        r = by_id[gid]
        if len(sides) == 2:
            home = next((t for t, v in sides.items() if v["home_away"] == "home"), None)
            away = next((t for t, v in sides.items() if v["home_away"] == "away"), None)
            if home != str(r["home_abbreviation"]).strip() or away != str(r["away_abbreviation"]).strip():
                matchup_mismatches.append(gid)
    return {
        "schedule_rows": len(rows),
        "boxscore_games_not_in_schedule": len(missing_games),
        "schedule_matchup_mismatches": len(matchup_mismatches),
        "examples_missing": missing_games[:10],
        "examples_mismatch": matchup_mismatches[:10],
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="dati")
    ap.add_argument("--seasons", default="2023,2024,2025,2026,2027")
    ap.add_argument("--schedule", default="dati/calendario_2027.csv")
    ap.add_argument("--output", default="research/data_audit.json")
    args = ap.parse_args()
    seasons = [int(x) for x in args.seasons.split(",") if x.strip()]
    reports, latest_games = [], {}
    for season in seasons:
        path = os.path.join(args.data_dir, f"player_box_{season}.csv")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Dataset mancante: {path}")
        report, games = audit_season(path, season)
        reports.append(report)
        if season == max(seasons):
            latest_games = games
    schedule_report = audit_schedule(args.schedule, latest_games)
    errors = []
    for r in reports:
        for field in ("regular_season_rows", "games", "teams", "players"):
            if not r[field]:
                errors.append(f"{r['season']}: {field}=0")
        for field in ("duplicate_player_game_rows", "bad_home_away_rows",
                      "season_label_mismatches", "bad_game_team_counts",
                      "opponent_mismatches", "home_away_pair_errors"):
            if r[field]:
                errors.append(f"{r['season']}: {field}={r[field]}")
    invalid_rows = sum(r["invalid_key_rows"] for r in reports)
    if invalid_rows:
        errors.append(f"invalid_key_rows={invalid_rows}; record esclusi dall'analisi")
    for field in ("boxscore_games_not_in_schedule", "schedule_matchup_mismatches"):
        if schedule_report[field]:
            errors.append(f"schedule: {field}={schedule_report[field]}")
    output = {
        "status": "FAIL" if any("record esclusi" not in e for e in errors) else ("WARN" if errors else "PASS"),
        "source": "SportsDataverse ESPN NBA player box scores",
        "seasons": reports,
        "latest_season_schedule": schedule_report,
        "errors": errors,
        "interpretation": [
            "Questo audit controlla integrità e copertura, non dimostra assenza di leakage.",
            "Le righe box score sono risultati osservati: non sono da sole uno storico di informazioni pre-partita.",
            "Per i test predittivi, ogni feature dovrà essere ricostruita usando solo partite concluse prima del tip-off."
        ],
    }
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if output["status"] == "FAIL":
        sys.exit(1)

if __name__ == "__main__":
    main()
