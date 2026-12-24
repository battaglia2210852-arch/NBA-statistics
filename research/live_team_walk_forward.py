#!/usr/bin/env python3
"""Leakage-aware walk-forward test of the live NBA team-model structure.

This is a defensible CORE replay, not a byte-for-byte reproduction: the live
R model learns historical absence proxies from who actually appeared in the
box score. Those proxies are post-game information, so they are excluded
here. Current pregame injury reports have no reliable historical archive.
"""
import csv
import json
import math
import os
from collections import defaultdict
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import norm

DATA_DIR = "dati"
SEASONS = range(2023, 2028)
MIN_TRAIN = 2400
FEATURES_MARGIN = ["diff", "elo", "bh", "bw"]
FEATURES_TOTAL = ["somma", "bh", "bw"]


def load_live_style_matches():
    rows = []
    for season in SEASONS:
        path = os.path.join(DATA_DIR, f"player_box_{season}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if str(r.get("season_type", "")).strip() != "2":
                    continue
                try:
                    minutes, points = float(r["minutes"]), float(r["points"])
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(minutes) or minutes <= 0 or not math.isfinite(points):
                    continue
                try:
                    official = float(r.get("team_score", ""))
                except (TypeError, ValueError):
                    official = None
                rows.append({
                    "season": int(float(r.get("season") or season)),
                    "game_id": str(r["game_id"]),
                    "date": date.fromisoformat(str(r["game_date"])[:10]),
                    "team": str(r["team_abbreviation"]).strip(),
                    "opp": str(r["opponent_team_abbreviation"]).strip(),
                    "ha": str(r["home_away"]).strip().lower(),
                    "points": points,
                    "official": official,
                })
    # Match the live R model's global team filter: opponent abbreviation
    # must occur in >1,000 player-box rows across the downloaded seasons.
    opp_counts = pd.Series([r["opp"] for r in rows]).value_counts()
    valid = {team for team, count in opp_counts.items() if count > 1000}
    grouped = defaultdict(list)
    for r in rows:
        if r["team"] in valid and r["opp"] in valid:
            grouped[(r["season"], r["game_id"], r["date"], r["team"], r["opp"], r["ha"])].append(r)

    team_games = []
    for key, vals in grouped.items():
        season, gid, d, team, opp, ha = key
        official_vals = [x["official"] for x in vals if x["official"] is not None]
        team_games.append({
            "season": season, "game_id": gid, "date": d, "team": team,
            "opp": opp, "ha": ha, "points": sum(x["points"] for x in vals),
            "official": official_vals[0] if official_vals else None,
        })
    by_game = defaultdict(list)
    for r in team_games:
        by_game[r["game_id"]].append(r)

    matches = []
    mismatches = 0
    for gid, sides in by_game.items():
        home = [x for x in sides if x["ha"] == "home"]
        away = [x for x in sides if x["ha"] == "away"]
        if len(home) != 1 or len(away) != 1:
            continue
        h, a = home[0], away[0]
        if h["opp"] != a["team"] or a["opp"] != h["team"]:
            continue
        if h["official"] is not None and abs(h["official"] - h["points"]) > 1:
            mismatches += 1
        if a["official"] is not None and abs(a["official"] - a["points"]) > 1:
            mismatches += 1
        matches.append({
            "game_id": gid, "date": h["date"], "season": h["season"],
            "home": h["team"], "away": a["team"],
            # Live R code trains its regressions and ratings on summed player points.
            "home_live_pts": h["points"], "away_live_pts": a["points"],
            # Scoreboard is the evaluation target where available.
            "home_pts": h["official"] if h["official"] is not None else h["points"],
            "away_pts": a["official"] if a["official"] is not None else a["points"],
        })
    matches.sort(key=lambda x: (x["date"], x["game_id"]))
    if not matches:
        raise RuntimeError("No valid matches reconstructed from live-style box scores")
    return matches, mismatches


def build_live_core_features(matches):
    teams = sorted({m[k] for m in matches for k in ("home", "away")})
    off = {t: 112.0 for t in teams}
    deff = {t: 112.0 for t in teams}
    elo = {t: 1500.0 for t in teams}
    last = {t: date(2000, 1, 1) for t in teams}
    season_state = {t: 0 for t in teams}
    elo_season = {t: 0 for t in teams}
    rows = []

    for m in matches:
        h, a, d, season = m["home"], m["away"], m["date"], m["season"]
        for t in (h, a):
            if season_state[t] != season:
                if season_state[t] > 0:
                    mean_off = float(np.mean(list(off.values())))
                    mean_def = float(np.mean(list(deff.values())))
                    off[t] = 0.7 * off[t] + 0.3 * mean_off
                    deff[t] = 0.7 * deff[t] + 0.3 * mean_def
                season_state[t] = season
            if elo_season[t] != season:
                if elo_season[t] > 0:
                    elo[t] = 0.75 * elo[t] + 0.25 * 1500.0
                elo_season[t] = season

        bh = int((d - last[h]).days == 1)
        bw = int((d - last[a]).days == 1)
        diff = (off[h] - deff[h]) - (off[a] - deff[a])
        somma = off[h] + deff[h] + off[a] + deff[a]
        elo_feature = elo[h] - elo[a] + 60.0
        row = dict(m)
        row.update({"diff": diff, "somma": somma, "elo": elo_feature,
                    "bh": bh, "bw": bw})
        rows.append(row)

        hp, ap = m["home_live_pts"], m["away_live_pts"]
        margin = hp - ap
        p_home = 1.0 / (1.0 + 10.0 ** (-(elo[h] - elo[a] + 60.0) / 400.0))
        k = 20.0 * ((abs(margin) + 3.0) ** 0.8) / (7.5 + 0.006 * abs(elo[h] - elo[a] + 60.0))
        delta = k * (float(margin > 0) - p_home)
        elo[h] += delta
        elo[a] -= delta
        off[h] += 0.08 * (hp - off[h])
        deff[h] += 0.08 * (ap - deff[h])
        off[a] += 0.08 * (ap - off[a])
        deff[a] += 0.08 * (hp - deff[a])
        last[h] = last[a] = d
    return pd.DataFrame(rows)


def fit_lm(train, test, features, target):
    xtr = np.column_stack([np.ones(len(train)), train[features].to_numpy(dtype=float)])
    xte = np.column_stack([np.ones(len(test)), test[features].to_numpy(dtype=float)])
    coef, *_ = np.linalg.lstsq(xtr, train[target].to_numpy(dtype=float), rcond=None)
    pred_train = xtr @ coef
    pred_test = xte @ coef
    resid_sd = float(np.std(train[target].to_numpy(dtype=float) - pred_train, ddof=1))
    return pred_test, resid_sd


def metrics(df):
    actual_margin = (df["home_pts"] - df["away_pts"]).to_numpy(float)
    actual_total = (df["home_pts"] + df["away_pts"]).to_numpy(float)
    p = np.clip(norm.cdf(df["pred_margin"].to_numpy(float) / df["margin_sd"].to_numpy(float)), 1e-6, 1-1e-6)
    y = (actual_margin > 0).astype(float)
    return {
        "games": int(len(df)),
        "margin_mae": float(np.mean(np.abs(actual_margin - df["pred_margin"].to_numpy(float)))),
        "total_mae": float(np.mean(np.abs(actual_total - df["pred_total"].to_numpy(float)))),
        "winner_accuracy": float(np.mean((p >= 0.5) == y)),
        "winner_brier": float(np.mean((p-y)**2)),
        "winner_logloss": float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))),
        "calibration": [
            {"bin": f"{lo:.1f}-{lo+0.1:.1f}",
             "n": int(((p >= lo) & (p < lo+0.1)).sum()),
             "predicted": float(p[(p >= lo) & (p < lo+0.1)].mean()) if ((p >= lo) & (p < lo+0.1)).any() else None,
             "observed": float(y[(p >= lo) & (p < lo+0.1)].mean()) if ((p >= lo) & (p < lo+0.1)).any() else None}
            for lo in np.arange(0, 1, 0.1)
        ],
    }


def main():
    matches, mismatches = load_live_style_matches()
    frame = build_live_core_features(matches)
    frame["month"] = frame["date"].map(lambda d: d.strftime("%Y-%m"))
    preds = []
    for month in sorted(frame["month"].unique()):
        test = frame[frame["month"] == month].copy()
        train = frame[(frame["date"] < test["date"].min()) & (frame["season"] >= 2024)].copy()
        if len(train) < MIN_TRAIN:
            continue
        # The live formula is preserved, but historical absence proxies are
        # deliberately removed because they are inferred from the same game's box score.
        pm, margin_sd = fit_lm(train, test, FEATURES_MARGIN, "margin_live")
        pt, total_sd = fit_lm(train, test, FEATURES_TOTAL, "total_live")
        out = test[["game_id", "date", "season", "home", "away", "home_pts", "away_pts"]].copy()
        out["pred_margin"] = pm
        out["pred_total"] = pt
        out["margin_sd"] = max(margin_sd, 1e-6)
        out["total_sd"] = max(total_sd, 1e-6)
        preds.append(out)
    if not preds:
        raise RuntimeError("No evaluable monthly walk-forward windows")
    pred = pd.concat(preds, ignore_index=True)
    pred["margin_live"] = pred["home_pts"] - pred["away_pts"]
    pred["total_live"] = pred["home_pts"] + pred["away_pts"]
    # Refit targets used for training must be player-summed scores, matching R's live model.
    # Evaluation remains against the scoreboard targets stored above.
    # (The targets are attached below from the original frame to keep the distinction explicit.)
    target_map = frame.set_index("game_id")[["home_live_pts", "away_live_pts"]]
    pred = pred.join(target_map, on="game_id", rsuffix="_src")
    # Correct the training-target construction in each monthly window by using
    # player-summed outcomes in a second pass, preserving the scoreboard evaluation.
    # This separate block overwrites predictions with the intended live-target fit.
    preds = []
    for month in sorted(frame["month"].unique()):
        test = frame[frame["month"] == month].copy()
        train = frame[(frame["date"] < test["date"].min()) & (frame["season"] >= 2024)].copy()
        if len(train) < MIN_TRAIN:
            continue
        train = train.copy()
        train["margin_live"] = train["home_live_pts"] - train["away_live_pts"]
        train["total_live"] = train["home_live_pts"] + train["away_live_pts"]
        pm, margin_sd = fit_lm(train, test, FEATURES_MARGIN, "margin_live")
        pt, total_sd = fit_lm(train, test, FEATURES_TOTAL, "total_live")
        out = test[["game_id", "date", "season", "home", "away", "home_pts", "away_pts"]].copy()
        out["pred_margin"] = pm
        out["pred_total"] = pt
        out["margin_sd"] = max(margin_sd, 1e-6)
        out["total_sd"] = max(total_sd, 1e-6)
        preds.append(out)
    pred = pd.concat(preds, ignore_index=True)

    result = {
        "status": "completed",
        "model": "LIVE_CORE: live R team feature construction and regression structure, expanding monthly OOS",
        "first_test_month": min(pred["date"]).strftime("%Y-%m"),
        "last_test_month": max(pred["date"]).strftime("%Y-%m"),
        "training_minimum_games": MIN_TRAIN,
        "oos_games": int(len(pred)),
        "source_games": int(len(frame)),
        "player_sum_vs_scoreboard_mismatch_sides": mismatches,
        "overall": metrics(pred),
        "per_season": {
            str(int(season)): metrics(g)
            for season, g in pred.groupby("season")
        },
        "cautions": [
            "The live R model's historical absence proxy is derived from who actually appeared in that same game's box score; this is post-game information and is excluded.",
            "No historical pregame injury-report archive is available, so this is a core-model test with absence adjustment omitted.",
            "The live model's player-summed points are used for training and state updates; official team_score is used for evaluation where available.",
            "This is not a betting-edge test and does not establish profitability."
        ]
    }
    os.makedirs("research", exist_ok=True)
    with open("research/live_team_walk_forward.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    pred.sort_values(["date", "game_id"]).to_csv("research/live_team_walk_forward_predictions.csv", index=False)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
