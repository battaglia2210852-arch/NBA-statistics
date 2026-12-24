#!/usr/bin/env python3
"""Leakage-aware monthly walk-forward comparison of NBA team models A-E.

Features for a game date are created for every game on that date before any
result from that date updates Elo, attack/defence ratings, or rolling history.
"""
import csv
import json
import math
import os
from collections import defaultdict
from datetime import date
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, brier_score_loss, log_loss

DATA_DIR = "dati"
SEASONS = range(2023, 2028)
ELO_K = 20.0
HOME_ADV = 60.0
FORM_WINDOWS = (5, 10)
INITIAL_ELO = 1500.0
INITIAL_OFF = 112.0
INITIAL_DEF = 112.0

FEATURES = {
    "A": ["elo_diff", "off_diff", "def_diff", "home_rest", "away_rest", "home_b2b", "away_b2b"],
    "B": ["elo_diff", "off_diff", "def_diff", "home_rest", "away_rest", "home_b2b", "away_b2b",
          "form5_diff", "form10_diff", "home_pf5", "away_pf5", "home_pa5", "away_pa5"],
    "C": ["elo_diff", "off_diff", "def_diff", "home_rest", "away_rest", "home_b2b", "away_b2b",
          "form5_diff", "form10_diff", "home_pf5", "away_pf5", "home_pa5", "away_pa5",
          "adj5_diff", "adj10_diff"],
    "D": ["elo_diff", "off_diff", "def_diff", "home_rest", "away_rest", "home_b2b", "away_b2b",
          "form5_diff", "form10_diff", "home_pf5", "away_pf5", "home_pa5", "away_pa5",
          "adj5_diff", "adj10_diff", "home_vol10", "away_vol10", "vol_diff"],
    "E": ["elo_diff", "off_diff", "def_diff", "home_rest", "away_rest", "home_b2b", "away_b2b",
          "form5_diff", "form10_diff", "home_pf5", "away_pf5", "home_pa5", "away_pa5",
          "adj5_diff", "adj10_diff", "home_vol10", "away_vol10", "vol_diff",
          "surprise_diff", "home_last_surprise", "away_last_surprise"],
}

def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None

def load_matches():
    grouped = defaultdict(dict)
    skipped_blank_id = 0
    score_mismatches = []
    for season in SEASONS:
        path = os.path.join(DATA_DIR, f"player_box_{season}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if str(row.get("season_type", "")).strip() != "2":
                    continue
                athlete = str(row.get("athlete_id", "")).strip()
                if not athlete:
                    # Keep valid scoring rows for team totals; exclude only from player-level use.
                    skipped_blank_id += 1
                minutes = num(row.get("minutes"))
                points = num(row.get("points"))
                if minutes is None or minutes <= 0 or points is None:
                    continue
                gid = str(row["game_id"]).strip()
                team = str(row["team_abbreviation"]).strip()
                opp = str(row["opponent_team_abbreviation"]).strip()
                ha = str(row["home_away"]).strip().lower()
                d = date.fromisoformat(str(row["game_date"])[:10])
                bucket = grouped[gid].setdefault(team, {
                    "game_id": gid, "season": int(num(row.get("season")) or season),
                    "date": d, "team": team, "opp": opp, "home_away": ha,
                    "player_points": 0.0, "team_score": None, "opponent_score": None,
                })
                bucket["player_points"] += points
                score = num(row.get("team_score"))
                opp_score = num(row.get("opponent_team_score"))
                if score is not None:
                    bucket["team_score"] = score
                if opp_score is not None:
                    bucket["opponent_score"] = opp_score

    matches = []
    for gid, sides in grouped.items():
        home = [x for x in sides.values() if x["home_away"] == "home"]
        away = [x for x in sides.values() if x["home_away"] == "away"]
        if len(home) != 1 or len(away) != 1:
            continue
        h, a = home[0], away[0]
        if h["opp"] != a["team"] or a["opp"] != h["team"]:
            continue
        hp = h["team_score"] if h["team_score"] is not None else h["player_points"]
        ap = a["team_score"] if a["team_score"] is not None else a["player_points"]
        if abs(hp - h["player_points"]) > 1 or abs(ap - a["player_points"]) > 1:
            score_mismatches.append({"game_id": gid, "home_team": h["team"],
                                     "home_score": hp, "home_player_sum": h["player_points"],
                                     "away_team": a["team"], "away_score": ap,
                                     "away_player_sum": a["player_points"]})
        matches.append({
            "game_id": gid, "date": h["date"], "season": h["season"],
            "home": h["team"], "away": a["team"],
            "home_pts": float(hp), "away_pts": float(ap),
        })
    # Exclude exhibition/all-star pseudo-teams: real NBA teams appear in many
    # hundreds of games across the five-season sample; exhibition sides do not.
    appearances = defaultdict(int)
    for m in matches:
        appearances[(m["season"], m["home"])] += 1
        appearances[(m["season"], m["away"])] += 1
    # NBA franchises play ~82 games per season; all-star/exhibition sides only a handful.
    matches = [m for m in matches
               if appearances[(m["season"], m["home"])] >= 30
               and appearances[(m["season"], m["away"])] >= 30]
    matches.sort(key=lambda x: (x["date"], x["game_id"]))
    if not matches:
        raise RuntimeError("Nessuna partita valida ricostruita dai box score")
    return matches, skipped_blank_id, score_mismatches

def rolling(values, n, default=0.0):
    return float(np.mean(values[-n:])) if values else default

def ewma(values, decay=0.55):
    if not values:
        return 0.0
    weights = np.array([decay ** i for i in range(len(values)-1, -1, -1)], dtype=float)
    weights /= weights.sum()
    return float(np.dot(np.asarray(values, dtype=float), weights))

def team_features(state, team, opponent, game_date):
    s = state[team]
    hist = s["history"]
    rest = (game_date - s["last_date"]).days if s["last_date"] else 7
    margins = [x["margin"] for x in hist]
    pf = [x["pf"] for x in hist]
    pa = [x["pa"] for x in hist]
    residuals = [x["residual"] for x in hist]
    return {
        "elo": s["elo"], "off": s["off"], "def": s["def"],
        "rest": min(max(rest, 0), 7), "b2b": int(rest == 1),
        "form5": rolling(margins, 5), "form10": rolling(margins, 10),
        "pf5": rolling(pf, 5), "pa5": rolling(pa, 5),
        "adj5": rolling(residuals, 5), "adj10": rolling(residuals, 10),
        "vol10": float(np.std(residuals[-10:], ddof=1)) if len(residuals) >= 2 else 0.0,
        "surprise": ewma(residuals[-5:]),
        "last_surprise": residuals[-1] if residuals else 0.0,
    }

def make_features(matches):
    teams = sorted({m[k] for m in matches for k in ("home", "away")})
    state = {t: {"elo": INITIAL_ELO, "off": INITIAL_OFF, "def": INITIAL_DEF,
                 "season": None, "last_date": None, "history": []} for t in teams}
    rows = []
    by_date = defaultdict(list)
    for m in matches:
        by_date[m["date"]].append(m)

    for game_date in sorted(by_date):
        day_matches = by_date[game_date]
        # Apply preseason regression once per team before any game of the new season.
        season = day_matches[0]["season"]
        teams_today = {m["home"] for m in day_matches} | {m["away"] for m in day_matches}
        for t in teams_today:
            s = state[t]
            if s["season"] is not None and s["season"] != season:
                s["elo"] = 0.75 * s["elo"] + 0.25 * INITIAL_ELO
                s["off"] = 0.70 * s["off"] + 0.30 * INITIAL_OFF
                s["def"] = 0.70 * s["def"] + 0.30 * INITIAL_DEF
            s["season"] = season

        day_updates = []
        for m in day_matches:
            h, a = m["home"], m["away"]
            hs = team_features(state, h, a, game_date)
            aws = team_features(state, a, h, game_date)
            elo_diff = hs["elo"] - aws["elo"] + HOME_ADV
            expected_margin = elo_diff / 25.0
            actual_margin = m["home_pts"] - m["away_pts"]
            row = {
                **m,
                "elo_diff": elo_diff,
                "off_diff": hs["off"] - aws["off"],
                "def_diff": aws["def"] - hs["def"],
                "home_rest": hs["rest"], "away_rest": aws["rest"],
                "home_b2b": hs["b2b"], "away_b2b": aws["b2b"],
                "form5_diff": hs["form5"] - aws["form5"],
                "form10_diff": hs["form10"] - aws["form10"],
                "home_pf5": hs["pf5"], "away_pf5": aws["pf5"],
                "home_pa5": hs["pa5"], "away_pa5": aws["pa5"],
                "adj5_diff": hs["adj5"] - aws["adj5"],
                "adj10_diff": hs["adj10"] - aws["adj10"],
                "home_vol10": hs["vol10"], "away_vol10": aws["vol10"],
                "vol_diff": hs["vol10"] - aws["vol10"],
                "surprise_diff": hs["surprise"] - aws["surprise"],
                "home_last_surprise": hs["last_surprise"],
                "away_last_surprise": aws["last_surprise"],
                "expected_margin_pre": expected_margin,
                "home_win": int(actual_margin > 0),
                "total": m["home_pts"] + m["away_pts"],
                "margin": actual_margin,
            }
            rows.append(row)
            day_updates.append((m, expected_margin, actual_margin))

        # Update ratings and histories only after all games on this date have features.
        for m, expected_margin, actual_margin in day_updates:
            h, a = m["home"], m["away"]
            hs, aws = state[h], state[a]
            p_home = 1.0 / (1.0 + 10.0 ** (-((hs["elo"] - aws["elo"] + HOME_ADV) / 400.0)))
            actual_win = float(actual_margin > 0)
            elo_diff = hs["elo"] - aws["elo"] + HOME_ADV
            k = ELO_K * ((abs(actual_margin) + 3.0) ** 0.8) / (7.5 + 0.006 * abs(elo_diff))
            delta = k * (actual_win - p_home)
            hs["elo"] += delta
            aws["elo"] -= delta
            home_resid = actual_margin - expected_margin
            away_resid = -actual_margin + expected_margin
            hs["off"] = 0.92 * hs["off"] + 0.08 * m["home_pts"]
            hs["def"] = 0.92 * hs["def"] + 0.08 * m["away_pts"]
            aws["off"] = 0.92 * aws["off"] + 0.08 * m["away_pts"]
            aws["def"] = 0.92 * aws["def"] + 0.08 * m["home_pts"]
            hs["history"].append({"pf": m["home_pts"], "pa": m["away_pts"],
                                  "margin": actual_margin, "residual": home_resid})
            aws["history"].append({"pf": m["away_pts"], "pa": m["home_pts"],
                                   "margin": -actual_margin, "residual": away_resid})
            hs["last_date"] = aws["last_date"] = m["date"]
    return pd.DataFrame(rows)

def fit_predict(train, test, features):
    Xtr = train[features].astype(float)
    Xte = test[features].astype(float)
    margin_model = make_pipeline(SimpleImputer(strategy="constant", fill_value=0.0),
                                 StandardScaler(), Ridge(alpha=10.0))
    total_model = make_pipeline(SimpleImputer(strategy="constant", fill_value=0.0),
                                StandardScaler(), Ridge(alpha=10.0))
    win_model = make_pipeline(SimpleImputer(strategy="constant", fill_value=0.0),
                              StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    margin_model.fit(Xtr, train["margin"])
    total_model.fit(Xtr, train["total"])
    win_model.fit(Xtr, train["home_win"])
    return (margin_model.predict(Xte), total_model.predict(Xte),
            win_model.predict_proba(Xte)[:, 1])

def evaluate(pred):
    y_margin = pred["margin"].to_numpy()
    y_total = pred["total"].to_numpy()
    y_win = pred["home_win"].to_numpy()
    pm = pred["pred_margin"].to_numpy()
    pt = pred["pred_total"].to_numpy()
    pw = np.clip(pred["pred_home_win"].to_numpy(), 1e-6, 1-1e-6)
    return {
        "games": int(len(pred)),
        "margin_mae": float(mean_absolute_error(y_margin, pm)),
        "margin_rmse": float(math.sqrt(mean_squared_error(y_margin, pm))),
        "total_mae": float(mean_absolute_error(y_total, pt)),
        "total_rmse": float(math.sqrt(mean_squared_error(y_total, pt))),
        "winner_accuracy": float(accuracy_score(y_win, pw >= 0.5)),
        "winner_brier": float(brier_score_loss(y_win, pw)),
        "winner_logloss": float(log_loss(y_win, pw, labels=[0, 1])),
        "calibration": [
            {"bin": f"{lo:.1f}-{lo+0.1:.1f}", "n": int(((pw >= lo) & (pw < lo+0.1)).sum()),
             "predicted": float(pw[(pw >= lo) & (pw < lo+0.1)].mean()) if ((pw >= lo) & (pw < lo+0.1)).any() else None,
             "observed": float(y_win[(pw >= lo) & (pw < lo+0.1)].mean()) if ((pw >= lo) & (pw < lo+0.1)).any() else None}
            for lo in np.arange(0, 1, 0.1)
        ],
    }

def paired_bootstrap(pred, variant, metric, reps=1000, seed=221):
    rng = np.random.default_rng(seed)
    base = pred[pred["model"] == "A"].sort_values(["date", "game_id"]).reset_index(drop=True)
    other = pred[pred["model"] == variant].sort_values(["date", "game_id"]).reset_index(drop=True)
    if len(base) != len(other) or not np.array_equal(base["game_id"].to_numpy(), other["game_id"].to_numpy()):
        return None
    if metric in ("margin_mae", "total_mae"):
        ycol, pcol = ("margin", "pred_margin") if metric == "margin_mae" else ("total", "pred_total")
        delta = np.abs(other[ycol] - other[pcol]).to_numpy() - np.abs(base[ycol] - base[pcol]).to_numpy()
    elif metric == "winner_brier":
        delta = ((other["home_win"] - other["pred_home_win"])**2 - (base["home_win"] - base["pred_home_win"])**2).to_numpy()
    else:
        return None
    # Resample ISO weeks as clusters, not individual games, to preserve same-week dependence.
    weeks = other["date"].map(lambda d: f"{d.isocalendar().year}-{d.isocalendar().week:02d}").to_numpy()
    clusters = [np.flatnonzero(weeks == w) for w in np.unique(weeks)]
    samples = []
    for _ in range(reps):
        chosen = rng.integers(0, len(clusters), size=len(clusters))
        idx = np.concatenate([clusters[i] for i in chosen])
        samples.append(delta[idx].mean())
    return {"mean_delta_vs_A": float(delta.mean()),
            "ci95_low": float(np.quantile(samples, 0.025)),
            "ci95_high": float(np.quantile(samples, 0.975)),
            "bootstrap_unit": "ISO week clusters",
            "interpretation": "negative favors variant; positive favors A"}

def main():
    matches, skipped_blank_id, score_mismatches = load_matches()
    frame = make_features(matches)
    frame["month"] = frame["date"].map(lambda d: d.strftime("%Y-%m"))
    months = sorted(frame["month"].unique())
    all_preds = []
    min_train_games = 2400
    for month in months:
        test = frame[frame["month"] == month].copy()
        train = frame[frame["date"] < test["date"].min()].copy()
        if len(train) < min_train_games:
            continue
        for model, features in FEATURES.items():
            pm, pt, pw = fit_predict(train, test, features)
            out = test[["game_id", "date", "season", "home", "away", "margin", "total", "home_win"]].copy()
            out["model"] = model
            out["pred_margin"] = pm
            out["pred_total"] = pt
            out["pred_home_win"] = pw
            all_preds.append(out)
    if not all_preds:
        raise RuntimeError("Nessuna finestra walk-forward valutabile")
    predictions = pd.concat(all_preds, ignore_index=True)
    metrics = {m: evaluate(predictions[predictions["model"] == m].sort_values(["date", "game_id"]))
               for m in FEATURES}
    per_season = {}
    for season in sorted(predictions["season"].unique()):
        per_season[str(int(season))] = {
            m: evaluate(predictions[(predictions["season"] == season) & (predictions["model"] == m)].sort_values(["date", "game_id"]))
            for m in FEATURES
        }
    comparisons = {}
    for model in ("B", "C", "D", "E"):
        sub = predictions[predictions["model"].isin(["A", model])]
        comparisons[model] = {
            "margin_mae": paired_bootstrap(sub, model, "margin_mae"),
            "total_mae": paired_bootstrap(sub, model, "total_mae"),
            "winner_brier": paired_bootstrap(sub, model, "winner_brier"),
        }
    os.makedirs("research", exist_ok=True)
    result = {
        "status": "completed",
        "method": "expanding monthly walk-forward; predictions for a date are generated before updating any same-date game result",
        "first_test_month": min(predictions["date"]).strftime("%Y-%m"),
        "last_test_month": max(predictions["date"]).strftime("%Y-%m"),
        "training_minimum_games": min_train_games,
        "total_source_games": len(matches),
        "oos_games": int(predictions[predictions["model"] == "A"].shape[0]),
        "skipped_blank_athlete_id_rows": skipped_blank_id,
        "team_score_vs_player_sum_mismatch_rows": len(score_mismatches),
        "score_mismatch_examples": score_mismatches[:10],
        "features": FEATURES,
        "overall": metrics,
        "per_season": per_season,
        "paired_bootstrap_vs_A": comparisons,
        "cautions": [
            "This is a research baseline, not a betting-edge test.",
            "No historical pregame injury-report archive is available in this dataset; absence proxies are deliberately excluded.",
            "The residual-based features use only prior games, with same-date results withheld until all features for that date are built.",
            "Hyperparameters are fixed in advance; no tuning is performed on the out-of-sample periods."
        ]
    }
    with open("research/walk_forward_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    predictions.sort_values(["date", "game_id", "model"]).to_csv("research/walk_forward_predictions.csv", index=False)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
