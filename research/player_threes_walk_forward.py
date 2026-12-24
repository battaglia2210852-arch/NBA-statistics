#!/usr/bin/env python3
"""Temporal holdout audit for the NBA three-point player prop model.

The production R script fits the final three-point GLM on all available seasons.
This audit instead trains through 2025 and evaluates 2026 and 2027, using only
features available before each player appearance. Post-game absence proxies
are excluded because there is no historical pregame injury archive.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import nbinom
from sklearn.metrics import mean_absolute_error, mean_squared_error, brier_score_loss, log_loss

DATA_DIR = "dati"
SEASONS = range(2023, 2028)
TRAIN_MAX_SEASON = 2025


def load_data():
    frames = []
    cols = [
        "season", "season_type", "game_id", "game_date", "athlete_id",
        "team_abbreviation", "opponent_team_abbreviation", "home_away",
        "minutes", "points", "starter", "three_point_field_goals_made",
        "three_point_field_goals_attempted",
    ]
    for season in SEASONS:
        path = os.path.join(DATA_DIR, f"player_box_{season}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        d = pd.read_csv(path, usecols=lambda c: c in cols, low_memory=False)
        d = d[d["season_type"].astype(str).str.strip() == "2"].copy()
        for c in ["minutes", "points", "three_point_field_goals_made",
                  "three_point_field_goals_attempted"]:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d[(d["minutes"] > 0) & d["points"].notna()].copy()
        d["season"] = pd.to_numeric(d["season"], errors="coerce").fillna(season).astype(int)
        d["game_date"] = pd.to_datetime(d["game_date"], errors="coerce")
        d["athlete_id"] = d["athlete_id"].fillna("").astype(str).str.strip()
        d["threes"] = d["three_point_field_goals_made"].fillna(0.0)
        d["tpa"] = d["three_point_field_goals_attempted"].fillna(0.0)
        d["starter_num"] = d["starter"].astype(str).str.lower().isin(["true", "1", "yes"]).astype(float)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    # Match the production R script's global team-abbreviation filter.
    counts = d["opponent_team_abbreviation"].value_counts()
    valid = set(counts[counts > 1000].index.astype(str))
    d = d[d["team_abbreviation"].isin(valid) &
          d["opponent_team_abbreviation"].isin(valid) &
          (d["athlete_id"] != "")].copy()
    d = d.sort_values(["athlete_id", "season", "game_date", "game_id"]).reset_index(drop=True)
    return d


def add_lag_features(d):
    d = d.copy()
    pg = ["athlete_id", "season"]
    g = d.groupby(pg, sort=False)
    d["num"] = g.cumcount()
    d["min_prev"] = g["minutes"].shift(1)
    for col, w in [("minutes", 5), ("minutes", 30), ("threes", 10),
                   ("threes", 30), ("threes", 80), ("tpa", 30), ("tpa", 80)]:
        d[f"lag_{col}_{w}"] = g[col].transform(
            lambda x: x.shift(1).rolling(w, min_periods=1).sum()
        )
    d["minuti5"] = d["lag_minutes_5"] / d["num"].clip(lower=1).clip(upper=5)
    d["threes_m10"] = d["lag_threes_10"] / d["num"].clip(lower=1).clip(upper=10)
    d["tpa_stima"] = d["minuti5"] * d["lag_tpa_30"] / d["lag_minutes_30"].clip(lower=1)
    d["pct3s"] = (d["lag_threes_80"] + 0.36 * 60) / (d["lag_tpa_80"] + 60)
    d["home"] = (d["home_away"].astype(str).str.lower() == "home").astype(float)

    # Opponent defensive history: points/attempts allowed in prior games only.
    av = d.groupby(["season", "opponent_team_abbreviation", "game_id", "game_date"],
                   as_index=False)[["points", "threes", "tpa"]].sum()
    av = av.sort_values(["opponent_team_abbreviation", "season", "game_date", "game_id"])
    ag = av.groupby(["opponent_team_abbreviation", "season"], sort=False)
    for col in ["points", "threes", "tpa"]:
        av[f"{col}_avv"] = ag[col].transform(
            lambda x: x.shift(1).rolling(15, min_periods=1).mean()
        )
    d = d.merge(
        av[["season", "opponent_team_abbreviation", "game_id", "points_avv", "threes_avv", "tpa_avv"]],
        on=["season", "opponent_team_abbreviation", "game_id"],
        how="left", validate="many_to_one"
    )
    # Same eligibility conditions used by the production R three-point model.
    d = d[(d["num"] >= 10) & d["points_avv"].notna() & d["tpa_avv"].notna()].copy()
    d["log_tpa_stima"] = np.log(d["tpa_stima"].clip(lower=0) + 1)
    d["log_threes_m10"] = np.log(d["threes_m10"].clip(lower=0) + 1)
    d["log_pct3s"] = np.log(d["pct3s"].clip(lower=1e-8))
    d["log_min_prev"] = np.log(d["min_prev"].clip(lower=1))
    return d.sort_values(["game_date", "game_id", "athlete_id"]).reset_index(drop=True)


def dispersion(y, mu):
    den = float(np.sum((y - mu) ** 2 - mu))
    num = float(np.sum(mu ** 2))
    if den <= 0 or num <= 0:
        return 50.0
    return float(np.clip(num / den, 1.0, 500.0))


def rolling_player_ratio(frame, ycol, mucol, theta):
    z = frame.sort_values(["athlete_id", "game_date", "game_id"]).copy()
    mu = z[mucol].clip(lower=1e-6).to_numpy(float)
    y = z[ycol].to_numpy(float)
    q = ((y - mu) ** 2 - mu) / (mu ** 2 / theta)
    z["_q"] = q
    def prior_ratio(x):
        prior_sum = x.shift(1).fillna(0).cumsum()
        prior_n = pd.Series(np.arange(len(x), dtype=float), index=x.index)
        return ((prior_sum + 30.0) / (prior_n + 30.0)).clip(0.4, 2.5)
    z["ratio"] = z.groupby("athlete_id", sort=False)["_q"].transform(prior_ratio)
    return z.sort_index()


def prob_over(mu, size, threshold):
    size = np.maximum(np.asarray(size, dtype=float), 1e-6)
    mu = np.maximum(np.asarray(mu, dtype=float), 1e-8)
    p = size / (size + mu)
    return np.clip(nbinom.sf(threshold - 1, size, p), 1e-6, 1 - 1e-6)


def evaluate_season(test, theta):
    y = test["threes"].to_numpy(float)
    mu = test["pred_mu"].to_numpy(float)
    size = theta / test["ratio"].to_numpy(float)
    out = {
        "games_player_rows": int(len(test)),
        "unique_players": int(test["athlete_id"].nunique()),
        "mae_model": float(mean_absolute_error(y, mu)),
        "rmse_model": float(np.sqrt(mean_squared_error(y, mu))),
        "mae_previous_10_game_average": float(mean_absolute_error(y, test["threes_m10"])),
        "theta_train": float(theta),
        "thresholds": {},
    }
    for k in [1, 2, 3, 4, 5]:
        p = prob_over(mu, size, k)
        target = (y >= k).astype(int)
        out["thresholds"][str(k)] = {
            "label": f"{k}+ threes",
            "n": int(len(y)),
            "brier": float(brier_score_loss(target, p)),
            "logloss": float(log_loss(target, p, labels=[0, 1])),
            "predicted_rate": float(p.mean()),
            "observed_rate": float(target.mean()),
        }
    return out


def main():
    raw = load_data()
    d = add_lag_features(raw)
    train = d[d["season"] <= TRAIN_MAX_SEASON].copy()
    if train.empty:
        raise RuntimeError("No training rows through season 2025")
    formula = (
        "threes ~ log_tpa_stima + log_threes_m10 + log_pct3s + minuti5 + "
        "home + log_min_prev + threes_avv + tpa_avv"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.GLM.from_formula(formula, data=train, family=sm.families.Poisson()).fit()
    train_mu = np.clip(model.predict(train), 1e-6, None)
    theta = dispersion(train["threes"].to_numpy(float), train_mu)

    all_rows = d.copy()
    all_rows["pred_mu"] = np.clip(model.predict(all_rows), 1e-6, None)
    all_rows = rolling_player_ratio(all_rows, "threes", "pred_mu", theta)
    report = {
        "status": "completed",
        "method": "player-season lag features; train through season 2025; temporal holdout seasons 2026 and 2027",
        "training_rows": int(len(train)),
        "training_players": int(train["athlete_id"].nunique()),
        "training_seasons": [2023, 2024, 2025],
        "excluded_postgame_feature": "ass_min (historical absence proxy inferred from actual same-game box score)",
        "formula": formula,
        "dispersion_theta": theta,
        "by_season": {},
        "cautions": [
            "The production R three-point GLM is fitted on all available seasons; this audit tests a temporally held-out fit.",
            "Historical pregame injury reports are unavailable; the post-game absence proxy is excluded.",
            "Player rows are correlated within games and players; these are descriptive metrics, not independent-sample confidence intervals.",
            "No betting-edge or profitability claim is made."
        ]
    }
    for season in [2026, 2027]:
        test = all_rows[all_rows["season"] == season].copy()
        if len(test):
            report["by_season"][str(season)] = evaluate_season(test, theta)
    os.makedirs("research", exist_ok=True)
    with open("research/player_threes_walk_forward.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    all_rows[all_rows["season"] >= 2026].to_csv(
        "research/player_threes_walk_forward_predictions.csv", index=False
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
