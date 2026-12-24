#!/usr/bin/env python3
"""Paired same-game comparison: live-style team core vs research models A-E."""
import json
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, brier_score_loss, log_loss
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import live_team_walk_forward as live
import walk_forward as wf

MIN_TRAIN = 2400
MODELS = ("A", "B", "C", "D", "E")


def live_core_predict(train, test):
    # Mirror the live R team regressions: player-summed scores for training,
    # separate margin/total regressions and normal-CDF win probability.
    tr = train.copy()
    tr["margin_live"] = tr["home_live_pts"] - tr["away_live_pts"]
    tr["total_live"] = tr["home_live_pts"] + tr["away_live_pts"]
    pm, margin_sd = live.fit_lm(tr, test, live.FEATURES_MARGIN, "margin_live")
    pt, total_sd = live.fit_lm(tr, test, live.FEATURES_TOTAL, "total_live")
    p = np.clip(norm.cdf(pm / max(margin_sd, 1e-6)), 1e-6, 1-1e-6)
    return pm, pt, p


def metrics(y_margin, y_total, y_win, pm, pt, p):
    return {
        "games": int(len(y_win)),
        "margin_mae": float(mean_absolute_error(y_margin, pm)),
        "total_mae": float(mean_absolute_error(y_total, pt)),
        "winner_accuracy": float(accuracy_score(y_win, p >= 0.5)),
        "winner_brier": float(brier_score_loss(y_win, p)),
        "winner_logloss": float(log_loss(y_win, p, labels=[0, 1])),
    }


def bootstrap_delta(df, model, metric, reps=2000, seed=221):
    # delta = candidate loss - LIVE_CORE loss; negative favours candidate.
    if metric == "margin_mae":
        a = np.abs(df["margin"] - df[f"{model}_margin"]) - np.abs(df["margin"] - df["LIVE_margin"])
    elif metric == "total_mae":
        a = np.abs(df["total"] - df[f"{model}_total"]) - np.abs(df["total"] - df["LIVE_total"])
    elif metric == "winner_brier":
        a = ((df["home_win"] - df[f"{model}_p"])**2 -
             (df["home_win"] - df["LIVE_p"])**2)
    else:
        raise ValueError(metric)
    weeks = df["date"].map(lambda d: f"{d.isocalendar().year}-{d.isocalendar().week:02d}").to_numpy()
    clusters = [np.flatnonzero(weeks == w) for w in np.unique(weeks)]
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(reps):
        idx = np.concatenate([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))])
        samples.append(float(a.iloc[idx].mean()))
    return {
        "mean_delta_candidate_minus_LIVE": float(a.mean()),
        "ci95_low": float(np.quantile(samples, .025)),
        "ci95_high": float(np.quantile(samples, .975)),
        "bootstrap_unit": "ISO week clusters",
        "negative_favors_candidate": True,
    }


def main():
    live_matches, mismatches = live.load_live_style_matches()
    live_frame = live.build_live_core_features(live_matches)
    # Reuse the exact same reconstructed game set for A-E feature engineering.
    standard_matches = []
    for m in live_matches:
        standard_matches.append({
            "game_id": m["game_id"], "date": m["date"], "season": m["season"],
            "home": m["home"], "away": m["away"],
            "home_pts": m["home_pts"], "away_pts": m["away_pts"],
        })
    research_frame = wf.make_features(standard_matches)
    cols = ["game_id", "date", "season", "home", "away"]
    combined = research_frame.merge(
        live_frame[cols + ["home_live_pts", "away_live_pts", "diff", "somma", "elo", "bh", "bw"]],
        on=cols, how="inner", validate="one_to_one"
    )
    if len(combined) != len(research_frame) or len(combined) != len(live_frame):
        raise RuntimeError("The A-E and LIVE_CORE pipelines do not contain identical games")
    combined["month"] = combined["date"].map(lambda d: d.strftime("%Y-%m"))
    outputs = []
    for month in sorted(combined["month"].unique()):
        test = combined[combined["month"] == month].copy()
        train = combined[(combined["date"] < test["date"].min()) &
                         (combined["season"] >= 2024)].copy()
        if len(train) < MIN_TRAIN:
            continue
        y_margin = (test["home_pts"] - test["away_pts"]).to_numpy(float)
        y_total = (test["home_pts"] + test["away_pts"]).to_numpy(float)
        y_win = (y_margin > 0).astype(int)

        live_pm, live_pt, live_p = live_core_predict(train, test)
        out = test[["game_id", "date", "season", "home", "away"]].copy()
        out["margin"] = y_margin
        out["total"] = y_total
        out["home_win"] = y_win
        out["LIVE_margin"], out["LIVE_total"], out["LIVE_p"] = live_pm, live_pt, live_p

        for model in MODELS:
            features = wf.FEATURES[model]
            # Same training window and same games; A-E use official scoreboard targets.
            pm, pt, pw = wf.fit_predict(train, test, features)
            out[f"{model}_margin"] = pm
            out[f"{model}_total"] = pt
            out[f"{model}_p"] = pw
        outputs.append(out)

    if not outputs:
        raise RuntimeError("No common out-of-sample windows")
    pred = pd.concat(outputs, ignore_index=True).sort_values(["date", "game_id"]).reset_index(drop=True)
    results = {"LIVE_CORE": metrics(pred.margin, pred.total, pred.home_win,
                                    pred.LIVE_margin, pred.LIVE_total, pred.LIVE_p)}
    for model in MODELS:
        results[model] = metrics(pred.margin, pred.total, pred.home_win,
                                 pred[f"{model}_margin"], pred[f"{model}_total"], pred[f"{model}_p"])
    paired = {m: {metric: bootstrap_delta(pred, m, metric)
                  for metric in ("margin_mae", "total_mae", "winner_brier")}
              for m in MODELS}
    report = {
        "status": "completed",
        "method": "paired same-game expanding monthly walk-forward; identical games, test dates and training cutoff",
        "first_test_month": pred.date.min().strftime("%Y-%m"),
        "last_test_month": pred.date.max().strftime("%Y-%m"),
        "oos_games": int(len(pred)),
        "source_games": int(len(combined)),
        "training_minimum_games": MIN_TRAIN,
        "training_seasons": "season >= 2024, matching the live R team-model fit",
        "player_sum_vs_scoreboard_mismatch_sides": mismatches,
        "metrics": results,
        "paired_bootstrap_vs_LIVE_CORE": paired,
        "cautions": [
            "LIVE_CORE uses the live R feature and regression structure but excludes historical absence variables reconstructed from post-game box scores.",
            "A-E use their research feature sets and logistic win-probability model; LIVE_CORE converts its predicted margin to probability using a normal residual distribution.",
            "The same games, test windows and training cutoff are used for every model.",
            "This compares predictive performance, not betting profitability or market value."
        ]
    }
    with open("research/live_vs_abcde_paired.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    pred.to_csv("research/live_vs_abcde_paired_predictions.csv", index=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
