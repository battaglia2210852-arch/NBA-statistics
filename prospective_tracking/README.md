# Prospective research protocol, frozen 2026-12-27

This is a research gate, **not an active prediction feed**. The baseline and
candidate forecasts must be emitted by a live, point-in-time pregame pipeline,
not by reconstructing today's historical tables. A raw daily source snapshot is
not itself a forecast or proof of pregame availability for another historical day.

* Candidate: V_MATCHED_ABSENCE as specified in adjusted_tracking/study.py.
* Require >=3 earlier matched absence games and >=30 overlap shot attempts per
  player/team/coach. Ineligible cases are unchanged relative to I_OPPORTUNITY.
* Snapshot manifest: actual UTC completion time and SHA-256 per data set,
  plus chronological game receipts. No future-dated injury or tracking input; injury report must be no more than 24 hours old.
* Each game has one frozen receipt at least 30 minutes before tipoff; store the
  receipt and source manifests in a trusted timestamped archive. The receipt
  checksum detects accidental alteration but alone is not proof of storage time.
* Evaluate the **next independent** 300+ completed games with >=100 supported
  key-out games and >=8 weeks. Do not select or tune candidates on this sample.
* Primary metric: paired log loss; weekly cluster bootstrap upper bound below
  zero for supported cases. Overall log loss must not degrade, and supported
  accuracy cannot fall by more than 2 percentage points. Compare with
  contemporaneous closing (no-vig) probabilities where archived.
* Run review before any production change, even if the gate is met.
* Missing source/unknown key status must remain unsupported rather than imputed.

`python -m prospective_tracking.ledger freeze --forecasts live_forecasts.json --manifest snapshot/manifest.json --out receipts.json`

Inputs: array of rows with game_id, tipoff (timezone-aware), injury_report_at,
baseline_p, candidate_p, key_out (boolean), supported (boolean). This command
uses actual UTC now, not a caller-provided historical time. Save receipts in
a trusted remote archive. Replaying a historical data file cannot satisfy the
pre-tip time check.

`python -m prospective_tracking.ledger score --receipts receipts.json --outcomes outcomes.json --out score.json`

Outcomes: game_id, observed_at, home_win (0/1), optional market_p (no-vig) and
market_at (timezone-aware, within the final 15 minutes before tipoff; stale prices excluded). Results currently unavailable:
no independent future predictions have been connected or frozen. The workflow
that captures daily shots is separate from the forecast pipeline.
