# Odds tracking — activation and validation

The updater archives the successful existing EU bulk and US event odds responses after receipt; no new API calls. JSONL files are append-only under odds_history/YYYY-MM-DD (UTC) and contain event, bookmaker, market, selection, player, line, decimal price, UTC observation and source update, scheduled tipoff and lead time. Live observations are excluded. The updater continues if archival writing fails and prints a warning without the URL/key.

The production workflow stages the archive and automatically refreshes odds_history_report.json. On GitHub, its schedule runs from the default branch. This change has no effect on existing predictions, website layout, quote.json or request frequency, and must be merged before scheduled collection starts. Check the first scheduled log for "snapshot archiviato"; a run without a paid request produces no new snapshot. The schedule itself does not imply a quote observation every 30 minutes. The existing request budget and supplemental one-time-per-game prop fetches are unchanged. Report generation is best-effort and does not prevent publishing. Archive growth and API data redistribution permissions should be reviewed before long-term use.

## Time analysis

Compare the chronologically last quote per time bucket with the final recorded event/market/region snapshot, only when the exact bookmaker, side, player and line still exist in the benchmark. The final snapshot must be within 60 minutes of scheduled tipoff for new observations and the event must have passed its scheduled start. This is not a verified closing line or a realized return. The report shows local Italian clock (DST-aware), time to tipoff, match coverage and event-weighted mean price ratios (earlier/final - 1). The benchmark bucket is excluded; changed lines cannot be directly compared. Each event gets equal weight; pair counts are not independent statistical observations. No automatic bets or changes to the forecasting model follow from the report. At least 100 matched events per market/bucket is an exploratory planning threshold, not proof; a later independent period and uncertainty estimates are required. Changes in line should be studied separately.

## Test and pilot

Run without credentials:
```sh
python3 -m unittest discover -s tests -p test_odds_tracking.py -v
```

Pilot data reconstructed from 43 sampled Git revisions of quote.json (see odds_legacy_sources.json). 70 distinct event/timestamp snapshots for 18 games on NBA dates 2026-12-22 and 2026-12-23. Legacy timestamps are request-era timestamps, not verified tipoff-relative times, and the final record is not verified closing. No prop history was reconstructed. Sampling can miss intermediate changes. Reproduce in a full Git clone:
```sh
python3 -m research.odds_legacy_report research/odds_legacy_sources.json --git-sources --output research/odds_legacy_report.json
```
The negative mean price ratios in the available buckets do not establish an exploitable time effect. The evening sample contains only one event and there is no comparable midnight sample. The matched totals coverage is low (24–38%); line changes and missing markets are excluded, not forced into comparisons.
