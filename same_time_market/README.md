# Same-time moneyline audit (research only)

No odds calls; existing production odds_history and prospective observations/receipts/outcomes only.
At T-360, T-180, T-60, T-30 min compare forecasts captured no later than cutoff, generated within
120/120/60/60 min, captured within 60/60/30/30 min. Require at least two contemporaneous complete
two-way bookmaker moneylines for the exact oriented team pair and UTC tip, one event ID; each source
update must be dated within the same 60/60/30/30 minute window and no later than receipt. Take median
of individually de-vigged home probabilities. No fallback to closing or inferred historical price.
No book mixing between timestamps. Same-game scoring only with archived outcome linked to checked
receipt and same tip and team orientation. Games discovered later are visible in no_earlier_forecast;
coverage is restricted to games seen by the shadow collector, and outcomes to games with final receipts.
Cross-window skill comparisons require the common completed cohort. Report missingness and do not infer
a winner for unscored observations. This audit cannot by itself attribute differences to injuries.
Thresholds are prespecified operational freshness guards, not tuned for outcomes.

Sensitivity audit (separately reported): provider scheduled tip may differ from NBA calendar by
up to 15 minutes, established from the strict diagnostic. Require unique oriented game and
provider event ID as of cutoff; use the NBA tip for windows and exclude at or after the earlier
of official and provider start. This is not a verified exact-event mapping and must not replace
the primary strict results until the source schedule conventions are independently confirmed.
