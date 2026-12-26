# Phase 2 — verified set-play annotation (not completed yet)

Use only authorized film that shows the **whole possession**, including misses, foul/turnover and off-ball actions. No automated video downloads, no paywall bypass. The queue is sampled without reference to outcomes, stratified by team and focal-player condition, balanced across games. The evaluation key with outcome/condition is kept separate. The reviewer can of course see players on the court; it is not truly player-blinded.

For each possession:

1. Record the first intentional half-court action or clearly observed transition. Primary label: `pick_roll`, `handoff`, `isolation`, `post_up`, `off_screen`, `cut`, `transition`, `other`, `unknown`; if no full possession visible record `unknown`. Do not infer named sets from terminal shots. Record second action separately (e.g. pick-roll flowing into handoff).
2. Record ball handler, screener/roller/cutter, defense response where actually apparent.
3. Predefine successful execution as the intended offensive action creates a clear advantage (open shot, paint penetration, defender rotation, mismatch) irrespective of whether the shot goes in. Label `yes/no/unclear`; record the observed reason. Avoid deciding from the outcome alone.
4. Record confidence (high/medium/low) and reviewer. A second reviewer independently labels a subset; compare agreement on primary set and execution (Cohen's kappa), reconcile disagreements, report unknown/coverage rate.
5. Freeze annotations before joining evaluation_key. Estimate frequency, points per possession (includes zero-point possessions, turnovers and free throws as allocated by source), and successful-execution rate by team, coach, set and availability condition. Report sample sizes and game-cluster uncertainty; no causal claims or leaguewide generalization of a small pilot. Correct for multiple comparisons if interpreting individual schemes.

Historical academic validation resource: Supola et al. (2023), https://doi.org/10.1371/journal.pone.0281467, 462 annotated sequences on older SportVU footage/tracking; useful for definitions and a separate method benchmark, not current-coach measurements.
