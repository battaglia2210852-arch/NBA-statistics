# Dec 31 independent daytime check (research only)

Data snapshot main commit `09fa0a8c3b8a6b36ddf371f2298ebf2290590085`. Prior policy frozen before final Dec 30 results: `82b1f5079fd4da12d82b73fa56e3be23e81067a9`; prior audit `7e8e3331e4de0f9fca817cbf8c31cf15c35907e2`. No new odds requests, main/site changes, or betting actions.

## Results
- Dec 30: 30 receipts, 151 rows, 58 fresh, 34 tight (6 unique games, all final). Latest valid per game: both 5/6 accuracy; model Brier 0.14172/log loss 0.45950, market no-vig 0.13845/0.44971. The two complete slates together: 15 games, model 13/15 vs market 12/15, Brier 0.15216 vs 0.14482, log loss 0.48270 vs 0.46365. Too small for significance or claims of superiority. Quote and forecast recorded within 10 min, using the existing archived timestamp label (not proof of exact computation time).
- Dec 30 tight fixed horizons 6h/3h/60m/30m: 2/2/2/0 unique games. Provider schedule offset +10 minutes on 131 identified records; 20 lacked an archived event. Do not equate offset with observation delay.
- Frozen scheduler replay on Dec 30 receipt opportunities, same retrospective five-call envelope: 5→9 timing cells out of 24, per horizon 1/2/2/0→2/1/4/2. Dec 29 previous replay 13→18/36. Combined 18→27/60 (+50%) with 10 hypothetical bulk requests both policies. Actual odds at counterfactual times are not available; no gain in prediction accuracy claimed. This is a new finished-day check of fixed policy, not pristine validation (partial day was already observed before freeze). Real-time cap must be determined without hindsight.
- Official reports: at six hours, 4/6 games had both teams submitted and timestamp provenance; three hours 6/6; one hour 5/6; 30 minutes 4/6. Latest pre-target evidence only, two six-hour team reports explicitly not submitted. Availability is not predictive efficacy; no same-time injury-to-market join. Next: test status transitions/severity and minutes projections prospectively.
- Budget gate prototype reserves H1, holds ambiguous debit and counts attempts, uses a precommitted per-slate bulk-call ceiling AND existing UTC daily allowance as well as a conservative 10-credit floor. Five unit tests passed (daily reserve, pending, UTC/month rollover, inconsistent balance, cap). It is **not wired to production**. Persistent atomic reservation/reconciliation and verification of H1 reserve quantity and actual provider charges still required.

## Reproduction
Use the input commit and prior scripts below. Create a temporary directory, then run:
```sh
git show 7e8e3331e4de0f9fca817cbf8c31cf15c35907e2:research/dot_sync_timing/audit.py >/tmp/audit.py
git show 82b1f5079fd4da12d82b73fa56e3be23e81067a9:research/dot_slate_scheduler/scheduler.py >/tmp/scheduler.py
git show 82b1f5079fd4da12d82b73fa56e3be23e81067a9:research/dot_slate_scheduler/study.py >/tmp/study.py
python research/dot_sync_validation_20261231/validate.py /path/to/pinned/main /tmp --out /tmp/validation.json
python -m unittest discover -s research/dot_sync_validation_20261231 -v
```
Fetch prior branch commits before running. Report counts distinct games, not repeated rows. No external API required.
