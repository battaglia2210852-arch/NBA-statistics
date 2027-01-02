# Jan 2: recovery verification and zero-credit balance reconciliation
Research only. No provider calls; no changes to main, live site, or workflow.
Input ae7981a519784aaf4af342a0cb60a5e61cd08b6c. The separate supervision
work already applied fix 73efbf4e187222af8f2a76008d46985fa505db3c.
Do not duplicate or revert it. Existing rollover and H1 unit tests: 5 passed.

## Actual recovery
On Jan 1, 7 cached December credits / 31 days = 0.226 < 2-credit
bulk gate, as confirmed at 3897312285b246992679407b62b9d135f14c5e2c.
The existing fix uses a paid odds call as month probe at most daily,
rather than waiting for old budget. It recovered at 23:58 UTC Jan 1
(00:58 Rome Jan 2). The Jan 2 cache as of 06:05 UTC shows
476 remaining, 10 Jan 2 events, 5 Jan 1 events; balance is from
cache, not verified by us directly with provider. On the completed Jan 1 slate:
32 receipts, 151 rows including 141 no-event, 6 fresh, 5 tight rows,
5 unique games, one already started at recovery. Both model and market
4/5 winners; model Brier .14994 vs market .19324, log loss .46967 vs .60062.
Four slates aggregate (latest tight per game): model 24/29 vs market 23/29
correct, Brier .14995 vs .15386; log loss .47541 vs .48788.
The improvement reverses the earlier 24-game result on this very small,
time-selected 5-game subset. No claim of superiority, calibration or edge;
exclude unmatched game from paired scores, report coverage 5/6.
Jan 1 fixed-horizon tight coverage 0/0/1/2, zero fresh prior official injury
archives for those three cells; older official reports existed for all three.
One acquisition after recovery covered 3/24 timing cells. Frozen scheduler
replay with retrospective one-call cap has 0 cells for either policy because
it reserves first acquisition for IDs. Disrupted day, not ordinary scheduling
validation; retain prior three-slate 24→42 simulation separately.

## Proposed optional safety refinement
The actual fix works. However it uses a paid bulk call to discover the balance,
may retry daily if provider confirms a low unchanged balance, initializes
opening balance by adding 2 rather than actual charge (which may be 0 for
empty data), and does not directly validate used/last-charge headers.
Official docs https://the-odds-api.com/liveapi/guides/v4/#get-sports state
the sports list is zero-credit and supplies remaining, used and last-charge.
No request was made. Prototype pure reconciliation refuses malformed/missing
headers, nonzero probe charge, non-200, stale timestamp, or cross-UTC-day response.
Uses authoritative balance even when unchanged or zero; never assumes 500.
Preserves ambiguous prior pending debits, day baseline, H1 reservation,
monthly floor and per-slate ceiling. Revision check is the compare-and-swap
contract only: persistent atomic transaction and serialized paid requests
are still necessary (not implemented). A conservative low verified balance
does not allow further spend; delayed reset/nonmonotonic response needs a
controlled fresh probe and explicit reconciliation, not an automatic grant.
10 mocked tests pass. No production recommendation without integration review.
The existing workflow already has an aggiorna concurrency group; audit
cross-workflow and persistence before integration. Provider events listing
also documented zero-credit; separate ID-seeding research, no live request.

## Reproduce
Extract audit.py from 7e8e3331e4de0f9fca817cbf8c31cf15c35907e2,
scheduler.py and study.py from 82b1f5079fd4da12d82b73fa56e3be23e81067a9,
and joint.py from b944b3937ac7423cf2137418506fb191a8caec02 into PRIOR.
Run `python research/dot_rollover_reconcile_20270102/study.py REPO PRIOR --out report.json`
on the pinned input commit. Run `python research/dot_rollover_reconcile_20270102/test_reconcile.py`.
Next: verify regular full slate after recovery and prototype true
forecast inputs/feature cutoff provenance, no extra odds credits.
