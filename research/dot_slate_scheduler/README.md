# Calendar-aware quote timing, offline candidate (2026-12-30)

**No live changes, no API requests, no additional credits.** This is a timing-policy prototype, not a change to model probabilities or proof of higher accuracy. Base commit: 8caef42572ba2a4e6a31654b19bf6e153f5871a5.

## Fixed policy
- Mandatory initial bulk capture when a game is within 14 hours, to preserve event IDs for the separately budgeted H1 workflow.
- With a hard external call allotment, reconsider at each actual opportunity; prioritize unique game-horizon cells. Targets are 6h/3h (60-minute early tolerance) and 60m/30m (30-minute early tolerance); never use future/post-target observations. Weights 1/1/2/2 prioritize the last hour; nominal future opportunity spacing fixed at 45 minutes. No actual later receipt timestamps enter the decision.
- Future candidate times are hypothetical; greedily choose new coverage, tie earlier. The policy cannot ensure an opportunity occurs. Never spend a second slot merely to duplicate captured cells.
- Production integration still needs a persisted per-slate budget and atomic accounting of actual successful/charged requests, using existing remaining-month/daily caps and protecting initial+late H1. Grant only the residual number of bulk calls (2 credits each); 2/3/5 in the scenario are controlled envelopes, **not** recommendations or new spending.

## Results
Archived moneyline receipts: only Dec 29 spans the entire pregame sequence. With the same realized cap of five calls (10 bulk credits), actual timing capacity is 13/36 game-horizon cells; causal replay on recorded receipt-time opportunities gets 18/36 (+38.5%), with per-horizon 3/6/6/3 instead of 6/4/0/3. Prior hindsight optimization got 21/36 but is not a causal policy. Dec 28 incomplete, Dec 30 unfinished at snapshot: not evidence of full-day improvement.

Separate sensitivity: 15 archived December slates (116 games), using archived tip times assumed known at outset and simulated opportunities from first tip minus 14h. Nominal candidate cadence fixed at 45 min before evaluating. Under shifted Dec 29 receipt gaps (median 46.8 min) and 3 bulk calls/slate, 15/464 cells for 3h baseline vs 128/464 candidate (45 calls each; 90 hypothetical credits each). Regular 30-minute and 60-minute gaps: 28→190 and 66→196 respectively, with same 45 calls each. At 2 or 5 call caps see report; 5 calls under regular60 uses 75 vs baseline 73, within cap but not identical spend. These are hypothetical timing comparisons with no real extra prices; archives limited, timing pattern derived from one day, no independent prospective validation. Early unused budget can produce zero target windows for the 3h baseline; that is an artefact of the controlled envelope, not an actual market result.

The replay approximates decision time with full receipt completion timestamp; a real quote request may occur earlier and provider freshness is not guaranteed. Cell count weights overlap of windows as separate targets, never independent samples. Original implementation retains source ages and excludes stale quotes. Additionally record feature cutoff and actual forecast completion, API request receipt and per-book source update separately: currently the display label uses program start, not actual computation. ESPN tip (and oriented teams/unique event) is cutoff; +10-minute provider schedule offset is not an observation-time difference. Never compare quotes after tip, never backfill a missed window.

## Validation before rollout
Four unit tests: window boundaries and post-tip exclusion; first call/cap; causal prefix invariance; no duplicates or excess calls. Re-run:
```sh
python -m unittest discover -s research/dot_slate_scheduler -v
python research/dot_slate_scheduler/study.py . --out /tmp/quote-timing.json
```
Next shadow-run policy on future actual workflow opportunities without making extra calls, compare timing coverage and opportunity latency. Then design and test budget integration, especially UTC rollover, failed/retried calls, and H1 reservations. No candidate promotion from these replays alone.
