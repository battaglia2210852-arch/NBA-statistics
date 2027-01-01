# Jan 1 2027: joint cutoff availability and frozen timing replay

Research only, no additional odds requests and no changes to live model or main.
Input commit 2f74fd3623b757ae5228d4d4f1ef820f240419f5. Prior audit
7e8e3331e4de0f9fca817cbf8c31cf15c35907e2 and frozen scheduling policy
82b1f5079fd4da12d82b73fa56e3be23e81067a9. To reproduce, extract the
audit.py, scheduler.py and study.py files from their respective pinned commits
to an independent directory, then run:
`python research/dot_joint_cutoff_20270101/joint.py REPO PRIOR --out report.json`.
Input REPO must be checked out at the input commit.
`python research/dot_joint_cutoff_20270101/test_joint.py` tests the cutoff logic.

## Predeclared analysis
Use the existing chronological audit: latest tight pair per completed game;
exact game identities and no post-tip snapshots. Horizon windows are before
the target, inclusive, 60 minutes wide for 6h/3h and 30 minutes for 60m/30m.
Latest tight receipt per game/horizon selected before looking at injury data.
Tight = both quote/forecast and capture/quote distances <=10 min, as before.
Match injury snapshot by game ID, exact tip and team identities, with official
publication <= retrieval <= archive <= forecast label. Forecast label is a
rounded program-start proxy, not verified feature cutoff or actual completion.
Select latest prior snapshot regardless of its completeness; do not skip an
incomplete report in favor of old status. Separate <=10m prior archive from
older carry-forward (report publication age is separate). A nearby snapshot
after cutoff is not allowed as a feature. Compare explicitly listed status
changes as timing diagnostics only; no substitution for unlisted players.
No evidence that model consumed these archived reports. Do not infer injury
predictive lift from this availability audit.

## Results
Dec 31: 28 receipts, 171 rows, 77 fresh, 48 tight, 9 distinct games,
39 distinct fresh game/capture pairs; 9 games scored. Model and market
each 7/9, Brier .14626 vs .14704, log loss .46645 vs .46563.
Three slates, latest tight, 24 games: 20/24 model vs 19/24 market;
Brier .14995 vs .14566 and log loss .47661 vs .46439 (lower is better).
No independent game assumptions for repeated rows; small sample, no
demonstrated superiority. Market remains better on aggregate calibration
and sharpness as assessed by proper scores, not an isolated calibration test.
Dec 31 strict timing 6h/3h/60m/30m 3/3/0/0. Frozen timing policy 6→15
theoretical cells /36 on five bulk acquisitions (10 credits for either);
three days 24→42/96 cells with 15 acquisitions in each replay. This is
timing capacity under retrospectively reconstructed daily cap, assumed
calendar and receipt opportunities, not actual observed quote improvement.

Joint availability across three days (game-horizon cells, not 96 independent games):
| Horizon | Scheduled | Receipt | Tight market | Prior injury archive <=10m | Older prior both |
|--|--:|--:|--:|--:|--:|
| 6h |24|24|11|5|6|
| 3h |24|24|9|1|8|
| 60m |24|18|2|0|2|
| 30m |24|18|3|0|3|

All 25 tight cells had a nearby injury capture shortly after market receipt,
not before the conservative forecast label; 6 had a fresh prior archive
(from an earlier run), 19 only older prior snapshots. All 25 nearby reports
differed in PDF hash from the previous archive, but none had a publication
timestamp later than the cutoff. Two cells had explicit official status
changes between prior and subsequent archive; this is evidence of archive
timing risk, not proof the report was unavailable publicly or absent from
model input. Do not test injury lift from subsequent snapshots. Next: ensure
same-run injury collection and true feature cutoff/forecast completion are
recorded before assigning provenance; retain paired timing and H1 credit
guard, validate in shadow first, then gather a larger prospective cohort.
