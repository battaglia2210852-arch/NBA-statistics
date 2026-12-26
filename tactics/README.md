# Tactical dependency research (not production)

The key-player study uses prior 25-team-game involvement in shooting/turnover
events, assist share and minutes to rank players. It compares past games played
or confirmed OUT using opponent/form-adjusted offensive/net ratings, estimated
pace, assist-to-field-goal ratio, eFG%, turnover rate and 3PA rate. These are
box-score **proxies**, not literal play types, touches, ball possession time,
or causal effects of a coach's system. The model tests four candidates with
the same frozen holdout and strict timestamped pregame reports. December 25
2026 is excluded from all scored outcomes and is a diagnostic only.

The optional NBA Stats source probe checks:
- NBA Stats Tracking: passing and touches/possession, with date filter request.
- NBA Stats/Synergy: team and player frequency/PPP for pick-and-roll handler,
  roll man, isolation, transition, spot-up, handoff, post-up, cut and off-screen.
- Lakers advanced on/off splits.

Official source documentation:
https://www.nba.com/stats/teams/ball-handler
https://www.nba.com/stats/teams/passing
https://www.nba.com/stats/teams/touches
https://www.nba.com/stats/lineups/advanced

The NBA Stats web sources may reject automated access, return no data, or have
tracking gaps; verify data availability and usage permissions before continuous
ingestion. This job is not scheduled, does not use any Odds API credits, and
has no impact on the website. It stores a timestamped manifest in its restricted
workflow artifact. Its current-season playtype aggregates have no game-level
historical cutoff and therefore must NOT enter the backtest. The passing and
touch requests require verification that the date filter excludes later games.

Next dataset: dated game/possession-level playtype, touches, potential assists,
lineups, coach/team tenure and injury status/time (source and known-at timestamps).
Compare with confirmed player OUT vs played under the same coach, controlling
for opponent, home/away, rest, other absentees and roster changes. On/off within
games is useful but differs from fully absent games; lineup combinations,
substitution bias and sample sizes must be tracked. No causal claim should be
made from unadjusted splits. Validate on a new period before using any tactical
features in production; keep them in shadow mode first.
