# Walk-forward research protocol

- A: pregame Elo, attack/defence ratings and rest.
- B: A plus raw recent form over 5 and 10 games.
- C: B plus opponent-adjusted pregame residual form.
- D: C plus rolling residual volatility.
- E: D plus exponentially weighted recent surprise and last-game residual.

Evaluation uses expanding monthly training windows. All same-date features are generated before any result from that date updates team state. Historical injury proxies inferred from box scores are excluded because they are not reliable pregame availability records.
