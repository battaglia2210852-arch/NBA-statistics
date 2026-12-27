# NBA Offensive Quality Model
Research only. Fixed hierarchical historical shot make-rate by shot value, terminal subtype and distance band; shooter-adjusted probability uses the player's prior residual, shrunken toward zero. All parameters use data strictly from before the date of the recorded shot, including free throw expected success. Shot type and distance describe the opportunity that actually occurred, not an available feature before the shot. No made-shot assist marker, score result or tracking feature used to estimate expected make probability.

- **I:** E + recent team expected opportunity points per 100 observed possessions with FGA/FTA volume and zero-attempt possessions included.
- **J:** I + prior change in teammate shot opportunity quality when a star sits/is confirmed out, excluding own shots and ambiguous substitution times.
- **K:** J + residual conversion effects, adjusted for historical shooter skill. Quality and shot conversion are distinct.
- All games use same historical paired sample; exact prior B/E reproduction required. This is exploratory, not independent validation.
- Not true EPV before the possession: no passes, touches, defender distance or tracking. Historical team opportunity yield includes realized attempts, so cannot predict the same game's expected points from actual attempts before it occurs. Pregame features use prior dates exclusively.
- No production edits or market odds training. Actual set-play annotation requires authorized full possession film, not short made-shot highlights.
