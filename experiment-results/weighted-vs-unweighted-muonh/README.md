# Weighted vs. unweighted covariance with MuonH

Compares MuonH with the weighted covariance (each token divided by its squared output size) against MuonH with the plain, unweighted covariance. Both resume from the same step-975 ordinary-Muon checkpoint, seed 0. Note the settings are not matched: weighted uses full-batch covariance refreshed every 25 updates at peak LR 0.018 (final 3.283484 at update 3250); unweighted refreshes every update at peak LR 0.0275 and its record ends at update 3150 (3.334926).

## Files
- [`validation.csv`](validation.csv) — validation loss of both runs at each shared evaluation, and their difference (unweighted column empty after 3150).
- [`validation-overlay.png`](validation-overlay.png) — full trajectories, first updates, and last recorded evaluations of the two runs.
- [`matched-refresh25.png`](matched-refresh25.png) — a different pair: weighted vs. unweighted runs from the *matched-step* experiment (output-change-sized MuonH steps, refresh 25), which stopped early at update 1200 (weighted) and 1025 (unweighted).

## Update rules
- Weighted, refresh 25: [../covariance-muon-archive/weighted-muonh/README.md](../covariance-muon-archive/weighted-muonh/README.md)
- Unweighted, refresh 1: [../covariance-muon-archive/full-muonh-plain/README.md](../covariance-muon-archive/full-muonh-plain/README.md)
- Matched-step pair: [../matched-step/RESULTS.md](../matched-step/RESULTS.md)
