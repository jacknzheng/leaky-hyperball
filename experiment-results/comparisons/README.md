# Covariance-preconditioner and weight-movement comparisons

Loose comparison tables and one plot. Three files compare covariance-preconditioned Muon continuations from the update-975 ordinary-Muon checkpoint at different covariance refresh intervals (every 1, 5, 15 and 25 updates) with ordinary Muon; one file holds per-matrix-type weight norms from two Strange Loop "delta" runs (`delta_inner_a0.5_s0`, `delta_outer_a0.5_s0`, seed 0, sampled every 25 updates through 3,250). Those are the [legacy delta-rule momentum runs](../legacy-results/delta/README.md). This folder does not record which trainer produced these runs; the refresh-interval labels match the [covariance cadence experiment](../covariance-cadence/README.md) (see also the [covariance Muon archive](../covariance-muon-archive/README.md)), where the update rules are documented.

## Files

- [weight-movement.png](weight-movement.png): combined relative update size and median matrix rotation per update, by refresh interval and for ordinary Muon.
- [weight-movement.csv](weight-movement.csv): per update from 976: combined weight norm, applied update norm, relative update (%), median rotation (degrees). Runs: Every 1, 5, 15, 25 and Ordinary Muon.
- [preconditioner-comparison.csv](preconditioner-comparison.csv): per matrix at each refresh (intervals 1, 5, 15): observed maximum preconditioner gain vs. the bound for a plain covariance, and how the gain grew.
- [strangeloop-weight-norms.csv](strangeloop-weight-norms.csv): mean Frobenius norm per matrix kind over the preceding 25 updates, sampled every 25 updates, for the two delta runs.
