# Whitened MuonH (refresh 15): per-matrix diagnostics

Training diagnostics for the step-zero "whitened-15" run: MuonH from random initialisation with the plain (unweighted) input covariance, a random 1/8 covariance sample refreshed on updates 1, 16, 31, …, 3,121, four H100s, seed 0, 3,125 updates (final validation loss 3.290754). Plots show how the covariance conditioning, its inverse-root gains, the weights and the layer outputs evolve, per matrix type (query, key, value, attention output, MLP expansion, MLP projection) with medians over the 12 blocks.

## Files
- [`family-medians.csv.gz`](family-medians.csv.gz) — per update and matrix type, the median over 12 blocks of: matrix LR, update norm, weight norm, relative update, damped condition number, covariance stable rank, relative output change on sampled inputs, rotation angle, and inverse-root gain spread.
- [`covariance-output.png`](covariance-output.png) — damped condition number, inverse-root gain ratio, covariance stable rank and output change (% of output RMS), median per matrix type.
- [`per-matrix-condition.png`](per-matrix-condition.png) — damped covariance condition number for every matrix.
- [`per-matrix-stable-rank.png`](per-matrix-stable-rank.png) — covariance stable rank for every matrix.
- [`per-matrix-gain.png`](per-matrix-gain.png) — inverse-root gain spread for every matrix.
- [`per-matrix-output-change.png`](per-matrix-output-change.png) — relative output change on sampled inputs for every matrix.
- [`weight-movement.png`](weight-movement.png) — weight norms and per-update movement.

## Update rule
Run data and trainer: [../step0-pair/](../step0-pair/) (run `run/whitened-15/`, trainer [../step0-pair/source/train_pair.py](../step0-pair/source/train_pair.py)). Shared step-zero settings: [../weighted-step0-refresh25/RUN_SETTINGS.md](../weighted-step0-refresh25/RUN_SETTINGS.md) (whitened-15 uses unweighted covariance, refresh 15).
