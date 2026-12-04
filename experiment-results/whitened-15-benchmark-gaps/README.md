# Whitened MuonH (refresh 15) vs. published benchmarks

Compares the step-zero "whitened-15" run — MuonH from random initialisation with the plain (unweighted) input covariance, a random 1/8 covariance sample refreshed every 15 updates, four H100s, seed 0, 3,125 updates, final validation loss 3.290754 — against published Track 3 baselines at matched evaluation updates. Benchmarks are Keller Muon #1 and #3, tuned Muon #36, original MuonH #5, tuned MuonH #37, K-Maxwell MuonH, and the paired fast–slow MuonH controls; multi-run benchmarks are averaged per update. Negative differences mean the whitened run is ahead.

## Files
- [`matched-validation.csv`](matched-validation.csv) — for each benchmark and shared update: whitened-15 loss, benchmark mean/min/max, the difference, and how many benchmark runs whitened-15 beats.
- [`validation-loss-gaps.png`](validation-loss-gaps.png) — whitened-15 loss minus benchmark loss over training, against Muon baselines (left) and MuonH baselines (right), with a zoom on the last 1,125 updates.
- [`validation-loss.png`](validation-loss.png) — validation-loss curves of whitened-15 and the benchmarks.

## Update rule
Run data and trainer: [../step0-pair/](../step0-pair/) (run `run/whitened-15/`, trainer [../step0-pair/source/train_pair.py](../step0-pair/source/train_pair.py)). The shared step-zero settings (learning-rate schedule, radius rule, sampling, damping) are written out in [../weighted-step0-refresh25/RUN_SETTINGS.md](../weighted-step0-refresh25/RUN_SETTINGS.md); whitened-15 differs only by using unweighted covariance and refreshing every 15 updates.
