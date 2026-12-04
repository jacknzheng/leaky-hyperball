# LR-proportional weight decay vs. Muon and MuonH benchmarks

Compares the best arm of the tuned-LR sweep, Muon with LR-proportional weight decay at peak LR 0.0275 (mean of seeds 0 and 1, final 3.275097), against the 10-run tuned Muon mean (3.278659) and 10-run tuned MuonH mean (3.278635). It also plots the learning-rate and weight-decay schedules of that arm. All curves end at update 3,250.

Update rule ("scheduled" rule): [../muon-reference-sweep/README.md](../muon-reference-sweep/README.md#update-rule).

## Files

- [scheduled-vs-muon-muonh.png](scheduled-vs-muon-muonh.png) / [.svg](scheduled-vs-muon-muonh.svg): validation-loss curves of the three methods.
- [scheduled-vs-muon-muonh.csv](scheduled-vs-muon-muonh.csv): plotted mean validation loss by method and update, with run counts.
- [lr-and-weight-decay-schedules.png](lr-and-weight-decay-schedules.png) / [.svg](lr-and-weight-decay-schedules.svg): matrix LR, weight decay and per-step shrink factor over training.
- [lr-and-weight-decay-schedules.csv](lr-and-weight-decay-schedules.csv): the same schedules per update (LR, λ, relative schedule, shrink coefficient γλ).
