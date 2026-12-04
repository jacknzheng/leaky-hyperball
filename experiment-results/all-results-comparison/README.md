# All Muon weight-decay runs vs. Muon and MuonH benchmarks

Plots every completed run of the three Muon weight-decay rules (fixed, LR-proportional, radially corrected) against the repository's tuned Muon and tuned MuonH benchmarks. It pools 18 runs from the tuned-LR sweep (LR 0.0225 / 0.025 / 0.0275, seeds 0 and 1) and 6 runs from the high-LR sweep (LR 0.35 / 0.4, seed 1 only), plus 10 Muon and 10 MuonH benchmark runs (seeds not recorded; identified by UUID). All runs are 3,250 updates.

Update rules: [../muon-reference-sweep/README.md](../muon-reference-sweep/README.md#update-rule) and [../muon-high-lr-sweep/README.md](../muon-high-lr-sweep/README.md#update-rule).

## Files

- [comparison-notes.md](comparison-notes.md): what is pooled, benchmark settings, benchmark means.
- [all-results-vs-muon-muonh.png](all-results-vs-muon-muonh.png) / [.svg](all-results-vs-muon-muonh.svg): final validation loss of every run, with benchmark means.
- [all-training-curves.png](all-training-curves.png): validation curves averaged per method and LR.
- [all-final-results.csv](all-final-results.csv): final loss, source path and SHA256 for all 44 runs.
- [all-validation-curves.csv](all-validation-curves.csv): every parsed validation point.
- [benchmark-summary.json](benchmark-summary.json): benchmark mean, SD, min, max (Muon 3.278659, MuonH 3.278635; 10 runs each).
