# Combined comparison

Includes all 24 completed runs from this chat and 20 repository benchmark runs. Current low-LR points use seeds 0 and 1; high-LR points use only seed 1. The earlier, different adaptive-decay experiment in the adjacent chat is not pooled with this formula.

All runs use 3,250 steps, 524,288 tokens per update, and 10,485,760 validation tokens. The repository benchmark files identify independent runs by UUID; no numeric seed pairing with this chat is assumed. Repository losses are logged to five decimal places; current losses are recorded at full JSON precision.

Repository Muon is result #36: LR .025, decay .05, auxiliary AdamW LRs .7/.004/.015, 70% cooldown. MuonH is result #37: matrix LR .018, full-run matrix cooldown, auxiliary LRs .91/.0064/.0195 and 85% auxiliary cooldown, with per-module initialization and a hyperball norm constraint. MuonH is a separately tuned baseline, not a controlled change to decay alone.

The final-results plot shows every individual run and a short mean bar; horizontal reference lines show repository means. The right panel is explicitly magnified. The training plot averages runs within each method/LR and uses identical axes across panels.

| Benchmark | Runs | Mean final loss | Sample standard deviation |
|:--|--:|--:|--:|
| Repository Muon | 10 | 3.278659 | 0.001343 |
| Repository MuonH | 10 | 3.278635 | 0.001252 |

Data and provenance, including source paths and SHA256 hashes, are in all-final-results.csv. All raw parsed validation points are in all-validation-curves.csv. Benchmark source directories:
- LOCAL_HOME/ML/nanogpt-speedrun/modded-nanogpt/records/track_3_optimization/results/20260610_tuned_baseline_3250
- LOCAL_HOME/ML/nanogpt-speedrun/modded-nanogpt/records/track_3_optimization/results/20260611_muonh_tuned_aux_3250
