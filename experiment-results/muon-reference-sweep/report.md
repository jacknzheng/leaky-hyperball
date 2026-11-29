# Results: reference-equilibrium weight decay for Muon

Completed production runs: 18 / 18. Each completed run used 3,250 updates and 1,703,936,000 training tokens. GPU smoke results are excluded from all loss comparisons.

Best two-seed mean validation loss: **3.275097**, method **scheduled**, peak LR **0.0275**. The correction beat fixed decay in 6/6 matched LR–seed comparisons and beat LR-proportional decay in 0/6.

| Peak LR | Fixed decay mean | LR-proportional mean | Radially corrected mean |
|---:|---:|---:|---:|
| 0.0225 | 3.278447 | 3.276411 | 3.277407 |
| 0.025 | 3.278645 | 3.276075 | 3.277387 |
| 0.0275 | 3.278436 | 3.275097 | 3.276784 |

All methods preserve the complete Muon update. The reference learning rate is each run’s peak LR; reference decay is 0.05. The same two seeds, data order, architecture, auxiliary AdamW settings, validation set, and cooldown schedule are used for each method.

| Peak LR | Seed | Fixed decay | LR-proportional decay | Radially corrected decay | Corrected − fixed | Corrected − LR-proportional |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0225 | 0 | 3.277668 | 3.275827 | 3.276724 | -0.000944 | 0.000897 |
| 0.0225 | 1 | 3.279226 | 3.276995 | 3.278090 | -0.001136 | 0.001095 |
| 0.025 | 0 | 3.278141 | 3.275482 | 3.276856 | -0.001285 | 0.001374 |
| 0.025 | 1 | 3.279149 | 3.276668 | 3.277917 | -0.001231 | 0.001249 |
| 0.0275 | 0 | 3.277479 | 3.274071 | 3.275748 | -0.001730 | 0.001677 |
| 0.0275 | 1 | 3.279393 | 3.276124 | 3.277819 | -0.001574 | 0.001695 |

Lower validation loss is better. Negative paired differences favor the correction. Two seeds are preliminary evidence; this sweep does not establish statistical significance or robustness outside this narrow LR interval.

![Learning-rate sweep](LOCAL_HOME/Documents/Codex/2026-11-26/referenced-chatgpt-conversation-this-is-an-3/outputs/muon-reference-sweep/lr-sweep.png)

## Norms and signed decay

| LR | Seed | Method | Hidden-weight change during cooldown | Negative matrix updates | Min λ | Max λ | Late / early gradient-to-weight ratio | Late / early Q-to-weight ratio |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|
| 0.0225 | 0 | baseline | -19.49% | 0.0000% | 0.050000 | 0.050000 | 0.954 | 1.255 |
| 0.0225 | 0 | radial | -8.53% | 0.0184% | -0.001615 | 0.051071 | 0.742 | 1.109 |
| 0.0225 | 0 | scheduled | +8.57% | 0.0000% | 0.000022 | 0.050000 | 0.535 | 0.939 |
| 0.0225 | 1 | baseline | -19.48% | 0.0000% | 0.050000 | 0.050000 | 0.859 | 1.255 |
| 0.0225 | 1 | radial | -8.54% | 0.0308% | -0.005077 | 0.051328 | 0.682 | 1.109 |
| 0.0225 | 1 | scheduled | +8.57% | 0.0000% | 0.000022 | 0.050000 | 0.496 | 0.939 |
| 0.025 | 0 | baseline | -22.00% | 0.0000% | 0.050000 | 0.050000 | 0.919 | 1.291 |
| 0.025 | 0 | radial | -10.42% | 0.0303% | -0.002072 | 0.051058 | 0.757 | 1.128 |
| 0.025 | 0 | scheduled | +7.62% | 0.0000% | 0.000022 | 0.050000 | 0.529 | 0.945 |
| 0.025 | 1 | baseline | -21.95% | 0.0000% | 0.050000 | 0.050000 | 0.919 | 1.291 |
| 0.025 | 1 | radial | -10.36% | 0.0231% | -0.005555 | 0.050950 | 0.673 | 1.128 |
| 0.025 | 1 | scheduled | +7.67% | 0.0000% | 0.000022 | 0.050000 | 0.500 | 0.945 |
| 0.0275 | 0 | baseline | -24.22% | 0.0000% | 0.050000 | 0.050000 | 1.014 | 1.325 |
| 0.0275 | 0 | radial | -12.11% | 0.0244% | -0.002523 | 0.050761 | 0.744 | 1.148 |
| 0.0275 | 0 | scheduled | +6.84% | 0.0000% | 0.000022 | 0.050000 | 0.522 | 0.950 |
| 0.0275 | 1 | baseline | -24.18% | 0.0000% | 0.050000 | 0.050000 | 0.854 | 1.325 |
| 0.0275 | 1 | radial | -12.09% | 0.0184% | -0.002664 | 0.050841 | 0.703 | 1.147 |
| 0.0275 | 1 | scheduled | +6.86% | 0.0000% | 0.000022 | 0.050000 | 0.509 | 0.950 |

Weight change compares pre-update norms at updates 975 and 3250. Ratio windows average 10 samples each: updates 1000–1225 and 3025–3250. Norms combine all 72 hidden matrices by the square root of the sum of squared entries. Per-matrix measurements are preserved in each run’s norms.jsonl. Negative-decay counts and λ extrema cover every update, not only the sampled steps.

The leading-order correction cancels explicit scheduled LR dependence in the equilibrium expression while holding b fixed. It does not make the measured ratio constant when b, gradients, and the training trajectory evolve. The raw gradient and the transformed Muon direction Q are separate measurements.

![Cooldown diagnostics](LOCAL_HOME/Documents/Codex/2026-11-26/referenced-chatgpt-conversation-this-is-an-3/outputs/muon-reference-sweep/cooldown-diagnostics.png)

## Exact-root diagnostic

The exact reference-matching root was logged but was not used for training. Across corrected runs, the largest sampled absolute difference from the applied decay was 4.15928662e-06. Invalid-root observations for nonzero matrices: 0. Zero-weight observations are marked undefined. This diagnostic matches the reference equilibrium expression at the current b; it does not prescribe a fixed matrix norm.

## Verification and compute

- 73 CPU algebra cases passed, including negative decay, zero weights, rectangular matrices, and tiny/zero learning rates.
- Eight-H100 full-model smoke passed with nontrivial cooldown. Restarted weights, both optimizer states, per-matrix counters, and RNG state matched uninterrupted execution exactly.
- Logged decay formulas, b values, and norm ratios were checked for every recorded matrix. Completed three-method groups have bit-identical logged measurements throughout the shared flat-LR prefix.
- Trainer-recorded compute totals 26.905 H100 GPU-hours. For the interrupted segment this is a lower bound through its last logged validation. Elapsed lease windows multiplied by eight total 32.801 GPU-hour equivalents, including provisioning waits, data staging, smoke, lost/replayed work, and orchestration; this is not a provider billing measurement.
- Hardware: eight H100s per experiment. Environment: the existing sl-probe-torch211 image. No new dataset download was needed.
- The resumed console’s per-step time divides by the global update count and is not a valid resumed-segment throughput estimate. Compute accounting uses elapsed time and lease duration instead.
- Dollar cost is not inferred from GPU-hours: the service reports account-level delayed billing shared with other active work.

## Execution interruption

The seed-0, LR-0.0275 LR-proportional run lost its GPU pod after update 2347. The service did not identify the cause. Its last complete checkpoint was at update 2000; the restarted run replays updates after that point. Original attempt logs are preserved alongside the resumed segment. This infrastructure interruption is not recorded as optimizer divergence. The restart reproduced step-2000 validation and all 13 overlapping measurement snapshots exactly before the two segments were combined. A later slot-allocation conflict was retried before training began; it lost no training work. Queue and machine-startup delays extended elapsed completion time.

## Files and reproducibility

See experiment.md for the full design and root formula; train.py for the actual trainer; test_optimizer.py and check_smoke.py for verification; results.csv for per-run results and checkpoint paths; paired-results.csv for matched comparisons; curves.csv for aggregate diagnostics. Raw logs and full-precision validation records live in runs/<name>/. Source checksums are recorded in each result and checkpoint.

Final checkpoints remain under /scratch/checkpoints/jackzheng/muon-reference-20261126/ on Strange Loop. They include the model, AdamW state, rank-local Muon state, RNG, data position, source digest, and READY completeness marker. No checkpoint from the older norm-preserving adaptive-decay study was used.
