# Radial Muon on modded-nanogpt

[Browse all experiment results and logs](experiment-results/README.md), including the step-zero weighted versus unweighted comparison, matched-step trials, and earlier optimizer sweeps.

## Spike-capped MuonH runs

These seed-zero runs used a peak matrix learning rate of 0.018. Every refresh estimated covariance from one eighth of the current batch. The input preconditioner reduces the contribution of high-variance directions before the matrix sign. The two-sided variant also applies it after the matrix sign.

| Preconditioner | Normalize update | Refresh every (updates) | Validation loss at 3,250 ↓ |
|---|---|---:|---:|
| Input only | Yes | 5 | [3.274371](experiment-results/spike-capped-muonh/normalized-input-refresh-ablation/refresh5/inner/result.json) |
| Input only | Yes | 15 | [3.274692](experiment-results/spike-capped-muonh/input-only-full/RESULTS.md) |
| Input only | Yes | 25 | [3.274996](experiment-results/spike-capped-muonh/normalized-input-refresh-ablation/refresh25/inner/result.json) |
| Input only | No | 15 | [3.289326](experiment-results/spike-capped-muonh/input-only-no-update-normalization/RESULTS.md) |
| Two-sided | Yes | 10 | [3.280486](experiment-results/spike-capped-muonh/refresh10/RESULTS.md) |
| Two-sided | Yes | 15 | [3.280080](experiment-results/spike-capped-muonh/RESULTS.md) |

At refresh-15, removing update normalization raised final loss by 0.014634. With normalization enabled, the full spread across refresh intervals was 0.000625 on this seed. [Validation curves and refresh timings](experiment-results/spike-capped-muonh/normalized-input-refresh-ablation/RESULTS.md)

An earlier normalized input-only run at refresh-15 stopped after 990 updates. Its last measured validation loss was 3.710331 at update 875. [Partial run and logs](experiment-results/spike-capped-muonh/stopped-inner-only/README.md)

## Radial Muon and earlier covariance experiments

The [earlier covariance-preconditioned Muon experiments](experiment-results/covariance-muon-archive/README.md) include full-batch and sampled covariance estimates, 1/5/15/25-update refresh schedules, radius constraints, plain-input covariance ablations, trainer snapshots, plots, and compressed per-matrix measurements. Weighted covariance + MuonH reached 3.28348 with a full-batch 25-update refresh and 3.28376 with a random one-eighth sample.

This repository contains training code, measurements and figures for three Muon variants on the 3,250-update modded-nanogpt Track 3 setup.

| Final validation loss at update 3,250 (lower is better) | Seed 0 | Seed 1 |
|---|---:|---:|
| MuonC with adaptive radial weight decay | 3.27479 | 3.27667 |
| Modified MuonH with a fixed radius per matrix | 3.27473 | 3.27664 |
| Modified MuonH with a learned radius per matrix | 3.27475 | 3.27648 |

At peak Muon learning rate 0.0275, fixed and learned radii shared each seed’s update-975 checkpoint and first update. Radius learning started at update 977. It lowered final loss by 0.00016 on seed 1 and raised it by 0.00002 on seed 0. These two seeds leave the loss advantage unresolved. The separate MuonC sweep includes seven seeds at this learning rate.

The geometry repeated across seeds. Learning the radius increased the combined weight norm by 5.54% on seed 0 and 5.83% on seed 1. On both seeds the first six transformer blocks shrank and the last six grew. At the final seed-1 update, the median matrix rotation was 0.000285° with learned radii and 0.000277° with fixed radii. See the [per-block comparison](experiment-results/radial-muon/outputs/muon-radial/radius-replication-blocks.png) and [measurements for both seeds](experiment-results/radial-muon/outputs/muon-radial/radius-replication-metrics.csv).

![Seed-1 loss, weight norm, update norm, relative update and median rotation](experiment-results/radial-muon/outputs/muon-radial/radius-replication-seed1.png)

### Results and measurements

| Download | Contents |
|---|---|
| [Run index](experiment-results/radial-muon/outputs/muon-radial/all-run-results.csv) | Final validation loss, seed, learning rate and method for all 22 completed runs |
| [Validation curves](experiment-results/radial-muon/outputs/muon-radial/all-validation-loss.csv) | All 801 recorded validation losses, including the restored checkpoint evaluations |
| [Per-update metrics](experiment-results/radial-muon/outputs/muon-radial/all-run-metrics.csv) | 2,707 logged updates across the runs, with combined Muon weight, update and gradient norms, update/weight ratio, and median matrix rotation |
| [Per-matrix metrics, gzipped CSV](experiment-results/radial-muon/outputs/muon-radial/matrix-metrics.csv.gz) | 194,904 observations with matrix names, weight lengths before and after the step, actual displacement, rotation angle, raw gradient norm, Muon proposal norm, radial alignment and decay. Learned-radius runs also record the radius gradient and target |
| [Original measurements by run](experiment-results/radial-muon/outputs/muon-radial/runs) | The original numeric JSONL, logged configurations, validation and timing lines, and run summaries |
| [Figures and comparison tables](experiment-results/radial-muon/outputs/muon-radial/RESULTS.md) | Plots for the LR sweep, seed comparison, radius changes, block and matrix norms, gradient norms, and angular steps |
| [Training code and reproduction commands](experiment-results/radial-muon/README.md) | Exact trainer snapshots, checkpoint convention and launch commands |

Each run measures the same 72 hidden weight matrices. A weight norm is the Frobenius norm, the square root of the sum of squared entries. A combined norm applies the same calculation over all 72 matrices. Update norm measures the distance between the old and new weights after the full optimizer step. In the older MuonC runs, this distance is reconstructed from the two recorded norms and their angle. The matrix table records the method in `update_norm_source`. Angles are in radians in the data and degrees in the angular plot. Undefined angles, for example for an initially zero matrix, have empty CSV cells.

The runs logged validation loss on held-out tokens. The two seed-1 MuonH runs also saved mean training-batch loss at 93 updates each. The earlier runs recorded validation loss only as a loss metric. The production tables cover the portions recorded by each run. Earlier observations for the seed-0 LR-0.025 fork are available in the separate [reference trajectory](experiment-results/radial-muon/outputs/muon-radial/reference-prefix), shared through update 975. The [smoke-test measurements](experiment-results/radial-muon/outputs/muon-radial/smoke) cover checkpoint replay with a smaller batch.

To regenerate the combined tables and angular plot, run `python work/export_metrics.py` from `experiment-results/radial-muon/`.
