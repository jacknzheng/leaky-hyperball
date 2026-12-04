# Figures and tables

## Seed-1 replication

Both MuonH runs used peak LR 0.0275. Final validation loss was 3.27664 with fixed radii and 3.27648 with learned radii. The archived seed-1 MuonC run reached 3.27667.

- [Seed-1 training and validation loss, weight and update norms, relative update, and median rotation](radius-replication-seed1.png)
- [Final radius change by transformer block on seeds 0 and 1](radius-replication-blocks.png)
- [Metrics by seed, method and update](radius-replication-metrics.csv) and [per-block trajectories](radius-replication-blocks.csv)
- Original per-matrix measurements for the [fixed-radius run](runs/s1-lr0.0275-postnorm-runpod/norms.jsonl) and [learned-radius run](runs/s1-lr0.0275-hyperradius-runpod/norms.jsonl)

## Figures

- [Median one-step rotation for the three optimizers](angular-change-seed0.png)
- [Learned and fixed radii on seed 0](learned-vs-fixed-radius-seed0.png)
- [Update / starting weight norm with fixed and learned radii](relative-weight-update-learned-vs-fixed-seed0.png)
- [Validation loss with fixed and learned radii](validation-loss-learned-vs-fixed-seed0.png)
- [Weight norm for each of the 12 transformer blocks](weight-norm-by-block-seed0.png)
- [Weight norm for each of the 72 matrices](weight-norm-by-matrix-seed0.png)
- [fine sweep seed0](fine-sweep-seed0.png)
- [gradient lr ratios 0275](gradient-lr-ratios-0275.png)
- [muon update to weight 0275](muon-update-to-weight-0275.png)
- [muonh vs muonc geometry](muonh-vs-muonc-geometry.png)
- [old weight vs new weight](old-weight-vs-new-weight.png)
- [postnorm vs muonc seed0](postnorm-vs-muonc-seed0.png)
- [radial corrections cooldown 025](radial-corrections-cooldown-025.png)
- [radial sweep](radial-sweep.png)
- [tangent step and radial corrections](tangent-step-and-radial-corrections.png)
- [tangential step and radial pull seed0](tangential-step-and-radial-pull-seed0.png)
- [training curves 0275](training-curves-0275.png)
- [validation loss vs muon muonh](validation-loss-vs-muon-muonh.png)
- [weight decay seed0](weight-decay-seed0.png)

## Tables

- [all-run-metrics.csv](all-run-metrics.csv)
- [all-run-results.csv](all-run-results.csv)
- [all-validation-loss.csv](all-validation-loss.csv)
- [fine-sweep-seed0.csv](fine-sweep-seed0.csv)
- [gradient-lr-ratios-0275.csv](gradient-lr-ratios-0275.csv)
- [learned-vs-fixed-radius-seed0.csv](learned-vs-fixed-radius-seed0.csv)
- [matrix-metrics.csv.gz](matrix-metrics.csv.gz)
- [measurements.csv](measurements.csv)
- [muon-update-to-weight-0275.csv](muon-update-to-weight-0275.csv)
- [paired-seeds-025-vs-0275.csv](paired-seeds-025-vs-0275.csv)
- [postnorm-vs-muonc-seed0.csv](postnorm-vs-muonc-seed0.csv)
- [radial-corrections-cooldown-025.csv](radial-corrections-cooldown-025.csv)
- [seed-replication-0275.csv](seed-replication-0275.csv)
- [seed-replication.csv](seed-replication.csv)
- [sweep-results.csv](sweep-results.csv)
- [validation-loss-vs-muon-muonh.csv](validation-loss-vs-muon-muonh.csv)
