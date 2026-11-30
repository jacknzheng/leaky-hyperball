# Leaky Hyperball experiment results

The step-zero comparison used seed 0 and the 3,125-update MuonH schedule. With a random one-eighth covariance sample refreshed every 25 updates, weighted MuonH finished at **3.28869** and unweighted MuonH at **3.28917**. The samples matched on all four ranks at all 125 refreshes. [Loss overlay](weighted-step0-refresh25/validation-comparison.png) · [Matched evaluations](weighted-step0-refresh25/validation-comparison.csv) · [Verification](weighted-step0-refresh25/verification.json).

## MuonC and modified MuonH adaptations

Final validation loss at update **3,250**, with peak matrix learning rate **0.0275**. The mean uses seeds 0 and 1 for all three methods. Lower is better.

| Adaptation | Seed 0 | Seed 1 | Two-seed mean |
|---|---:|---:|---:|
| MuonC · adaptive radial weight decay | [3.27479](../radial-muon/outputs/muon-radial/runs/s0-lr0.0275-adaptive/result.json) | [3.27667](../radial-muon/outputs/muon-radial/runs/s1-lr0.0275-adaptive/result.json) | 3.275730 |
| Modified MuonH · fixed radius per matrix | [3.27473](../radial-muon/outputs/muon-radial/runs/s0-lr0.0275-postnorm/result.json) | [3.27664](../radial-muon/outputs/muon-radial/runs/s1-lr0.0275-postnorm-runpod/result.json) | 3.275685 |
| Modified MuonH · learned radius per matrix | [3.27475](../radial-muon/outputs/muon-radial/runs/s0-lr0.0275-hyperradius-runpod/result.json) | [3.27648](../radial-muon/outputs/muon-radial/runs/s1-lr0.0275-hyperradius-runpod/result.json) | 3.275615 |

Learning the radius raised loss by 0.00002 on seed 0 and lowered it by 0.00016 on seed 1. The [22-run radial index](../radial-muon/outputs/muon-radial/all-run-results.csv) includes the full MuonC learning-rate sweep and all seven MuonC seeds at 0.0275. The separate [adaptive Hyperball study](adaptive-hyperball/GPU_RESULTS.md#results) reports the 3,325-update runs that learned the radius, learning rate, or both.

## Step-zero MuonH settings and PR sources

Both seed-0 runs trained for 3,125 updates from the same initial weights. They estimated covariance from the same random ⅛ of each batch every 25 updates, retained 95% of the previous estimate per refresh, and used 1% relative damping. The weighted run divided each token’s contribution by its squared output norm, with a numerical floor. Final validation loss was **3.288687 weighted** and **3.289172 unweighted**.

| Setting | What the two runs used | Source |
|---|---|---|
| Hidden-matrix learning rate | Warm up to 0.030, hold through update 200, decay to 0.006 at schedule index 1,750, then decay linearly toward zero at 3,125. | [Fast–slow MuonH schedule, PR #351](https://github.com/KellerJordan/modded-nanogpt/pull/351) |
| Hyperball radius | Fix each hidden matrix’s radius at its initial norm and project back to that radius after each update. | [Original MuonH, PR #267](https://github.com/KellerJordan/modded-nanogpt/pull/267) |
| Auxiliary AdamW | Base learning rates of 0.7 for embeddings, 0.004 for the head and 0.015 for one-dimensional parameters. Weight decay was 0.001. | [Tuned Muon recipe, PR #323](https://github.com/KellerJordan/modded-nanogpt/pull/323) |

Track 3 result #37 is the separate **3,250-update tuned MuonH benchmark**. It used a matrix peak learning rate of 0.018 and retuned auxiliary AdamW. [Benchmark PR #324](https://github.com/KellerJordan/modded-nanogpt/pull/324) · [Full settings, covariance rules, and run records](weighted-step0-refresh25/RUN_SETTINGS.md)

## Step-zero runs and matched-step trials

| Series | Arm | Status | Last validation update | Validation loss |
|---|---|---|---:|---:|
| Spike-capped MuonH · seed 0 | [Inner + outer, refresh every 15](spike-capped-muonh/RESULTS.md) | completed | 3,250 | [3.280080](spike-capped-muonh/validation-comparison.csv) |
| Spike-capped MuonH · seed 0 | [Inner + outer, refresh every 10](spike-capped-muonh/refresh10/RESULTS.md) | completed | 3,250 | 3.280486 |
| Spike-capped MuonH · seed 0 | [Inner only, refresh every 15](spike-capped-muonh/stopped-inner-only/README.md) | stopped after 990 updates | 875 | 3.710331 |
| Benchmark · seed 0 | [Tuned Muon](muon-reference-sweep/runs/s0-lr0.025-baseline/result.json) | completed | 3,250 | 3.278141 |
| Benchmark · 10 runs, seeds undocumented | [Tuned MuonH](https://github.com/KellerJordan/modded-nanogpt/pull/324) | completed | 3,250 | 3.278635 (mean) |
| Step zero | [weighted-25](weighted-step0-refresh25/weighted25/validation.jsonl.gz) | completed | 3,125 | 3.288687 |
| Step zero | [whitened-25](step0-pair/run/whitened-25/validation.jsonl.gz) | completed | 3,125 | 3.289172 |
| Step zero | [whitened-15](step0-pair/run/whitened-15/validation.jsonl.gz) | completed | 3,125 | 3.290754 |
| Step zero | [whitened-5](step0-pair/run/whitened-5/validation.jsonl.gz) | completed | 3,125 | 3.298554 |
| Step zero | [muon](step0-pair/run/muon/validation.jsonl.gz) | partial record | 1,500 | 3.496017 |
| Matched step from 975 | [control-d1e6](matched-step/results-control-d1e6/metrics.jsonl.gz) | stopped early | 1,175 | 3.617586 |
| Matched step from 975 | [control-half](matched-step/results-control-half/metrics.jsonl.gz) | stopped early | 1,175 | 3.547958 |
| Matched step from 975 | [late2600](matched-step/results-late2600/metrics.jsonl.gz) | stopped early | 2,750 | 3.342725 |
| Matched step from 975 | [plain](matched-step/results-plain/metrics.jsonl.gz) | stopped early | 1,025 | 3.713627 |
| Matched step from 975 | [weighted](matched-step/results-weighted/metrics.jsonl.gz) | stopped early | 1,200 | 3.737803 |
| Matched step from 975 | [weighted-d1](matched-step/results-weighted-d1/metrics.jsonl.gz) | stopped early | 1,250 | 3.662621 |
| Matched step from 975 | [weighted-half](matched-step/results-weighted-half/metrics.jsonl.gz) | stopped early | 1,950 | 3.482201 |

The spike-capped runs used the tuned MuonH schedule with peak matrix LR 0.018 and sampled ⅛ of the current batch per covariance refresh. Both completed runs applied the same brake twice (`msign(M B) B`). On seed 0, refreshing every 10 updates raised final loss by 0.000407 relative to every 15 and gave higher loss at 24 of 26 evaluations after initialization.

The seven matched-step trials used the update-975 checkpoint and sized each matrix update by its effect on outputs. The last observed validation for each stopped arm is shown above. The [CSV](step0-and-matched-runs.csv) also gives the last recorded training update. The separate [ten-run index](../covariance-muon/run-index.csv) covers the original covariance cadence and radius experiments, including the partial plain-covariance MuonH record.

## Collections

| Experiment or comparison | Files |
|---|---|
| adaptive-hyperball | [Results and logs](adaptive-hyperball/) |
| all-results-comparison | [Results and logs](all-results-comparison/) |
| comparisons | [Results and logs](comparisons/) |
| covariance-ablation | [Original archive](../covariance-muon/covariance-ablation/) · [Results and logs](covariance-ablation/) |
| covariance-cadence | [Original archive](../covariance-muon/covariance-cadence/) · [Results and logs](covariance-cadence/) |
| covariance-muon | [Results and logs](covariance-muon/) |
| covariance-muon-from-scratch | [Results and logs](covariance-muon-from-scratch/) |
| covariance-muon-normalized | [Results and logs](covariance-muon-normalized/) |
| full-muonh-plain | [Original archive](../covariance-muon/full-muonh-plain/) · [Results and logs](full-muonh-plain/) |
| graph-replica | [Original archive](../covariance-muon/comparisons/graph-replica/) · [Results and logs](graph-replica/) |
| legacy-results | [Results and logs](legacy-results/) |
| matched-step | [Results and logs](matched-step/) |
| muon-high-lr-sweep | [Results and logs](muon-high-lr-sweep/) |
| muon-radial | [Original archive](../radial-muon/outputs/muon-radial/) · [Results and logs](muon-radial/) |
| muon-reference-sweep | [Results and logs](muon-reference-sweep/) |
| sampled-5-vs-25 | [Original archive](../covariance-muon/comparisons/sampled-5-vs-25/) · [Results and logs](sampled-5-vs-25/) |
| selected-three-comparison | [Results and logs](selected-three-comparison/) |
| soft-angular | [Results and logs](soft-angular/) |
| step0-pair | [Results and logs](step0-pair/) |
| tangential-muon | [Results and logs](tangential-muon/) |
| weighted-muonh | [Original archive](../covariance-muon/weighted-muonh/) · [Results and logs](weighted-muonh/) |
| weighted-muonh-15 | [Original archive](../covariance-muon/weighted-muonh-15/) · [Results and logs](weighted-muonh-15/) |
| weighted-muonh-eighth | [Original archive](../covariance-muon/weighted-muonh-eighth/) · [Results and logs](weighted-muonh-eighth/) |
| weighted-muonh-sample8-refresh5 | [Original archive](../covariance-muon/weighted-muonh-sample8-refresh5/) · [Results and logs](weighted-muonh-sample8-refresh5/) |
| weighted-step0-refresh25 | [Results and logs](weighted-step0-refresh25/) |
| weighted-vs-unweighted-muonh | [Results and logs](weighted-vs-unweighted-muonh/) |
| whitened-15-benchmark-gaps | [Results and logs](whitened-15-benchmark-gaps/) |
| whitened-15-diagnostics | [Results and logs](whitened-15-diagnostics/) |

The collections cover the local Leaky Hyperball results and related radial, adaptive, tangential and covariance experiment outputs found for November 26–29, 2026. Some older collections include both pilots and continuations. The [historical comparison table](all-results-comparison/all-final-results.csv) and [radial report](../radial-muon/README.md) document their settings and endpoints.

Training logs and per-rank JSONL measurements are gzip-compressed. Geometry bundles preserve named PyTorch measurement files and can be unpacked with tar. Large model and optimizer checkpoints, dataset binaries, credentials and infrastructure logs are excluded. Earlier covariance runs already have compressed per-matrix exports and spectrum summaries in the original archive. Some source reports describe files retained locally. Machine-specific paths in supplemental text may be redacted.

The [file manifest](manifest.csv) lists each file in this supplemental collection (apart from the manifest itself), its size and its SHA-256 digest.
