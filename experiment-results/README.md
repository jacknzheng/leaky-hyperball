# Leaky Hyperball experiment results

<a id="step-zero-runs-and-matched-step-trials"></a>

## Validation results

Lower validation loss is better. The update column gives the last validation measurement, including for runs that stopped early. Seeds are identified where recorded. [Run setups and hyperparameters](#run-setups-and-hyperparameters)

| Series | Run | Status | Validation update | Seed 0 | Seed 1 | Mean (runs) |
|---|---|---|---:|---:|---:|---:|
| Radial | MuonC · adaptive radial weight decay | completed | 3,250 | [3.27479](../radial-muon/outputs/muon-radial/runs/s0-lr0.0275-adaptive/result.json) | [3.27667](../radial-muon/outputs/muon-radial/runs/s1-lr0.0275-adaptive/result.json) | 3.275730 (2) |
| Radial | Modified MuonH · fixed radius per matrix | completed | 3,250 | [3.27473](../radial-muon/outputs/muon-radial/runs/s0-lr0.0275-postnorm/result.json) | [3.27664](../radial-muon/outputs/muon-radial/runs/s1-lr0.0275-postnorm-runpod/result.json) | 3.275685 (2) |
| Radial | Modified MuonH · learned radius per matrix | completed | 3,250 | [3.27475](../radial-muon/outputs/muon-radial/runs/s0-lr0.0275-hyperradius-runpod/result.json) | [3.27648](../radial-muon/outputs/muon-radial/runs/s1-lr0.0275-hyperradius-runpod/result.json) | 3.275615 (2) |
| Spike-capped MuonH | [Inner + outer, refresh every 15](spike-capped-muonh/RESULTS.md) | completed | 3,250 | [3.280080](spike-capped-muonh/validation-comparison.csv) | — | — |
| Spike-capped MuonH | [Inner + outer, refresh every 10](spike-capped-muonh/refresh10/RESULTS.md) | completed | 3,250 | 3.280486 | — | — |
| Spike-capped MuonH | [Normalized inner only, refresh every 5](spike-capped-muonh/normalized-input-refresh-ablation/RESULTS.md) | completed | 3,250 | 3.274371 | — | — |
| Spike-capped MuonH | [Normalized inner only, refresh every 15](spike-capped-muonh/input-only-full/RESULTS.md) | completed | 3,250 | 3.274692 | — | — |
| Spike-capped MuonH | [Normalized inner only, refresh every 25](spike-capped-muonh/normalized-input-refresh-ablation/RESULTS.md) | completed | 3,250 | 3.274996 | — | — |
| Spike-capped MuonH | [Inner only, no update normalization, refresh every 15](spike-capped-muonh/input-only-no-update-normalization/RESULTS.md) | completed | 3,250 | 3.289326 | — | — |
| Spike-capped MuonH | [Inner only, refresh every 15](spike-capped-muonh/stopped-inner-only/README.md) | stopped after 990 updates | 875 | 3.710331 | — | — |
| Benchmark | [Tuned Muon](muon-reference-sweep/runs/s0-lr0.025-baseline/result.json) | completed | 3,250 | 3.278141 | — | — |
| Benchmark | [Vanilla tuned MuonH, matched seed-zero control](spike-capped-muonh/vanilla-tuned-seed0/) | completed | 3,250 | 3.276420 | — | — |
| Benchmark | [Tuned MuonH](https://github.com/KellerJordan/modded-nanogpt/pull/324) (seeds undocumented) | completed | 3,250 | — | — | 3.278635 (10) |
| Step zero | [weighted-25](weighted-step0-refresh25/weighted25/validation.jsonl.gz) | completed | 3,125 | 3.288687 | — | — |
| Step zero | [whitened-25](step0-pair/run/whitened-25/validation.jsonl.gz) | completed | 3,125 | 3.289172 | — | — |
| Step zero | [whitened-15](step0-pair/run/whitened-15/validation.jsonl.gz) | completed | 3,125 | 3.290754 | — | — |
| Step zero | [whitened-5](step0-pair/run/whitened-5/validation.jsonl.gz) | completed | 3,125 | 3.298554 | — | — |
| Step zero | [muon](step0-pair/run/muon/validation.jsonl.gz) | partial record | 1,500 | 3.496017 | — | — |
| Matched step from 975 | [control-d1e6](matched-step/results-control-d1e6/metrics.jsonl.gz) | stopped early | 1,175 | 3.617586 | — | — |
| Matched step from 975 | [control-half](matched-step/results-control-half/metrics.jsonl.gz) | stopped early | 1,175 | 3.547958 | — | — |
| Matched step from 975 | [late2600](matched-step/results-late2600/metrics.jsonl.gz) | stopped early | 2,750 | 3.342725 | — | — |
| Matched step from 975 | [plain](matched-step/results-plain/metrics.jsonl.gz) | stopped early | 1,025 | 3.713627 | — | — |
| Matched step from 975 | [weighted](matched-step/results-weighted/metrics.jsonl.gz) | stopped early | 1,200 | 3.737803 | — | — |
| Matched step from 975 | [weighted-d1](matched-step/results-weighted-d1/metrics.jsonl.gz) | stopped early | 1,250 | 3.662621 | — | — |
| Matched step from 975 | [weighted-half](matched-step/results-weighted-half/metrics.jsonl.gz) | stopped early | 1,950 | 3.482201 | — | — |

Learning the radius raised loss by 0.00002 on seed 0 and lowered it by 0.00016 on seed 1. The [22-run radial index](../radial-muon/outputs/muon-radial/all-run-results.csv) includes the full MuonC learning-rate sweep and all seven MuonC seeds at 0.0275. The separate [adaptive Hyperball study](adaptive-hyperball/GPU_RESULTS.md#results) reports the 3,325-update runs that learned the radius, learning rate, or both.

The step-zero comparison used seed 0 and the 3,125-update MuonH schedule. With a random one-eighth covariance sample refreshed every 25 updates, weighted MuonH finished at **3.28869** and unweighted MuonH at **3.28917**. The samples matched on all four ranks at all 125 refreshes. [Loss overlay](weighted-step0-refresh25/validation-comparison.png) · [Matched evaluations](weighted-step0-refresh25/validation-comparison.csv) · [Verification](weighted-step0-refresh25/verification.json).

On seed 0, refreshing the two-sided spike-capped preconditioner every 10 updates raised final loss by 0.000407 relative to every 15 and gave higher loss at 24 of 26 evaluations after initialization.

The seven matched-step trials used the update-975 checkpoint and sized each matrix update by its effect on outputs. The last observed validation for each stopped arm is shown above. The [original step-zero and matched-step CSV](step0-and-matched-runs.csv) also gives the last recorded training update. The separate [ten-run index](../covariance-muon/run-index.csv) covers the original covariance cadence and radius experiments, including the partial plain-covariance MuonH record.

## H100-hours to validation loss ≤ 3.28

For these five seed-0 runs, estimated H100-hours to target equal the **cumulative training seconds at the first logged validation loss ≤ 3.28 × H100 count ÷ 3,600**. Lower is better. The timers exclude validation. This measures hardware time as a proxy for compute cost. Actual floating-point operation counts also depend on achieved throughput.

| Run (training log) | H100s | First qualifying update | Validation loss there | Training seconds to target | H100-hours to target | H100-hours through 3,250 |
|---|---:|---:|---:|---:|---:|---:|
| [Input-only MuonH, refresh every 25](spike-capped-muonh/normalized-input-refresh-ablation/refresh25/training.log) | 4 | 3,250 | 3.27500 | 1,126.178 | **1.251** | 1.251 |
| [Input-only MuonH, refresh every 15](spike-capped-muonh/input-only-full/training.log) | 4 | 3,250 | 3.27469 | 1,167.411 | 1.297 | 1.297 |
| [MuonC, adaptive radial decay](../radial-muon/outputs/muon-radial/runs/s0-lr0.0275-adaptive/console.log) | 8 | 3,175 | 3.27831 | 594.529 | 1.321 | 1.351 |
| [Tuned Muon](muon-reference-sweep/runs/s0-lr0.025-baseline/validation.jsonl.gz) | 8 | 3,225 | 3.27880 | 601.821 | 1.337 | 1.347 |
| [Input-only MuonH, refresh every 5](spike-capped-muonh/normalized-input-refresh-ablation/refresh5/training.log) | 4 | 3,250 | 3.27437 | 1,427.119 | 1.586 | 1.586 |

Refresh-25 used **6.4% fewer H100-hours** than tuned Muon to record a qualifying loss on this seed. Near the target, Muon and MuonC validated every 25 updates and the input-only runs every 125. The table uses the observed evaluations without interpolation, so each time is an upper bound on the first crossing. GPU count and diagnostic logging also differed across runs. [Refresh-run timing details](spike-capped-muonh/normalized-input-refresh-ablation/RESULTS.md)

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

## Run setups and hyperparameters

All runs in the validation table used the Track 3 GPT with 12 blocks, width 768 and context length 1,024 on FineWeb GPT-2 tokens. Each optimizer update used 524,288 tokens. Validation used 10,485,760 held-out tokens. Hidden matrices used Nesterov momentum 0.95 and 12 Newton–Schulz iterations. AdamW used betas (0.8, 0.95), epsilon 10⁻¹⁰ and weight decay 0.001. Its three learning rates below are listed in **embedding / output head / one-dimensional parameters** order. Cooldown is the fraction of the scheduled run over which the rate decays linearly to zero.

| Runs in the results table | Hidden-matrix learning rate and schedule | AdamW learning rates and cooldown | Matrix update and initialization | Upstream recipe and reproduction files |
|---|---|---|---|---|
| Tuned Muon benchmark | 0.025, flat for 975 updates, then 70% cooldown to 3,250 | 0.7 / 0.004 / 0.015, 70% cooldown | Muon with weight decay 0.05. Output head and projection matrices start at zero. | [Tuned Muon PR #323](https://github.com/KellerJordan/modded-nanogpt/pull/323) · [Seed-0 trainer](muon-reference-sweep/train.py) |
| Radial MuonC and modified MuonH | 0.0275, same 975-update flat phase and 70% cooldown to 3,250 | 0.7 / 0.004 / 0.015, 70% cooldown | Each seed shares its ordinary-Muon prefix through 975. MuonC then uses adaptive radial decay. Fixed-radius MuonH rescales the updated matrix to its previous norm. Learned-radius MuonH takes the same step at 976 and starts learning the radius at 977 with radius LR 1. | [Base Muon schedule, PR #323](https://github.com/KellerJordan/modded-nanogpt/pull/323) · [Local rules, checkpoints and launch commands](../radial-muon/README.md) |
| Tuned MuonH benchmark | 0.018, full linear cooldown from the first update to 3,250 | 0.910 / 0.0064 / 0.0195, 85% cooldown | Fixed radius per hidden matrix, zero matrix decay. Nonzero output head. Initial weight multipliers are 1.25 for attention output, 1.5 for MLP expansion and 3 for MLP output. | [Tuned MuonH PR #324](https://github.com/KellerJordan/modded-nanogpt/pull/324) · [Original radius rule, PR #267](https://github.com/KellerJordan/modded-nanogpt/pull/267) |
| Spike-capped weighted MuonH, seed 0 | 0.018, full linear cooldown to 3,250 | 0.910 / 0.0064 / 0.0195, 85% cooldown | Same initialization and radius rule as tuned MuonH. The two inner + outer runs use `msign(M B) B` with the same brake twice. Refresh every 15 or 10 updates. The normalized inner-only runs use `msign(M B)` at intervals 5, 15 and 25. The unnormalized inner-only run at interval 15 also preserves the weight norm but skips scaling the proposal to that norm. | [Base recipe, PR #324](https://github.com/KellerJordan/modded-nanogpt/pull/324) · [15-update trainer](spike-capped-muonh/train.py) · [10-update setup](spike-capped-muonh/refresh10/RESULTS.md) · [Inner-only refresh comparison](spike-capped-muonh/normalized-input-refresh-ablation/RESULTS.md) |
| Step-zero fast–slow runs, seed 0 | 0.0003 → 0.030 over 100 updates, hold through 200, power decay (exponent 0.6) to 0.006 at schedule index 1,750, then linear cooldown to 3,125 | 0.7 / 0.004 / 0.015, 70% cooldown | Zero output head, same three hidden-weight multipliers as tuned MuonH. Weighted-25 and whitened-25/15/5 use a fixed initial radius and zero matrix decay. The partial Muon arm uses ordinary Muon and matrix decay 0.05. | [Matrix schedule, PR #351](https://github.com/KellerJordan/modded-nanogpt/pull/351) · [Radius, PR #267](https://github.com/KellerJordan/modded-nanogpt/pull/267) · [AdamW, PR #323](https://github.com/KellerJordan/modded-nanogpt/pull/323) · [Full settings](weighted-step0-refresh25/RUN_SETTINGS.md) · [Paired trainer](step0-pair/source/train_pair.py) |
| Matched-step continuations from 975, seed 0 | Resume the 0.0275 Muon schedule at 975 and retain the original 70% cooldown to 3,250 | 0.7 / 0.004 / 0.015, 70% cooldown | Restore optimizer state and use the step-975 radius. Scale each proposal to match the size of Muon’s output change, with multiplier 1 or 0.5. All seven stopped early. | [Base schedule, PR #323](https://github.com/KellerJordan/modded-nanogpt/pull/323) · [Local continuation rules](matched-step/RESULTS.md) · [Trainer and per-arm configurations](matched-step/) |

**Covariance settings.** The covariance runs above sample ⅛ of the current batch on each refresh, or 65,536 tokens. They keep 95% of the previous covariance estimate and add 5% of the new sample after the first estimate. Sampling uses whole sequences without replacement, with seed `91237 + zero_based_step × GPU_count + GPU_rank`. The step-zero and spike-capped runs use four GPUs. The matched-step continuations use eight. Weighted estimates divide each token’s input outer product by its squared layer-output norm, floored at the larger of 10⁻¹² and 10⁻⁶ times the sampled mean squared output norm. Plain estimates give every sampled token equal weight.

| Covariance setup | Refresh interval | Preconditioner |
|---|---|---|
| Spike-capped weighted | 5, 10, 15 or 25, starting at update 1 | Divide each covariance eigenvalue by its matrix mean to get relative variance v. The gain in B is 1 for v ≤ 1 and 1/√v above 1. |
| Fast–slow weighted or plain | Weighted every 25. Plain every 25, 15 or 5. All start at update 1. | Use the inverse square root after adding 1% of the mean eigenvalue, with a damping floor of 10⁻¹². Apply it before and after the matrix sign. |
| Matched-step continuations | Every 25, starting at update 976 | Relative damping 0.01 by default, 1 for weighted-d1 and 10⁶ for the controls. The late2600 arm uses control damping through update 2,600. The half-step arms set the output-change multiplier to 0.5. |
