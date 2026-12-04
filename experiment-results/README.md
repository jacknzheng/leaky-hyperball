# Leaky Hyperball experiment results

<a id="step-zero-runs-and-matched-step-trials"></a>

## Validation results

Lower validation loss is better. The update column gives the last validation measurement, including for runs that stopped early. Seeds are identified where recorded. Each **Run** link opens that experiment's README, which gives its update rule as math. [Run setups and hyperparameters](#run-setups-and-hyperparameters)

| Series | Run (click for update rule) | Status | Validation update | Seed 0 | Seed 1 | Mean (runs) | Seed 0 H100-hours to loss ≤ 3.28 |
|---|---|---|---:|---:|---:|---:|---:|
| Radial | [MuonC · adaptive radial weight decay](radial-muon/README.md#muonc-adaptive-radial-weight-decay) | completed | 3,250 | [3.27479](radial-muon/outputs/muon-radial/runs/s0-lr0.0275-adaptive/result.json) | [3.27667](radial-muon/outputs/muon-radial/runs/s1-lr0.0275-adaptive/result.json) | 3.275730 (2) | [1.321](radial-muon/outputs/muon-radial/runs/s0-lr0.0275-adaptive/console.log) |
| Radial | [Modified MuonH · fixed radius per matrix](radial-muon/README.md#modified-muonh-fixed-radius) | completed | 3,250 | [3.27473](radial-muon/outputs/muon-radial/runs/s0-lr0.0275-postnorm/result.json) | [3.27664](radial-muon/outputs/muon-radial/runs/s1-lr0.0275-postnorm-runpod/result.json) | 3.275685 (2) | — |
| Radial | [Modified MuonH · learned radius per matrix](radial-muon/README.md#modified-muonh-learned-radius) | completed | 3,250 | [3.27475](radial-muon/outputs/muon-radial/runs/s0-lr0.0275-hyperradius-runpod/result.json) | [3.27648](radial-muon/outputs/muon-radial/runs/s1-lr0.0275-hyperradius-runpod/result.json) | 3.275615 (2) | — |
| Muon decay sweep | [LR-proportional weight decay, peak LR 0.0275 (best of 18-run sweep)](muon-reference-sweep/README.md) | completed | 3,250 | [3.274071](muon-reference-sweep/runs/s0-lr0.0275-scheduled/result.json) | [3.276124](muon-reference-sweep/runs/s1-lr0.0275-scheduled/result.json) | 3.275097 (2) | — |
| Muon decay sweep | [High-LR sweep, best: LR-proportional decay, peak LR 0.35](muon-high-lr-sweep/README.md) | completed | 3,250 | — | [3.405584](muon-high-lr-sweep/runs/s1-lr0.35-scheduled/result.json) | — | — |
| Spike-capped MuonH | [Inner + outer, refresh every 15](spike-capped-muonh/README.md) | completed | 3,250 | [3.280080](spike-capped-muonh/validation-comparison.csv) | — | — | — |
| Spike-capped MuonH | [Inner + outer, refresh every 10](spike-capped-muonh/refresh10/README.md) | completed | 3,250 | 3.280486 | — | — | — |
| Spike-capped MuonH | [Normalized inner only, refresh every 5](spike-capped-muonh/normalized-input-refresh-ablation/README.md) | completed | 3,250 | 3.274371 | — | — | [1.586](spike-capped-muonh/normalized-input-refresh-ablation/refresh5/training.log) |
| Spike-capped MuonH | [Normalized inner only, refresh every 15](spike-capped-muonh/input-only-full/README.md) | completed | 3,250 | 3.274692 | — | — | [1.297](spike-capped-muonh/input-only-full/training.log) |
| Spike-capped MuonH | [Normalized inner only, refresh every 25](spike-capped-muonh/normalized-input-refresh-ablation/README.md) | completed | 3,250 | 3.274996 | — | — | [**1.251**](spike-capped-muonh/normalized-input-refresh-ablation/refresh25/training.log) |
| Spike-capped MuonH | [Normalized inner only, refresh every 5, peak LR 0.016](spike-capped-muonh/normalized-input-lr-ablation/README.md) | completed | 3,250 | [3.275240](spike-capped-muonh/normalized-input-lr-ablation/lr_0.016/result.json) | — | — | — |
| Spike-capped MuonH | [Normalized inner only, refresh every 5, peak LR 0.020](spike-capped-muonh/normalized-input-lr-ablation/README.md) | completed | 3,250 | [3.274645](spike-capped-muonh/normalized-input-lr-ablation/lr_0.020/result.json) | — | — | — |
| Spike-capped MuonH | [Normalized inner only, refresh every 5, peak LR 0.022](spike-capped-muonh/normalized-input-lr-ablation/README.md) | completed | 3,250 | [3.275785](spike-capped-muonh/normalized-input-lr-ablation/lr_0.022/result.json) | — | — | — |
| Spike-capped MuonH | [Inner only, no update normalization, refresh every 15](spike-capped-muonh/input-only-no-update-normalization/README.md) | completed | 3,250 | 3.289326 | — | — | — |
| Spike-capped MuonH | [Inner only, refresh every 15](spike-capped-muonh/stopped-inner-only/README.md) | stopped after 990 updates | 875 | 3.710331 | — | — | — |
| Tikhonov MuonH | [Full-inverse Tikhonov gain (λ/λ̄ + 0.2)⁻¹, refresh every 15](tikhonov-muonh/README.md) | completed | 3,250 | [3.275210](tikhonov-muonh/run2_full_inv/result.json) | — | — | — |
| Tikhonov MuonH | [Inverse-square-root Tikhonov gain (λ/λ̄ + 0.2)^(−1/2), refresh every 15](tikhonov-muonh/README.md) | completed | 3,250 | [3.275835](tikhonov-muonh/run1_inv_sqrt/result.json) | — | — | — |
| Tikhonov MuonH | [Spike-capped full inverse max(λ/λ̄, 1)⁻¹, refresh every 15](tikhonov-muonh/README.md) | completed | 3,250 | [3.277701](tikhonov-muonh/run3_capped_inv/result.json) | — | — | — |
| Benchmark | [Tuned Muon](muon-reference-sweep/README.md) | completed | 3,250 | [3.278141](muon-reference-sweep/runs/s0-lr0.025-baseline/result.json) | — | — | [1.337](muon-reference-sweep/runs/s0-lr0.025-baseline/validation.jsonl.gz) |
| Benchmark | [Vanilla tuned MuonH, matched seed-zero control](spike-capped-muonh/vanilla-tuned-seed0/README.md) | completed | 3,250 | 3.276420 | — | — | — |
| Benchmark | [Tuned MuonH](https://github.com/KellerJordan/modded-nanogpt/pull/324) (seeds undocumented) | completed | 3,250 | — | — | 3.278635 (10) | — |
| Benchmark | [SOAPH (PR #302), matched seed-1 control](soaph-pr302/README.md) | completed | 3,125 | — | [3.28141](soaph-pr302/pr302_baseline/result.json) | — | — |
| Benchmark | [Track 3 #44 gradient-SOAP reference (PR #321), 8× H100](activation-soap-muon44/README.md) | completed | 2,900 | [3.273050](activation-soap-muon44/ref_track3_44.txt) | — | — | — |
| Activation-SOAP | [Activation covariance Xᵀ X / N replaces Gᵀ G on Track 3 #44 (`cov_gamma=0.2, v_gamma=0.01`), 4× A100](activation-soap-muon44/README.md) | completed | 2,900 | [3.277338](activation-soap-muon44/runs/act_soap_muon44/result.json) | — | — | — |
| Slow-EMA SOAPH | [Slow-EMA basis (`β_s=0.90, β_LR=0.95, γ=0`)](soaph-pr302/README.md) | completed | 3,125 | — | [3.28531](soaph-pr302/pr302_slow_ema_bs090_blr095_vg0/result.json) | — | — |
| Slow-EMA SOAPH | [Slow-EMA basis + damping (`β_s=0.90, β_LR=0.95, γ=0.01`)](soaph-pr302/README.md) | completed | 3,125 | — | [3.28817](soaph-pr302/pr302_slow_ema_bs090_blr095_vg001/result.json) | — | — |
| Step zero | [weighted-25](weighted-step0-refresh25/README.md) | completed | 3,125 | [3.288687](weighted-step0-refresh25/weighted25/validation.jsonl.gz) | — | — | — |
| Step zero | [whitened-25](step0-pair/README.md) | completed | 3,125 | [3.289172](step0-pair/run/whitened-25/validation.jsonl.gz) | — | — | — |
| Step zero | [whitened-15](step0-pair/README.md) | completed | 3,125 | [3.290754](step0-pair/run/whitened-15/validation.jsonl.gz) | — | — | — |
| Step zero | [whitened-5](step0-pair/README.md) | completed | 3,125 | [3.298554](step0-pair/run/whitened-5/validation.jsonl.gz) | — | — | — |
| Step zero | [muon](step0-pair/README.md) | partial record | 1,500 | [3.496017](step0-pair/run/muon/validation.jsonl.gz) | — | — | — |
| Covariance MuonH from 975 | [Weighted covariance + MuonH, full batch, refresh every 25](covariance-muon-archive/weighted-muonh/README.md) | completed | 3,250 | [3.283484](covariance-muon-archive/weighted-muonh/results/result.json) | — | — | — |
| Covariance MuonH from 975 | [Weighted covariance + MuonH, full batch, refresh every 15](covariance-muon-archive/weighted-muonh-15/README.md) | completed | 3,250 | [3.284395](covariance-muon-archive/weighted-muonh-15/results/result.json) | — | — | — |
| Covariance MuonH from 975 | [Weighted covariance + MuonH, ⅛ sample, refresh every 25](covariance-muon-archive/weighted-muonh-eighth/README.md) | completed | 3,250 | [3.283764](covariance-muon-archive/weighted-muonh-eighth/results/result.json) | — | — | — |
| Covariance MuonH from 975 | [Weighted covariance + MuonH, ⅛ sample, refresh every 5](covariance-muon-archive/weighted-muonh-sample8-refresh5/README.md) | completed | 3,250 | [3.286831](covariance-muon-archive/weighted-muonh-sample8-refresh5/results/result.json) | — | — | — |
| Covariance MuonH from 975 | [Plain covariance + full MuonH, refresh every update](covariance-muon-archive/full-muonh-plain/README.md) | partial record | 3,150 | [3.334926](covariance-muon-archive/full-muonh-plain/validation.csv) | — | — | — |
| Covariance Muon from 975 | [Normalized covariance Muon, refresh every 15](covariance-muon-archive/covariance-cadence/README.md) | completed | 3,250 | [3.320777](covariance-muon-archive/covariance-cadence/full/covariance-15/result.json) | — | — | — |
| Covariance Muon from 975 | [Normalized covariance Muon, refresh every 5](covariance-muon-archive/covariance-cadence/README.md) | completed | 3,250 | [3.367416](covariance-muon-archive/covariance-cadence/full/covariance-5/result.json) | — | — | — |
| Covariance Muon from 975 | [Normalized covariance Muon, refresh every update](covariance-muon-archive/covariance-cadence/README.md) | completed | 3,250 | [3.460030](covariance-muon-archive/covariance-cadence/full/covariance-1/result.json) | — | — | — |
| Covariance Muon from 975 | [Normalized covariance Muon, refresh every 25](covariance-muon-normalized/README.md) | completed | 3,250 | [3.306494](covariance-muon-normalized/README.md) | — | — | — |
| Covariance Muon from 975 | [Plain covariance with weight decay (ablation)](covariance-muon-archive/covariance-ablation/README.md) | completed | 3,250 | [3.361751](covariance-muon-archive/covariance-ablation/results/plain/result.json) | — | — | — |
| Covariance Muon from 975 | [Weighted covariance with fixed radius (ablation)](covariance-muon-archive/covariance-ablation/README.md) | stopped by spike guard | 1,000 | [3.909641](covariance-muon-archive/covariance-ablation/results/fixed/result.json) | — | — | — |
| Covariance Muon from 975 | [Unnormalized covariance-aware Muon pilot](covariance-muon/README.md) | pilot | 1,250 | [4.744312](covariance-muon/summary.json) | — | — | — |
| Covariance Muon | [Normalized covariance Muon from initialization](covariance-muon-from-scratch/README.md) | completed | 3,250 | [3.578259](covariance-muon-from-scratch/run/result.json) | — | — | — |
| Matched step from 975 | [control-d1e6](matched-step/README.md) | stopped early | 1,175 | [3.617586](matched-step/results-control-d1e6/metrics.jsonl.gz) | — | — | — |
| Matched step from 975 | [control-half](matched-step/README.md) | stopped early | 1,175 | [3.547958](matched-step/results-control-half/metrics.jsonl.gz) | — | — | — |
| Matched step from 975 | [late2600](matched-step/README.md) | stopped early | 2,750 | [3.342725](matched-step/results-late2600/metrics.jsonl.gz) | — | — | — |
| Matched step from 975 | [plain](matched-step/README.md) | stopped early | 1,025 | [3.713627](matched-step/results-plain/metrics.jsonl.gz) | — | — | — |
| Matched step from 975 | [weighted](matched-step/README.md) | stopped early | 1,200 | [3.737803](matched-step/results-weighted/metrics.jsonl.gz) | — | — | — |
| Matched step from 975 | [weighted-d1](matched-step/README.md) | stopped early | 1,250 | [3.662621](matched-step/results-weighted-d1/metrics.jsonl.gz) | — | — | — |
| Matched step from 975 | [weighted-half](matched-step/README.md) | stopped early | 1,950 | [3.482201](matched-step/results-weighted-half/metrics.jsonl.gz) | — | — | — |
| Soft angular from 975 | [Output-normalized inverse-covariance step, no msign](soft-angular/README.md) | diverged, stopped at 2,225 | 2,125 | [6.39329](soft-angular/validation.csv) | — | — | — |
| Tangential Muon | [Projected tangential direction + learned radius](tangential-muon/README.md) | completed | 3,250 | [3.290135](tangential-muon/summary.json) | — | — | — |
| Tangential Muon | [Constrained tangential direction (‖D‖_op ≤ 1) + learned radius](tangential-muon/README.md) | completed | 3,250 | [3.297029](tangential-muon/summary.json) | — | — | — |
| Adaptive Hyperball | [Learned radius + scheduled LR](adaptive-hyperball/README.md) | completed | 3,325 | [3.27997](adaptive-hyperball/GPU_RESULTS.md) | — | — | — |
| Adaptive Hyperball | [Fixed radius + learned LR](adaptive-hyperball/README.md) | completed | 3,325 | [3.37859](adaptive-hyperball/GPU_RESULTS.md) | — | — | — |
| Adaptive Hyperball | [Learned radius + learned LR](adaptive-hyperball/README.md) | completed | 3,325 | [3.37608](adaptive-hyperball/GPU_RESULTS.md) | — | — | — |
| Legacy leaky Hyperball | [Plain MuonH (retention λ = 0)](legacy-results/leaky-retro/README.md) | completed | 3,325 | 3.27975 | — | — | — |
| Legacy leaky Hyperball | [MuonH, measurement only](legacy-results/measure_and_retro01/README.md) | completed | 3,325 | 3.27995 | — | — | — |
| Legacy leaky Hyperball | [Adaptive leak ρ, ρ LR 0.001](legacy-results/adaptive_rho_lr0.001/README.md) | completed | 3,325 | 3.27957 | — | — | — |
| Legacy leaky Hyperball | [Symmetric retention λ ∈ [−1, 1]](legacy-results/leaky-retro/README.md) | completed | 3,325 | 3.28058 | — | — | — |
| Legacy leaky Hyperball | [Symmetric retention, c_β 0.95, starting at 1,110](legacy-results/leaky-retro/README.md) | completed | 3,325 | 3.28042 | — | — | — |
| Legacy leaky Hyperball | [One-sided retention λ ∈ [0, 1]](legacy-results/measure_and_retro01/README.md) | completed | 3,325 | 3.28880 | — | — | — |
| Legacy delta rule | [Delta-rule momentum, inner, α 0.5 from 800](legacy-results/delta/README.md) | completed | 3,250 | 3.29453 | — | — | — |
| Legacy delta rule | [Delta-rule momentum, outer, α 0.5 from 800](legacy-results/delta/README.md) | completed | 3,250 | 3.27892 | — | — | — |

H100-hours count training time across all GPUs through the first logged seed-0 validation loss ≤ 3.28. Validation time is excluded. Muon and MuonC evaluated every 25 updates near the target, and the input-only runs evaluated every 125, so the target may have been reached earlier. A dash means no time to target is reported.

Learning the radius raised loss by 0.00002 on seed 0 and lowered it by 0.00016 on seed 1. The [22-run radial index](radial-muon/outputs/muon-radial/all-run-results.csv) includes the full MuonC learning-rate sweep and all seven MuonC seeds at 0.0275. The separate [adaptive Hyperball study](adaptive-hyperball/GPU_RESULTS.md#results) reports the 3,325-update runs that learned the radius, learning rate, or both.

The step-zero comparison used seed 0 and the 3,125-update MuonH schedule. With a random one-eighth covariance sample refreshed every 25 updates, weighted MuonH finished at **3.28869** and unweighted MuonH at **3.28917**. The samples matched on all four ranks at all 125 refreshes. [Loss overlay](weighted-step0-refresh25/validation-comparison.png) · [Matched evaluations](weighted-step0-refresh25/validation-comparison.csv) · [Verification](weighted-step0-refresh25/verification.json).

On seed 0, refreshing the two-sided spike-capped preconditioner every 10 updates raised final loss by 0.000407 relative to every 15 and gave higher loss at 24 of 26 evaluations after initialization.

The seven matched-step trials used the update-975 checkpoint and sized each matrix update by its effect on outputs. The last observed validation for each stopped arm is shown above. The [original step-zero and matched-step CSV](step0-and-matched-runs.csv) also gives the last recorded training update. The separate [ten-run index](covariance-muon-archive/run-index.csv) covers the original covariance cadence and radius experiments, including the partial plain-covariance MuonH record.

## Tear Labs results

These runs come from Tear Labs ([tear-labs/vn-nanogpt-speedrun](https://github.com/tear-labs/vn-nanogpt-speedrun)). Their code is in [tear_labs_source](tear_labs_source/README.md). They ran on Track 3 (124M GPT-2, FineWeb-10B, 3,250 updates, 4× H100) against the PR #323 Muon recipe. They use seed 1337, so they are not seed-matched to the runs above. The Tear Labs baseline is 3.277611; the local tuned Muon is 3.278141 on seed 0. H100-hours are 4 × training seconds up to the first logged validation ≤ 3.28. Validation ran every 25 updates near the target.

| Series | Run (click for update rule) | Status | Validation update | Seed | Peak Muon LR | Final validation loss | H100-hours to loss ≤ 3.28 |
|---|---|---|---:|---:|---:|---:|---:|
| VN-entropy loss | [Muon + VN-entropy loss, centred, all layers, λ₀ 0.005, cosine decay over 20%](tear_labs_vn-entropy-loss/README.md) | completed | 3,250 | 1337 | 0.025 | [3.280533](tear_labs_vn-entropy-loss/runs/track3-full/t3-konstmish-vn-ctr-decay20.json) | — |
| Whitening inside Muon | [Baseline Muon (PR #323 recipe)](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.025 | [3.277611](tear_labs_activation-whitening-muon/runs/full/t3-konstmish-base.json) | 1.165 |
| Whitening inside Muon | [ActWhiten, refresh 32](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.025 | [3.276601](tear_labs_activation-whitening-muon/runs/full/t3-konstmish-actwhiten-r32.json) | 1.182 |
| Whitening inside Muon | [ActWhiten, centred activations, refresh 32](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.025 | [3.276868](tear_labs_activation-whitening-muon/runs/full/t3-konstmish-actwhiten-ctr-r32.json) | 1.143 |
| Whitening inside Muon | [ActWhiten + VN-entropy loss](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.025 | [3.280204](tear_labs_activation-whitening-muon/runs/full/t3-konstmish-actwhiten-plus-vn.json) | — |
| Whitening inside Muon | [ActWhiten p = 0.5, refresh 32, damping 0.4](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.025 | [3.276819](tear_labs_activation-whitening-muon/runs/kfac_and_damp/t3-actwhiten-p05-r32-d04.json) | 1.259 |
| Whitening inside Muon | [ActWhiten p = 0.5, refresh 32, per-module LR](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.025 | [3.274678](tear_labs_activation-whitening-muon/runs/kfac_and_damp/t3-actwhiten-p05-r32-permod.json) | 1.218 |
| Whitening inside Muon | [Bilateral K-FAC-Muon (¼, ¼), refresh 32](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.025 | [3.275830](tear_labs_activation-whitening-muon/runs/kfac_and_damp/t3-bilateral-L025-A025-r32.json) | 1.358 |
| Whitening inside Muon | [Bilateral K-FAC-Muon (½, ½), refresh 32](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.025 | [3.276831](tear_labs_activation-whitening-muon/runs/kfac_and_damp/t3-bilateral-L05-A05-r32.json) | 1.368 |
| Whitening inside Muon | [Baseline Muon, LR 0.035](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.035 | [3.281778](tear_labs_activation-whitening-muon/runs/lr_sweep/t3-base-lr035.json) | — |
| Whitening inside Muon | [ActWhiten p = 1, LR 0.035](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.035 | [3.281002](tear_labs_activation-whitening-muon/runs/lr_sweep/t3-actwhiten-lr035-p1.json) | — |
| Whitening inside Muon | [ActWhiten p = 0.5, LR 0.035](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.035 | [3.280125](tear_labs_activation-whitening-muon/runs/lr_sweep/t3-actwhiten-lr035-p05.json) | — |
| Whitening inside Muon | [ActWhiten p = 1, LR 0.045](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.045 | [3.283897](tear_labs_activation-whitening-muon/runs/lr_sweep/t3-actwhiten-lr045-p1.json) | — |
| Whitening inside Muon | [ActWhiten p = 1, LR 0.035, refresh 16, damping 0.1, wd 0.04](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.035 | [3.277472](tear_labs_activation-whitening-muon/runs/lr_sweep/t3-actwhiten-lr035-r16-d01.json) | 1.188 |
| Whitening inside Muon | [ActWhiten p = 0.5, refresh 32, damping 0.2](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.025 | [3.276590](tear_labs_activation-whitening-muon/runs/p05_sweetspot/t3-actwhiten-lr025-p05-r32-d02.json) | 1.191 |
| Whitening inside Muon | [ActWhiten p = 0.5, refresh 16, damping 0.1](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.025 | [3.278747](tear_labs_activation-whitening-muon/runs/p05_sweetspot/t3-actwhiten-lr025-p05-r16-d01.json) | 1.314 |
| Whitening inside Muon | [ActWhiten p = 0.25, refresh 16, damping 0.1](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.025 | [3.277924](tear_labs_activation-whitening-muon/runs/p05_sweetspot/t3-actwhiten-lr025-p025-r16-d01.json) | 1.343 |
| Whitening inside Muon | [ActWhiten p = 0.5, LR 0.03, wd 0.042, refresh 16](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.03 | [3.277974](tear_labs_activation-whitening-muon/runs/p05_sweetspot/t3-actwhiten-lr030-wd042-p05-r16.json) | 1.276 |
| Whitening inside Muon | [Baseline Muon + per-module LR](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.025 | [3.274919](tear_labs_activation-whitening-muon/runs/bilateral_permod/t3-base-permod.json) | 1.185 |
| Whitening inside Muon | [Bilateral K-FAC-Muon (¼, ¼) + per-module LR](tear_labs_activation-whitening-muon/README.md) | completed | 3,250 | 1337 | 0.025 | [**3.272929**](tear_labs_activation-whitening-muon/runs/bilateral_permod/t3-bilateral-L025-A025-permod.json) | 1.391 |
| Whitening inside Muon | [Bilateral (¼, ¼) + per-module LR, 3,175 updates](tear_labs_activation-whitening-muon/README.md) | completed | 3,175 | 1337 | 0.025 | [3.276754](tear_labs_activation-whitening-muon/runs/bilateral_permod/t3-bilateral-permod-3175-s1337.json) | 1.274 |
| Whitening inside Muon | [Bilateral (¼, ¼) + per-module LR, 3,175 updates](tear_labs_activation-whitening-muon/README.md) | completed | 3,175 | 42 | 0.025 | [3.276517](tear_labs_activation-whitening-muon/runs/bilateral_permod/t3-bilateral-permod-3175-s42.json) | 1.292 |

The short-budget runs (1,000 steps, 262M tokens) for the VN-entropy loss and WhitenNorm are listed in [tear_labs_vn-entropy-loss](tear_labs_vn-entropy-loss/README.md#results--short-budget-trainpy-seed-1337) and [tear_labs_whitennorm](tear_labs_whitennorm/README.md). WhitenNorm finished at 3.66686–3.66733 at step 1,000, which is no gain over its 3.66686 baseline.

## Collections

| Experiment or comparison | Contents |
|---|---|
| [activation-soap-muon44](activation-soap-muon44/README.md) | Activation-SOAP-Muon (surgical swap on Track 3 #44) |
| [adaptive-hyperball](adaptive-hyperball/README.md) | Adaptive Hyperball: radius and angular learning rate |
| [all-results-comparison](all-results-comparison/README.md) | All Muon weight-decay runs vs. Muon and MuonH benchmarks |
| [comparisons](comparisons/README.md) | Covariance-preconditioner and weight-movement comparisons |
| [covariance-ablation](covariance-ablation/README.md) | Covariance ablation: plain covariance vs. fixed-radius weighted covariance |
| [covariance-cadence](covariance-cadence/README.md) | Covariance Muon cadence experiments |
| [covariance-muon](covariance-muon/README.md) | Covariance-aware Muon continuation (unnormalized, from update 975) |
| [covariance-muon-archive](covariance-muon-archive/README.md) | Covariance-preconditioned Muon experiments |
| [covariance-muon-from-scratch](covariance-muon-from-scratch/README.md) | Frobenius-normalized covariance-aware Muon from initialization |
| [covariance-muon-normalized](covariance-muon-normalized/README.md) | Frobenius-normalized covariance-aware Muon continuation (from update 975) |
| [full-muonh-plain](full-muonh-plain/README.md) | Full MuonH with plain input covariance (per-matrix diagnostics) |
| [graph-replica](graph-replica/README.md) | Covariance conditioning and activation size (SVG figures) |
| [legacy-results](legacy-results/README.md) | Legacy results: early "leaky hyperball" experiments |
| [matched-step](matched-step/README.md) | Matched-step whitened MuonH from the update-975 checkpoint (7 arms) |
| [muon-high-lr-sweep](muon-high-lr-sweep/README.md) | Muon weight-decay rules at very high LR (0.35, 0.4) |
| [muon-radial](muon-radial/README.md) | Radial Muon: supplemental measurements and plots |
| [muon-reference-sweep](muon-reference-sweep/README.md) | Muon weight-decay rules: tuned-LR sweep (0.0225, 0.025, 0.0275) |
| [radial-muon](radial-muon/README.md) | Radial Muon experiments |
| [sampled-5-vs-25](sampled-5-vs-25/README.md) | Sampled covariance: refresh every 5 vs. every 25 |
| [selected-three-comparison](selected-three-comparison/README.md) | LR-proportional weight decay vs. Muon and MuonH benchmarks |
| [soaph-pr302](soaph-pr302/README.md) | SOAPH (PR #302) baseline vs. Slow-EMA SOAPH |
| [soft-angular](soft-angular/README.md) | Soft angular update (input-covariance preconditioned momentum, no msign) |
| [spike-capped-muonh](spike-capped-muonh/README.md) | Spike-capped weighted MuonH (two-sided brake, refresh every 15) |
| [step0-pair](step0-pair/README.md) | Step-zero whitened MuonH: refresh every 5, 15 or 25 updates (plus a partial Muon arm) |
| [tangential-muon](tangential-muon/README.md) | Tangential Muon: projected vs. constrained direction, with learned radius |
| [tear_labs_activation-whitening-muon](tear_labs_activation-whitening-muon/README.md) | Activation-whitening Muon / bilateral K-FAC-Muon on Track 3 (Tear Labs) |
| [tear_labs_source](tear_labs_source/README.md) | Tear Labs source code (vn-nanogpt-speedrun) |
| [tear_labs_vn-entropy-loss](tear_labs_vn-entropy-loss/README.md) | Von Neumann entropy auxiliary loss (Tear Labs) |
| [tear_labs_whitennorm](tear_labs_whitennorm/README.md) | WhitenNorm: RMSNorm + learnable lagging-EMA whitening (Tear Labs) |
| [tikhonov-muonh](tikhonov-muonh/README.md) | Tikhonov-damped and full-inverse gains for input-only MuonH (refresh 15) |
| [weighted-muonh](weighted-muonh/README.md) | Weighted covariance MuonH, full batch, refresh every 25 — console log |
| [weighted-muonh-15](weighted-muonh-15/README.md) | Weighted covariance MuonH, full batch, refresh every 15 — console log |
| [weighted-muonh-eighth](weighted-muonh-eighth/README.md) | Weighted covariance MuonH, random 1/8 sample, refresh every 25 — console log |
| [weighted-muonh-sample8-refresh5](weighted-muonh-sample8-refresh5/README.md) | Weighted covariance MuonH, random 1/8 sample, refresh every 5 — console log |
| [weighted-step0-refresh25](weighted-step0-refresh25/README.md) | Step-zero weighted-covariance MuonH, refresh every 25 updates |
| [weighted-vs-unweighted-muonh](weighted-vs-unweighted-muonh/README.md) | Weighted vs. unweighted covariance with MuonH |
| [whitened-15-benchmark-gaps](whitened-15-benchmark-gaps/README.md) | Whitened MuonH (refresh 15) vs. published benchmarks |
| [whitened-15-diagnostics](whitened-15-diagnostics/README.md) | Whitened MuonH (refresh 15): per-matrix diagnostics |

The collections cover the local Leaky Hyperball results and related radial, adaptive, tangential and covariance experiment outputs found for November 26–29, 2026. Some older collections include both pilots and continuations. The [historical comparison table](all-results-comparison/all-final-results.csv) and [radial report](radial-muon/README.md) document their settings and endpoints.

Training logs and per-rank JSONL measurements are gzip-compressed. Geometry bundles preserve named PyTorch measurement files and can be unpacked with tar. Large model and optimizer checkpoints, dataset binaries, credentials and infrastructure logs are excluded. Earlier covariance runs already have compressed per-matrix exports and spectrum summaries in the original archive. Some source reports describe files retained locally. Machine-specific paths in supplemental text may be redacted.

The [file manifest](manifest.csv) lists each file in this supplemental collection (apart from the manifest itself), its size and its SHA-256 digest.

## Run setups and hyperparameters

All runs in the validation table used the Track 3 GPT with 12 blocks, width 768 and context length 1,024 on FineWeb GPT-2 tokens. Each optimizer update used 524,288 tokens. Validation used 10,485,760 held-out tokens. Hidden matrices used Nesterov momentum 0.95 and 12 Newton–Schulz iterations. AdamW used betas (0.8, 0.95), epsilon 10⁻¹⁰ and weight decay 0.001. Its three learning rates below are listed in **embedding / output head / one-dimensional parameters** order. Cooldown is the fraction of the scheduled run over which the rate decays linearly to zero.

| Runs in the results table | Hidden-matrix learning rate and schedule | AdamW learning rates and cooldown | Matrix update and initialization | Upstream recipe and reproduction files |
|---|---|---|---|---|
| Tuned Muon benchmark | 0.025, flat for 975 updates, then 70% cooldown to 3,250 | 0.7 / 0.004 / 0.015, 70% cooldown | Muon with weight decay 0.05. Output head and projection matrices start at zero. | [Tuned Muon PR #323](https://github.com/KellerJordan/modded-nanogpt/pull/323) · [Seed-0 trainer](muon-reference-sweep/train.py) |
| Radial MuonC and modified MuonH | 0.0275, same 975-update flat phase and 70% cooldown to 3,250 | 0.7 / 0.004 / 0.015, 70% cooldown | Each seed shares its ordinary-Muon prefix through 975. MuonC then uses adaptive radial decay. Fixed-radius MuonH rescales the updated matrix to its previous norm. Learned-radius MuonH takes the same step at 976 and starts learning the radius at 977 with radius LR 1. | [Base Muon schedule, PR #323](https://github.com/KellerJordan/modded-nanogpt/pull/323) · [Local rules, checkpoints and launch commands](radial-muon/README.md) |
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
