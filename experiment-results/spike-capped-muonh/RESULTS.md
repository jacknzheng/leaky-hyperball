# Spike-capped weighted MuonH

The corrected seed-zero run completed 3,250 updates and 1,703,936,000 training tokens. Its final validation loss was **3.280080**, 0.001939 higher than the tuned Muon seed-zero run and 0.001445 higher than the published tuned MuonH mean. Lower loss is better.

| Update | Capped MuonH | Tuned Muon, seed 0 | Tuned MuonH, 10-run mean |
|---:|---:|---:|---:|
| 125 | 4.745158 | 4.593407 | 4.811575 |
| 875 | 3.711592 | 3.686755 | 3.719042 |
| 1,625 | 3.539790 | 3.520159 | 3.541557 |
| 2,500 | 3.384350 | 3.381049 | 3.383173 |
| 3,250 | 3.280080 | 3.278141 | 3.278635 |

![Validation loss and difference from each benchmark](validation-comparison.png)

## Update and sampling

The trainer starts from the [published tuned MuonH recipe](https://github.com/KellerJordan/modded-nanogpt/pull/324). It applies exactly the same matrix B twice, giving `D = msign(M B) B`, where M is Nesterov momentum. For each eigenvalue v of the weighted input covariance divided by that matrix's mean eigenvalue, the gain is 1 if v ≤ 1 and 1/√v otherwise. Both multiplications act along input directions. The standard MuonH update then scales the proposal and restores the weight norm. Hidden matrix LR starts at 0.018 and decays linearly over the full run. AdamW uses embedding, head and scalar rates of 0.910, 0.0064 and 0.0195, betas (0.8, 0.95), epsilon 1e−10, decay 0.001 and an 85% cooldown.

At each of the 217 refreshes (updates 1, 16, …, 3,241), each of four GPUs sampled 16 of its 128 training sequences without replacement, using all 1,024 tokens per sequence. Covariance used 65,536 tokens out of the current 524,288-token batch. All gradients used the full batch. The estimator weights each input outer product by 1/max(‖Wx‖², floor), where the floor is the larger of 1e−12 and 1e−6 times the sampled global mean squared output norm. After the initial estimate, each refresh keeps 95% of the previous covariance. The cap is computed after mean normalization without introducing a damping offset at the threshold.

## What the brake changed

Across 15,624 matrix-refresh observations, the median fraction of directions braked was **10.8%**. Applying the outer B retained a median **96.9%** of the proposal's Frobenius norm (the square root of the sum of squared entries), before MuonH rescales it. In **81.3%** of observations the outer multiplication reduced that norm by less than 4%. These measurements describe the proposal at the same weights and momentum. The post-update probes record the size of the actual weight change applied to unit vectors along the highest-variance and median-variance covariance directions.

Both baselines reuse existing runs. Tuned Muon uses its published optimizer and initialization settings and seed zero. The tuned MuonH benchmark is a mean over ten completed upstream runs with undocumented seeds. The corrected method has one seed. A comparison with the mean cannot isolate the effect of changing the preconditioner from seed variation, and this run alone cannot establish why the earlier uncapped method performed as it did.

[Trainer](train.py) · [Run configuration](same-brake/config.json) · [Final record](same-brake/result.json) · [Validation comparison](validation-comparison.csv) · [Geometry summary](geometry-summary.csv) · [Seed-zero Muon record](../muon-reference-sweep/runs/s0-lr0.025-baseline/result.json) · [Stopped inner-only run](stopped-inner-only/README.md)
