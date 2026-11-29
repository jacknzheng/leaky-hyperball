# MuonH from step zero: weighted vs. unweighted covariance, refresh every 25 updates

Both runs used the **3,125-update fast–slow learning-rate schedule from PR #351** for the hidden weight matrices. The auxiliary AdamW learning rates and weight decay matched **PR #323**. We added covariance whitening to MuonH and changed one setting between runs: how much each sampled token contributed to the covariance.

| Run | Contribution from one token | Final validation loss at update 3,125 |
|---|---|---:|
| Unweighted covariance | `xxᵀ` | 3.289172 |
| Weighted covariance | `xxᵀ / max(‖Wx‖², floor)` | 3.288687 |

Here, `x` is the input to a hidden matrix `W`. The floor was the larger of 10⁻¹² and 10⁻⁶ times the sampled mean squared output norm across the four GPUs. Weighted finished **0.000485 nats lower** on seed 0. The initial weights, first batches, and sampled sequence indices for all 125 refreshes matched. [Paired validation measurements](validation-comparison.csv) · [Verification](verification.json)

## Which settings came from which PR?

| Setting | What we ran | Source |
|---|---|---|
| Hidden-matrix learning rate | Warm up from 0.0003 to 0.030 in 100 updates. Hold through update 200. Use power decay with exponent 0.6 to reach 0.006 at schedule index 1,750, then decay linearly toward zero at 3,125. | [PR #351, exact schedule](https://github.com/KellerJordan/modded-nanogpt/pull/351) |
| Hyperball radius | For each of the 72 hidden matrices, use its initial Frobenius norm (the square root of the sum of its squared entries) as its fixed radius. Scale the proposal to learning rate × radius, take the step, then rescale the matrix back to its radius. Hidden-matrix weight decay was zero. | [Original MuonH, Track 3 result #5 / PR #267](https://github.com/KellerJordan/modded-nanogpt/pull/267) |
| Auxiliary AdamW | Base learning rates were 0.7 for embeddings, 0.004 for the output head, and 0.015 for one-dimensional parameters. Weight decay was 0.001, betas were (0.8, 0.95), and epsilon was 10⁻¹⁰. Rates held flat for the first 30% of training, then decayed linearly. | Rates and decay match [tuned Muon result #36 / PR #323](https://github.com/KellerJordan/modded-nanogpt/pull/323). The [executed trainer](train_pair25.py) gives the full auxiliary schedule. |
| Covariance estimator and refresh | Two local variants, using the estimators above. Both refreshed the covariance and its damped inverse square root together every 25 updates. | [Local covariance implementation](train.py) and [training loop](train_pair25.py) |

**Benchmark reference.** Track 3 result **#37** is **PR #324**. It retained the original MuonH matrix peak LR of **0.018** and linear cooldown, retuned auxiliary AdamW, and reported **3.278635** over 10 runs at **3,250** updates. Our two runs instead used the **0.030** matrix schedule in the table. PR #351 reported **3.278994** over 20 runs at **3,125** updates for unwhitened MuonH. These published results are external references. The pair above isolates the token-weighting change with whitening enabled in both runs. [PR #324](https://github.com/KellerJordan/modded-nanogpt/pull/324) · [PR #351](https://github.com/KellerJordan/modded-nanogpt/pull/351)

## Shared training settings

| Setting | Executed value |
|---|---|
| Start and model | Random initialization, seed 0. GPT with 12 blocks, width 768, vocabulary 50,304, and context length 1,024. Each hidden matrix started with standard deviation √(0.33 / input width), multiplied by 1.25 for attention output, 1.5 for MLP expansion, and 3 for MLP projection. The output head started at zero. |
| Data and compute | FineWeb GPT-2 shards, four H100 GPUs, 524,288 training tokens per update. Validation used 10,485,760 tokens. |
| Covariance sample | Each GPU randomly selected 16 of its 128 sequences without replacement, using all 1,024 tokens in each. That gives 65,536 covariance tokens globally (⅛ of the batch). Gradients used the full batch. Sampling seed was `91237 + 4 × zero_based_step + GPU_rank`. |
| Refresh and smoothing | Refresh on updates 1, 26, 51, …, 3,101. Initialize from the first estimate. Each later refresh kept 95% of the previous covariance and added 5% of the new estimate. |
| Damping | Add 1% of the covariance’s mean eigenvalue, with an absolute floor of 10⁻¹², before taking the inverse square root. Clip negative eigenvalues from roundoff to zero before adding damping. |
| Matrix direction | Nesterov momentum 0.95. For momentum direction M and inverse root P, compute an approximate polar factor of MP with 12 bfloat16 Newton–Schulz iterations. Normalize that factor, multiply by P, then apply the Hyperball proposal scaling and radius projection described above. |
| Evaluation and stopping | Evaluate after 0, 1, 5, 10, then every 25 updates. Stop for nonfinite loss, a validation rise of at least 0.20 above the previous best, or a gap greater than 0.40 above ordinary Muon at a matched evaluation. Both runs completed all 3,125 updates. |

Execution records: [weighted config](weighted25/config.json) · [unweighted config](../step0-pair/run/whitened-25/config.json) · [loss curves](validation-comparison.png).
