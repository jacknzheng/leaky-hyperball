# Original soft angular experiment

One seed-0 continuation from the existing ordinary-Muon step-975 checkpoint to step 3250. The user's final instruction removes validation-gap early stopping and all sweeps. No new Muon baseline run is included. Stop only for execution/numerical failure or the 7200-second training guard; any such termination is reported as incomplete.

## Question and interpretation

Does an unnormalized angular-preconditioned momentum update improve the remainder of training after matching Muon's initial feature rotation? The hypothesis is that evolving preconditioned gradient strength will produce useful changes in rotation size. A competing explanation is that inverse covariance amplifies noisy directions or misallocates movement across layers. A loss improvement alone does not distinguish these explanations. This tests a continuation from a trained state, not training from initialization, and one seed cannot establish a general gain.

## Exact optimizer

The original objective is min_D ⟨M,D⟩ + ⟨D,H D⟩/(2λ). For a singular H, the pseudoinverse solution requires M in its range (otherwise the unrestricted objective is unbounded).

This run uses the authorized **data-averaged input-only approximation**, not the full projected angular metric:

ΔW_optimizer = −λ_t M (Σ̃ + εI)⁻¹

Σ̃ = E[xxᵀ / ‖Wx‖²], with the explicitly recorded numerical denominator floor described below. The true local angular metric also removes the output-parallel component of Dx; that projection is omitted here. Consequently, the approximation penalizes relative feature-length changes as well as angles. Exact projected H would act on up to 2,359,296 weight entries per matrix; this run does not implement a matrix-free full-H solver.

The parent stores summed-loss gradients and momentum. Preserve its buffer B, updating B ← .95 B + .05 g_sum, and use M = (.05 g_sum + .95 B)/524288. This division only gives λ interpretable mean-token-loss units. The proposed direction has no polar transform, rectangular shape multiplier, step normalization, angular cap, or coherence correction.

Weight decay remains W ← (1 − η_t × .05)W independently of λ, followed by the soft update. η_t is the parent's scheduled Muon LR. Auxiliary AdamW remains unchanged.

## One-time calibration and metric estimation

At update 976, form the counterfactual ordinary-Muon proposal from exactly the same weights and momentum blend (12 BF16 Newton–Schulz iterations and original shape scaling). On one 1024-token sequence per owning rank/layer, measure the actual finite angle between Wx and (W + ΔW)x, including baseline decay. Solve for one global λ so the aggregate RMS angle across the 72 hidden matrices equals the baseline's. Use a scalar bisection, freeze λ_base thereafter, and apply the baseline linear cooldown. No outcome-based tuning and no per-step recalibration.

Metric refreshes occur at updates 976,1001,1026,..., using every token in the 524288-token training batch across all eight ranks. Each matrix, including Q/K/V independently, uses its own ‖Wx‖² denominator. Floor = max(1e−12,1e−6 × global mean ‖Wx‖²). Initialize Σ̃ from the first batch, then use .95/.05 EMA **per refresh**, holding its inverse between refreshes. This is a stale, smoothed estimate, not a fresh exact expectation at every step. Damping ε = max(1e−12,.01 × trace(Σ̃)/input_dimension). Symmetrize, diagonalize in FP32, and clip negative roundoff eigenvalues to zero before adding damping. Log the floor rate, eigenvalues and damping.

## Matched controls and limitations

- Seed 0, 12 blocks, width 768, context 1024, 524288 tokens/update, 10485760 fixed validation tokens, eight H100 ranks.
- Restore model, AdamW, all eight momentum shards, RNG and loader position from step 975. Verify source identity and ordered shard manifest; verify checkpoint transfer by SHA256.
- Peak reference Muon LR .0275; cooldown factor min(1,(1−step/3250)/.7).
- Auxiliary AdamW peak LR .7/.004/.015 for embedding/head/one-dimensional parameters; betas .8/.95, epsilon 1e−10, decay .001.
- Dataset: original FineWeb GPT-2 shards, pinned revision 889765ea1f903759787add96995d81171b632d0c, file-size and shard-header checks.
- Historical seed-0 Muon loss: 3.59924 at 1250; 3.27748 at 3250 (printed precision). Eight prefix evaluations matched to printed precision in the prior audit; byte-identical separately trained baseline weights were not established. Thus this is a matched-recipe historical comparison, not a newly rerun paired control.
- Local MuonC and modified MuonH continuations share the prefix. Official tuned MuonH and tangential-Muon runs use different initialization, auxiliary LRs and cooldowns; they are context, not matched rejection controls.

## Logging and run protocol

1. Check the collector, inverse, finite-angle calibration, frozen λ, radial-angle identity and rank-deficient damping on small CPU examples.
2. Provision one eight-H100 RunPod pod and a persistent network volume. Transfer exact source and step-975 checkpoint, pin the PyTorch 2.11.0/CUDA 12.8 runtime, and verify data before launch.
3. Launch one detached 2275-update continuation through step 3250. Evaluate at restored step 975 and every 125 steps thereafter. Log differences against the existing baseline without rejecting the run for poor loss.
4. Record every-step loss, tokens/update, core/total step time, wall time, λ and GPU allocated/peak memory. Sample all eight GPUs' utilization, VRAM, temperature and power every five seconds.
5. Every covariance refresh, log all 72 matrices: actual finite fixed-input RMS/max feature angle, projected local predicted RMS angle, input-metric dual norm (explicitly an approximate-metric norm), raw gradient/buffer/Nesterov norms and gradient–momentum cosine, update/weight Frobenius and exact SVD spectral norms, covariance eigenvalue quantiles/extrema, damped condition, damping, denominator floor rate, signed radial update and radial fraction. Also retain sampled whole-network feature change, which includes changing inputs and biases and is a different quantity.
6. Stop on nonfinite training loss, validation loss, inverse, direction or weights; retain failure logs. Write final full checkpoint with a READY marker only after all ranks finish saving. Retrieve logs and artifacts before ending compute.

All measurements are observations, not feedback into the optimizer. Actual/local angles use sampled fixed layer inputs; full-batch relative displacement uses the covariance trace identity and is not mislabeled as a pure angle. Timing includes measurement overhead; comparison with historical baseline speed is not a same-machine benchmark.

## Outcome interpretation

| Outcome | Supported conclusion | Remaining limit |
|---|---|---|
| Lower final loss with stable angles | Promise for this calibrated approximation and continuation | One seed, historical baseline, direction and subsequent step size both change |
| Worse loss with growing angles or conditioning | This setting fails; diagnostics can identify a scale or conditioning association | Does not refute the full projected metric or other λ settings |
| Similar final loss | Little observed benefit at this setting | No statistical equivalence claim |
| Nonfinite or execution failure | Invalid or incomplete training result | Not a completed optimizer comparison |

Infrastructure: pod `0aibhpvor23u2s`, volume `3f1385ja4h`, CA-MTL-1. Catalog and pod read-back: $35.12/hour for eight H100 SXM GPUs. Network storage is billed until deletion; guide estimate for 100 GB is approximately $7/month. Exact billed spend is not inferred from these rates.
