# Legacy results: early "leaky hyperball" experiments

These are the first experiments of this repo (November 2026), before the covariance-Muon work. Most are single-seed (seed 0) modded-nanogpt **Track 3** runs on 8 × H100; `feature-cifar` is a multi-seed CIFAR-10 airbench94 sweep. Each group folder has its own README with the exact update rule (derived from its trainer), settings, and results.

**The idea being tested:** MuonH keeps every hidden weight matrix on a sphere of fixed size and throws away each step's length change. "Leaky hyperball" lets some of that thrown-away part leak into a separate unconstrained store $`C`$, so the model's weight is $`W = R + C`$ with $`R`$ on the sphere:

```math
\begin{aligned}
R_{t+1} &= r\,\frac{R_t - \eta_t\, r\, U_t / \lVert U_t\rVert_F}{\left\lVert R_t - \eta_t\, r\, U_t / \lVert U_t\rVert_F\right\rVert_F} \\
W_{t+1} &= R_{t+1} + C_{t+1}
\end{aligned}
```

where $`U_t`$ is the Muon direction and $`C_{t+1}`$ is set by a group-specific rule ($`C \equiv 0`$ is plain MuonH).

## Groups

| Group | What it tests | Trainer | Runs | Best final metric |
|---|---|---|---|---|
| [`leaky-retro/`](leaky-retro/README.md) | Retroactive residual retention: next batch's gradient decides how much of the last residual to keep in $`C`$ | [`train_leaky.py`](leaky-retro/train_leaky.py) | `baseline_lam0`, `retro_sym`, `retro_sym_cbeta095_start1110` | val loss 3.27975 (plain MuonH baseline) @ 3325 |
| [`measure_and_retro01/`](measure_and_retro01/README.md) | Plain MuonH with radial measurements only; sub-run `retro01` = retention with λ ∈ [0, 1] | [`train_measure.py`](measure_and_retro01/train_measure.py) (sub-run: `train_leaky.py`) | parent, `retro01` | val loss 3.27995 (plain MuonH) @ 3325 |
| [`adaptive_rho_lr0.001/`](adaptive_rho_lr0.001/README.md) | Transfer from $`C`$ into $`R`$ along the lag-1 hypergradient with a self-tuning size ρ | [`train_adaptive_rho.py`](adaptive_rho_lr0.001/train_adaptive_rho.py) | one run | val loss 3.27957 @ 3325 |
| [`delta/`](delta/README.md) | Delta-rule momentum for (unconstrained) Muon: buffer forgets $`\alpha\,\Phi\Sigma`$ each step, from step 800 | [`train_delta.py`](delta/train_delta.py) | `delta_inner_a0.5_s0`, `delta_outer_a0.5_s0` | val loss 3.27892 (`outer`) @ 3250 |
| [`feature-cifar/`](feature-cifar/README.md) | CIFAR-10: conv-filter Muon preconditioned by the input-patch covariance (forms A, B) vs plain Muon | [`train_feature_cifar.py`](feature-cifar/train_feature_cifar.py) | `feature_cifar` (21 arms × 10 seeds), `feature_cifar_twobuf` (9 arms × 30 seeds) | TTA acc 0.9378 (form B, λ = 3) vs 0.9366 plain |

## All Track 3 runs (seed 0)

| Run | Validation loss | Update | Files |
|---|---|---|---|
| Plain MuonH (retention rule with λ fixed at 0) | 3.27975 | 3325 | [`leaky-retro/baseline_lam0/pilot/`](leaky-retro/baseline_lam0/pilot/) |
| Plain MuonH + radial measurements | 3.27995 | 3325 | [`measure_and_retro01/`](measure_and_retro01/) |
| Retention, λ ∈ [−1, 1] | 3.28058 | 3325 | [`leaky-retro/retro_sym/`](leaky-retro/retro_sym/) |
| Retention, λ ∈ [−1, 1], store fades ×0.95/step, from step 1110 | 3.28042 | 3325 | [`leaky-retro/retro_sym_cbeta095_start1110/`](leaky-retro/retro_sym_cbeta095_start1110/) |
| Retention, λ ∈ [0, 1] | 3.28880 | 3325 | [`measure_and_retro01/retro01/`](measure_and_retro01/retro01/) |
| Adaptive-ρ hypergradient transfer (ρ_lr = 0.001) | 3.27957 | 3325 | [`adaptive_rho_lr0.001/`](adaptive_rho_lr0.001/) |
| Muon, delta-rule momentum `inner`, α = 0.5 | 3.29453 | 3250 | [`delta/delta_inner_a0.5_s0/`](delta/delta_inner_a0.5_s0/) |
| Muon, delta-rule momentum `outer`, α = 0.5 | 3.27892 | 3250 | [`delta/delta_outer_a0.5_s0/`](delta/delta_outer_a0.5_s0/) |

MuonH runs use 3,325 steps; the delta runs use the Muon recipe with 3,250 steps, so the two families are not directly comparable. No variant beats its plain baseline by more than single-seed noise.
