# Input-feature-preconditioned Muon on CIFAR-10 (airbench94)

**What this run changes:** in the CIFAR-10 airbench94 Muon speedrun, the conv-filter update is preconditioned by the covariance $`\Sigma`$ of the 3×3 input patches each filter sees (with a Tikhonov ridge $`\lambda`$). Two placements are compared with plain Muon: form **A** (spectral descent on the layer's outputs, $`\operatorname{msign}(GP)P`$) and form **B** (Newton-Muon style, $`\operatorname{msign}(GM^{-1})`$). `feature_cifar` is a 3 × 3 sweep of λ and learning rate with no momentum; `feature_cifar_twobuf` adds back momentum and a running average of $`\Sigma`$ for form B.

## Update rule

For one conv filter bank reshaped to $`m`$ rows (output channels) × $`n`$ columns (input channels × 3 × 3):

```math
\begin{aligned}
B_t &= \beta\, B_{t-1} + G_t \\
Z_t &= \rho\, Z_{t-1} + (1-\rho)\, \Sigma_t, \qquad \Sigma_t = \frac{1}{N}\sum_{i=1}^{N} u_i u_i^{\top} \\
\tilde G_t &= G_t + \beta\, B_t \\
S_t &= \frac{Z_t}{\operatorname{mean}(\operatorname{diag} Z_t)}, \qquad \mathcal{M}_t = \frac{S_t + \lambda I}{1 + \lambda}, \qquad P_t = \mathcal{M}_t^{-1/2} \\
W_t &\leftarrow \sqrt{m}\, \frac{W_t}{\lVert W_t\rVert_F} \\
U_t &= \begin{cases}
\operatorname{msign}(\tilde G_t) & \text{plain} \\
\kappa_t\, \operatorname{msign}(\tilde G_t P_t)\, P_t & \text{A} \\
\operatorname{msign}(\tilde G_t\, \mathcal{M}_t^{-1}) & \text{B}
\end{cases} \\
W_{t+1} &= W_t - \eta_t\, U_t
\end{aligned}
```

Source: `train_feature_cifar.py:L69-L102` (optimizer), `train_feature_cifar.py:L215-L221` (patch tally $`\Sigma`$), `train_feature_cifar.py:L437-L438` (lr schedule).

Note: the code never forms $`P = \mathcal{M}^{-1/2}`$. It uses the Cholesky factor $`\mathcal{M} = LL^{\top}`$, computes $`\operatorname{msign}(\tilde G L^{-\top}) L^{-1}`$, which equals $`\operatorname{msign}(\tilde G P) P`$ because $`L^{-\top} = PQ`$ for a rotation $`Q`$ and msign commutes with it. $`\kappa_t`$ rescales the form-A step to the same Frobenius norm as $`\operatorname{msign}(\tilde G P)`$ (`train_feature_cifar.py:L96-L99`); the docstring omits this rescaling.

| Symbol | Meaning |
|---|---|
| $`W_t`$ | conv filters of one layer, flattened to a matrix (one row per output channel) |
| $`G_t`$ | gradient of the batch loss w.r.t. $`W_t`$ |
| $`B_t`$, $`\beta`$ | momentum buffer of the raw gradient and its decay (`mom`) |
| $`\tilde G_t`$ | Nesterov-style blend used as the "gradient" |
| $`u_i`$ | one 3×3 input patch (all input channels), flattened; $`N`$ = number of patches in the batch |
| $`\Sigma_t`$ | patch covariance of this batch: which input directions this filter bank sees and how strongly |
| $`Z_t`$, $`\rho`$ | running average of $`\Sigma`$ and its decay; $`\rho = 0`$ = this batch only |
| $`S_t`$ | $`Z_t`$ rescaled so its average eigenvalue is 1 (also cancels the start-up bias of $`Z`$) |
| $`\lambda`$ | Tikhonov ridge; $`\lambda \to \infty`$ gives plain Muon |
| $`\mathcal{M}_t`$, $`P_t`$ | ridged covariance and its inverse square root |
| $`\operatorname{msign}`$ | "matrix sign": every singular value set to ~1 (3 Newton–Schulz iterations, airbench coefficients) |
| $`\eta_t`$ | filter learning rate `lr`, linear decay to 0 over training |

The weight renormalisation to $`\sqrt{m}`$ before every step is inherited from airbench94_muon.py.

## Settings

airbench94 CifarNet (widths 64/256/256), batch 2000, 8 epochs (200 steps), label smoothing 0.2, flip + 2-px translate augmentation, SGD-Nesterov (momentum 0.85) for biases (lr 0.053) and head (lr 0.67), weight decay $`2\times10^{-6}\times`$ batch. Each run seeds `torch.manual_seed(run)`, so seed = run index, identical across arms. Four GPUs ran disjoint arm subsets (`gpu0-3.log.gz`); GPU type not recorded.

- `feature_cifar`: forms plain / A / B, λ ∈ {0.03, 0.3, 3} (plain: λ = 0), lr ∈ {0.12, 0.24, 0.48}, 10 seeds (0–9) per arm. **No momentum and no running average** ($`\beta = 0`$, $`\rho = 0`$).
- `feature_cifar_twobuf`: form B only, λ ∈ {0.3, 1, 3}, ρ ∈ {0, 0.9, 0.99}, lr 0.24, β = 0.6, 30 seeds (0–29) per arm.

Note: `feature_cifar` was run with an earlier version of the script (code saved inside each `.pt` in `feature_cifar/measurements-01.tar.gz`) that had no `mom`/`rho` arguments: it uses the raw gradient and the current batch's Σ. That is the same as the current file with $`\beta = 0`$, $`\rho = 0`$. Its docstring also called this "Copy of airbench94_muon.py with Muon's momentum removed".

## Results

Metric: test accuracy after the final (8th) epoch with test-time augmentation (`tta_val_acc`, the airbench headline number), mean ± std over seeds; plain val accuracy (no TTA) in brackets. From `results.json` and the `arm … Mean/Std` lines of the logs.

### `feature_cifar` (β = 0, ρ = 0, 10 seeds each, 200 steps)

| Form | λ | lr 0.12 | lr 0.24 | lr 0.48 |
|---|---|---|---|---|
| plain | 0 | 0.9276 ± 0.0010 (0.9187) | 0.9366 ± 0.0011 (0.9278) | 0.9363 ± 0.0015 (0.9288) |
| A | 0.03 | 0.9057 ± 0.0014 (0.8922) | 0.9157 ± 0.0015 (0.9024) | 0.8878 ± 0.0014 (0.8717) |
| A | 0.3 | 0.9186 ± 0.0013 (0.9071) | 0.9281 ± 0.0017 (0.9162) | 0.9125 ± 0.0014 (0.8991) |
| A | 3 | 0.9265 ± 0.0018 (0.9178) | 0.9355 ± 0.0014 (0.9261) | 0.9312 ± 0.0010 (0.9212) |
| B | 0.03 | 0.9120 ± 0.0014 (0.8988) | 0.9215 ± 0.0015 (0.9089) | 0.8956 ± 0.0026 (0.8814) |
| B | 0.3 | 0.9231 ± 0.0017 (0.9123) | 0.9320 ± 0.0015 (0.9213) | 0.9222 ± 0.0016 (0.9112) |
| B | 3 | 0.9279 ± 0.0015 (0.9193) | 0.9378 ± 0.0011 (0.9292) | 0.9349 ± 0.0020 (0.9251) |

### `feature_cifar_twobuf` (form B, lr 0.24, β = 0.6, 30 seeds each, 200 steps)

| λ | ρ = 0 | ρ = 0.9 | ρ = 0.99 |
|---|---|---|---|
| 0.3 | 0.9299 ± 0.0015 (0.9191) | 0.9308 ± 0.0016 (0.9206) | 0.9320 ± 0.0015 (0.9221) |
| 1 | 0.9355 ± 0.0015 (0.9259) | 0.9352 ± 0.0013 (0.9255) | 0.9354 ± 0.0016 (0.9261) |
| 3 | 0.9375 ± 0.0016 (0.9290) | 0.9373 ± 0.0012 (0.9286) | 0.9378 ± 0.0016 (0.9289) |

Summary: the best preconditioned arm (B, λ = 3, lr 0.24: 0.9378) is within one std of plain Muon at lr 0.24 (0.9366); smaller λ (stronger preconditioning) is consistently worse. Momentum and the Σ running average change little at λ ≥ 1.

| Run | TTA test accuracy (epoch 8, 200 steps) | Files |
|---|---|---|
| Plain Muon, no momentum, lr 0.24, seeds 0–9 | 0.9366 ± 0.0011 | [`feature_cifar/`](feature_cifar/) |
| Form B (msign(G M⁻¹)), λ = 3, lr 0.24, no momentum, seeds 0–9 | 0.9378 ± 0.0011 | [`feature_cifar/`](feature_cifar/) |
| Form A (msign(GP)P), λ = 3, lr 0.24, no momentum, seeds 0–9 | 0.9355 ± 0.0014 | [`feature_cifar/`](feature_cifar/) |
| Form B, λ = 3, ρ = 0.99, momentum 0.6, lr 0.24, seeds 0–29 | 0.9378 ± 0.0016 | [`feature_cifar_twobuf/`](feature_cifar_twobuf/) |

## Files

- [`train_feature_cifar.py`](train_feature_cifar.py) — trainer (version used for `feature_cifar_twobuf`).
- `*/results.json` — per arm, per seed: `train_loss`, `train_acc`, `val_acc` per epoch, `tta_val_acc`, `time_seconds`, and per-filter Σ spectrum statistics (`top` = largest eigenvalue, `iso` = 1/mean(eigenvalue²)).
- `*/gpu0-3.log.gz` — console tables per run and the per-arm `Mean/Std` summary lines.
- `*/measurements-01.tar.gz` — one `.pt` per arm (same data as `results.json`, plus the exact code that ran).
