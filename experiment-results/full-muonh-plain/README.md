# Full MuonH with plain input covariance (per-matrix diagnostics)

**What this run changes:** Starting from the step-975 ordinary-Muon checkpoint, preconditions each hidden matrix with the plain input covariance (refreshed every update) and uses the full MuonH step: each proposal is rescaled to length $`\eta r`$, and the matrix is projected back to its fixed norm $`r`$. This folder holds per-matrix diagnostics; the trainer and validation record are in the [archive folder](../covariance-muon-archive/full-muonh-plain/README.md).

## Update rule

For each of the 72 hidden weight matrices $`W`$ (gradient $`G_t`$, update $`t`$):

```math
\begin{aligned}
C_t &= \frac{1}{N}\sum_{i=1}^{N} x_i x_i^\top \\
\bar C_t &= 0.95\,\bar C_{t-1} + 0.05\,C_t \\
P_t &= V\,\operatorname{diag}\!\left((\max(\lambda_j, 0) + \delta_t)^{-1/2}\right) V^\top, \qquad \delta_t = \max\!\left(10^{-12},\ 0.01\cdot \operatorname{tr}(\bar C_t)/n\right) \\
M_t &= 0.95\, M_{t-1} + 0.05\, G_t, \qquad N_t = 0.05\, G_t + 0.95\, M_t \\
D_t &= \operatorname{msign}(N_t P_t)\, P_t \\
\tilde W_t &= W_{t-1} - \eta_t\, r\, \frac{D_t}{\lVert D_t \rVert_F} \\
W_t &= r\, \frac{\tilde W_t}{\lVert \tilde W_t \rVert_F} \qquad (t \ge 977)
\end{aligned}
```

Update 976 instead replays the plain-covariance ablation step, $`W_{976} = (1 - 0.05\,\eta)\,W_{975} - \eta\,\frac{\operatorname{msign}(N P)}{\lVert \operatorname{msign}(N P) \rVert_F}\,P`$, and sets $`r = \lVert W_{976} \rVert_F`$. Learning rate: $`\eta_t = 0.0275 \cdot \min\!\left(1,\ (1 - s/3250)/0.7\right)`$, $`s`$ = zero-based update index.

Source: `covariance-muon-archive/full-muonh-plain/source/train.py:L78-L96` (plain covariance, L87), `L238-L245` (inverse root), `L248-L257` (direction), `L312-L325` (update-976 replay, radius, MuonH step), `L575-L578` (schedule). [Trainer](../covariance-muon-archive/full-muonh-plain/source/train.py).

| Symbol | Meaning |
|---|---|
| $`x_i`$ | The input vector this layer saw for token $`i`$; $`N`$ = 524,288 tokens |
| $`C_t`$, $`\bar C_t`$ | Plain input covariance (every token counts equally) and its running average |
| $`\lambda, V`$, $`\delta_t`$, $`n`$ | Eigenvalues/eigenvectors of $`\bar C_t`$, damping (1% of mean eigenvalue), input width |
| $`P_t`$ | Preconditioner: inverse square root of the damped covariance |
| $`M_t`$, $`N_t`$ | Momentum and its Nesterov-style blend with the current gradient |
| $`\operatorname{msign}(A)`$ | Matrix sign / polar factor, via 12 bfloat16 Newton–Schulz iterations |
| $`D_t`$ | Direction, $`P`$ applied on both sides of the matrix sign |
| $`r`$ | Fixed radius (Frobenius norm) of each matrix |
| $`\eta_t`$ | Learning rate; each step moves a matrix by $`\eta_t r`$ before re-projection |

## Settings
- Start: step-975 ordinary-Muon checkpoint (seed 0), validation 3.6683349609375.
- Seed 0, one seed.
- Peak LR 0.0275, linear decay to 0 at 3250; weight decay only on update 976.
- Refresh every update; EMA 0.95; damping 0.01 × mean eigenvalue; full-batch covariance on 8 GPUs.
- 8 × H100.
- Partial record: validation through update 3150, per-matrix geometry and spectra through update 2350.

## Results

| Run | Validation loss | Files |
|---|---:|---|
| Full MuonH + plain covariance, seed 0 | 3.334926 (update 3150, last observed) | [`observed-validation.txt`](../covariance-muon-archive/full-muonh-plain/observed-validation.txt) |
| Ordinary Muon, historical | 3.28456 (update 3150) | [`validation.csv`](../covariance-muon-archive/full-muonh-plain/validation.csv) |

## Files

| File | What it is |
|---|---|
| [`per-matrix-movement.csv.gz`](per-matrix-movement.csv.gz) | Rotation angle and relative update size for every matrix at every update (976 → 2350) |
| [`per-matrix-angular-change.png`](per-matrix-angular-change.png) | Per-matrix rotation angle per update |
| [`per-matrix-update-weight-ratio.png`](per-matrix-update-weight-ratio.png) | Per-matrix update size as a fraction of weight size |
| [`per-matrix-traces.pdf`](per-matrix-traces.pdf) | All per-matrix traces |
| [`muon-overlay-turn.png`](muon-overlay-turn.png), [`muon-overlay-relative-step.png`](muon-overlay-relative-step.png) | Rotation angle and relative step, overlaid on ordinary Muon, per matrix type |
| [`muon-overlay-by-block.pdf`](muon-overlay-by-block.pdf) | The same overlays split by transformer block |
| `run/spectra-0{1,2,3}.tar.gz` | Raw per-GPU covariance spectrum tensors (`spectra-rank*-step-*.pt`), sampled every 25 updates, 976 → 2351 |
| [`../covariance-muon-archive/full-muonh-plain/`](../covariance-muon-archive/full-muonh-plain/) | Trainer, validation, movement CSV and norms |
