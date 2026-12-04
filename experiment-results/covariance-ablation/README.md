# Covariance ablation: plain covariance vs. fixed-radius weighted covariance

**What this run changes:** Two ablations of the every-update weighted covariance run (refresh 1 in [covariance-cadence](../covariance-cadence/README.md)). **Plain** weights every token equally in the covariance and keeps weight decay. **Fixed** keeps the weighted covariance, drops weight decay, and rescales every matrix back to a fixed norm after each update.

## Update rule

For each of the 72 hidden weight matrices $`W`$ (gradient $`G_t`$, update $`t`$); the covariance is refreshed on every update using the full batch.

Plain arm covariance:

```math
C_t = \frac{1}{N}\sum_{i=1}^{N} x_i x_i^\top
```

Fixed arm covariance (weighted):

```math
C_t = \frac{1}{N}\sum_{i=1}^{N} \frac{x_i x_i^\top}{\max\!\left(\lVert W_{t-1} x_i \rVert^2,\ f_t\right)}, \qquad f_t = \max\!\left(10^{-12},\ 10^{-6}\cdot \tfrac{1}{N}\textstyle\sum_{j} \lVert W_{t-1} x_j \rVert^2\right)
```

Both arms:

```math
\begin{aligned}
\bar C_t &= 0.95\,\bar C_{t-1} + 0.05\,C_t \\
P_t &= V\,\operatorname{diag}\!\left((\max(\lambda_j, 0) + \delta_t)^{-1/2}\right) V^\top, \qquad \delta_t = \max\!\left(10^{-12},\ 0.01\cdot \operatorname{tr}(\bar C_t)/n\right) \\
M_t &= 0.95\, M_{t-1} + 0.05\, G_t, \qquad N_t = 0.05\, G_t + 0.95\, M_t \\
D_t &= \frac{\operatorname{msign}(N_t P_t)}{\lVert \operatorname{msign}(N_t P_t) \rVert_F}\, P_t
\end{aligned}
```

Plain arm step:

```math
W_t = (1 - 0.05\,\eta_t)\, W_{t-1} - \eta_t\, D_t
```

Fixed arm step ($`r`$ = each matrix's norm right after update 976; no weight decay):

```math
\tilde W_t = W_{t-1} - \eta_t\, D_t, \qquad W_t = r\, \frac{\tilde W_t}{\lVert \tilde W_t \rVert_F} \quad (t \ge 977)
```

$`\eta_t = 0.0275 \cdot \min\!\left(1,\ (1 - s/3250)/0.7\right)`$, $`s`$ = zero-based update index (975 … 3249).

Source: `covariance-muon-archive/covariance-ablation/source/train.py:L78-L98` (covariance; plain vs. weighted at L88), `L240-L247` (inverse root), `L250-L259` (direction), `L315-L323` (decay, step, radius projection), `L573-L576` (schedule). [Trainer](../covariance-muon-archive/covariance-ablation/source/train.py).

| Symbol | Meaning |
|---|---|
| $`x_i`$ | The input vector this layer saw for token $`i`$; $`N`$ = 524,288 tokens |
| $`C_t`$ | Fresh covariance. Plain: ordinary average of $`x x^\top`$. Weighted: each token weighted by one over its squared output size (floored at $`f_t`$) |
| $`\bar C_t`$ | Running average (EMA) of $`C`$ |
| $`\lambda, V`$, $`\delta_t`$, $`n`$ | Eigenvalues/eigenvectors of $`\bar C_t`$, damping (1% of mean eigenvalue), input width |
| $`P_t`$ | Preconditioner: inverse square root of the damped covariance |
| $`M_t`$, $`N_t`$ | Momentum and its Nesterov-style blend with the current gradient |
| $`\operatorname{msign}(A)`$ | Matrix sign / polar factor, via 12 bfloat16 Newton–Schulz iterations |
| $`D_t`$ | Direction: unit-norm matrix sign multiplied by $`P`$, so its size depends on $`P`$ |
| $`r`$ | Fixed radius per matrix (fixed arm only) |
| $`\eta_t`$ | Learning rate |

Note: the fixed arm projects only the weight back to radius $`r`$; it does not first rescale the proposal to length $`\eta_t r`$ as full MuonH does ([full-muonh-plain](../full-muonh-plain/README.md)).

## Settings
- Start: step-975 ordinary-Muon checkpoint (seed 0), validation 3.6683349609375; target 3250.
- Seed 0, one seed per arm.
- Peak LR 0.0275, linear decay to 0 at 3250. Weight decay 0.05 (plain) or 0 (fixed).
- Refresh every update; EMA 0.95; damping 0.01 × mean eigenvalue; full-batch covariance on 8 GPUs.
- Stop if validation ≥ 0.20 above the run's best, or > 0.40 above historical ordinary Muon at a matched step.
- 8 × H100.

## Results

| Run | Validation loss | Files |
|---|---:|---|
| Plain input covariance, seed 0 | 3.361751 (update 3250) | [`results/plain.log.gz`](results/plain.log.gz) |
| Weighted, fixed radius, seed 0 | 3.909641 (update 1000, stopped by validation-spike guard) | [`results/fixed.log.gz`](results/fixed.log.gz) |
| Ordinary Muon, historical | 3.27748 (update 3250) | — |
| Weighted every-update covariance, historical | 3.46003 (update 3250) | [covariance-cadence](../covariance-cadence/README.md) |

Full write-up: [archive RESULTS.md](../covariance-muon-archive/covariance-ablation/RESULTS.md).

## Files

| File | What it is |
|---|---|
| [`results/plain.log.gz`](results/plain.log.gz) | Compressed console log of the plain arm |
| [`results/fixed.log.gz`](results/fixed.log.gz) | Compressed console log of the fixed-radius arm |
| [`../covariance-muon-archive/covariance-ablation/`](../covariance-muon-archive/covariance-ablation/) | Trainer, validation and geometry CSVs, plots and spectrum summaries |
