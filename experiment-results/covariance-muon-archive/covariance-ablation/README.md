# Covariance ablation: plain input covariance, and weighted covariance with fixed weight norms

**What this run changes:** Two one-change ablations of the earlier every-update weighted covariance run ([covariance-cadence](../covariance-cadence/README.md), refresh 1). **Plain** drops the per-token weighting (every token counts equally) and keeps weight decay. **Fixed** keeps the weighted covariance but drops weight decay and rescales each matrix back to a fixed norm after every update.

## Update rule

For each of the 72 hidden weight matrices $`W`$ (shape out × in, gradient $`G_t`$, update $`t`$). Both arms refresh the covariance on every update ($`k = 1`$) using the full batch.

**Covariance estimate.** Plain arm:

```math
C_t = \frac{1}{N}\sum_{i=1}^{N} x_i x_i^\top
```

Fixed arm (same weighted estimate as the earlier runs):

```math
\begin{aligned}
f_t &= \max\!\left(10^{-12},\ 10^{-6}\cdot \tfrac{1}{N}\textstyle\sum_{j} \lVert W_{t-1} x_j \rVert^2\right) \\
C_t &= \frac{1}{N}\sum_{i=1}^{N} \frac{x_i x_i^\top}{\max\!\left(\lVert W_{t-1} x_i \rVert^2,\ f_t\right)}
\end{aligned}
```

**Shared preconditioner and direction:**

```math
\begin{aligned}
\bar C_t &= 0.95\,\bar C_{t-1} + 0.05\,C_t \qquad (\bar C = C \text{ at update 976}) \\
\delta_t &= \max\!\left(10^{-12},\ 0.01\cdot \operatorname{tr}(\bar C_t)/n\right) \\
P_t &= V\,\operatorname{diag}\!\left((\max(\lambda_j, 0) + \delta_t)^{-1/2}\right) V^\top, \qquad \bar C_t = V \operatorname{diag}(\lambda)\, V^\top \\
M_t &= 0.95\, M_{t-1} + 0.05\, G_t \\
N_t &= 0.05\, G_t + 0.95\, M_t \\
Q_t &= \operatorname{msign}(N_t P_t) \\
D_t &= \frac{Q_t}{\lVert Q_t \rVert_F}\, P_t
\end{aligned}
```

**Weight step.** Plain arm (decoupled weight decay 0.05):

```math
W_t = (1 - 0.05\,\eta_t)\, W_{t-1} - \eta_t\, D_t
```

Fixed arm (no weight decay; the radius $`r`$ is each matrix's norm right after update 976):

```math
\begin{aligned}
W_{976} &= W_{975} - \eta\, D_{976}, \qquad r = \lVert W_{976} \rVert_F \\
\tilde W_t &= W_{t-1} - \eta_t\, D_t, \qquad W_t = r\, \frac{\tilde W_t}{\lVert \tilde W_t \rVert_F} \quad (t \ge 977)
\end{aligned}
```

Learning rate in both arms: $`\eta_t = 0.0275 \cdot \min\!\left(1,\ (1 - s/3250)/0.7\right)`$, $`s`$ = zero-based update index (975 … 3249).

Source:
- `covariance-ablation/source/train.py:L78-L98` — covariance; line 88 switches between plain (`z = x`) and weighted
- `covariance-ablation/source/train.py:L240-L247` — damped inverse square root
- `covariance-ablation/source/train.py:L250-L259` — momentum, $`\operatorname{msign}(NP)`$, normalise, multiply by $`P`$
- `covariance-ablation/source/train.py:L315-L323` — weight decay (plain only), step, and fixed-radius projection
- `covariance-ablation/source/train.py:L573-L576` — learning-rate schedule

| Symbol | Meaning |
|---|---|
| $`x_i`$ | The input vector this layer saw for token $`i`$; $`N`$ = 524,288 tokens |
| $`C_t`$ | Fresh input covariance. Plain: ordinary average of $`x x^\top`$. Weighted: each token weighted by one over its squared output size |
| $`f_t`$ | Floor on the squared output size (weighted arm only) |
| $`\bar C_t`$, $`\delta_t`$, $`P_t`$ | Running-average covariance, damping (1% of mean eigenvalue), and its damped inverse square root |
| $`n`$ | Input width of $`W`$ |
| $`M_t`$, $`N_t`$ | Momentum and its Nesterov-style blend with the current gradient |
| $`\operatorname{msign}(A)`$ | Matrix sign / polar factor, via 12 bfloat16 Newton–Schulz iterations |
| $`D_t`$ | Direction: unit-norm matrix sign, then multiplied by $`P`$ (so its size depends on $`P`$) |
| $`r`$ | Fixed radius of each matrix in the fixed arm |
| $`\eta_t`$ | Learning rate |

Note: in the fixed arm only the *weight* is projected back to radius $`r`$; the proposal $`\eta_t D_t`$ is **not** first rescaled to length $`\eta_t r`$. That is the difference from the later "full MuonH" rule in [full-muonh-plain](../full-muonh-plain/README.md) and [weighted-muonh](../weighted-muonh/README.md).

## Settings
- **Start:** restored step-975 ordinary-Muon checkpoint (seed 0), validation loss 3.6683349609375. Trains to 3250.
- **Seed:** 0 (one seed).
- **Hidden-matrix LR:** peak 0.0275, linear decay to 0 at 3250. Weight decay 0.05 (plain) or 0 (fixed).
- **Refresh interval:** 1 (every update). EMA 0.95. Damping 0.01 × mean eigenvalue, floor 10⁻¹².
- **Covariance sample:** full 524,288-token batch on 8 GPUs.
- **Stopping guards:** stop if validation ≥ 0.20 above the run's best, or > 0.40 above historical ordinary Muon at a matched step.
- **Other parameters:** AdamW for embedding/head/scalars as in the other covariance runs.
- **Hardware:** 8 × H100.

## Results

| Run | Validation loss | Files |
|---|---:|---|
| Plain input covariance, seed 0 | 3.361751 (update 3250) | [`validation.csv`](validation.csv), [`../../covariance-ablation/results/plain.log.gz`](../../covariance-ablation/results/plain.log.gz) |
| Weighted, fixed radius, seed 0 | 3.909641 (update 1000, stopped: validation spike) | [`validation.csv`](validation.csv), [`../../covariance-ablation/results/fixed.log.gz`](../../covariance-ablation/results/fixed.log.gz) |
| Ordinary Muon, historical | 3.27748 (update 3250) | [`source/historical-baseline.log`](source/historical-baseline.log) |
| Weighted every-update covariance, historical | 3.46003 (update 3250) | [covariance-cadence](../covariance-cadence/README.md) |

Full write-up: [RESULTS.md](RESULTS.md).

![Validation](validation.png)

## Files

| File | What it is |
|---|---|
| [`RESULTS.md`](RESULTS.md) | Write-up of both arms |
| [`source/train.py`](source/train.py) | Trainer for both arms (`--mode plain` or `--mode fixed`) |
| [`source/diagnostics.py`](source/diagnostics.py), [`source/parent-config.json`](source/parent-config.json), [`source/checkpoint-audit.json`](source/checkpoint-audit.json), [`source/historical-baseline.log`](source/historical-baseline.log) | Helpers, parent config, checkpoint hashes, Muon reference |
| [`validation.csv`](validation.csv), [`validation.png`](validation.png) | Validation loss for both arms |
| [`geometry.csv`](geometry.csv) | Per-update weight and update geometry |
| [`spectrum-summary.csv`](spectrum-summary.csv), [`plain-spectrum-diagnostics.csv`](plain-spectrum-diagnostics.csv) | Preconditioner eigenvalue summaries |
| [`muon-comparison-with-lr.csv`](muon-comparison-with-lr.csv), [`absolute-update-vs-lr.png`](absolute-update-vs-lr.png), [`relative-update-vs-lr.png`](relative-update-vs-lr.png) | Update size against learning rate, compared with Muon |
| [`first-25-ratios.png`](first-25-ratios.png), [`plain-update-and-covariance.png`](plain-update-and-covariance.png) | Early-update ratios and plain-arm update/covariance plots |
| [`summary.json`](summary.json) | Machine-readable summary |
| [`results/`](results/) | Raw per-arm results |
| [`../../covariance-ablation/`](../../covariance-ablation/) | Compressed console logs of both arms |
