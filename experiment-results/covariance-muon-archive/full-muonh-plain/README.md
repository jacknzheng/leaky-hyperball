# Full MuonH with plain input covariance, refresh every update (partial record)

**What this run changes:** Takes the plain-covariance arm of the [covariance ablation](../covariance-ablation/README.md) (every token weighted equally, refresh every update) and from update 977 onward switches it to the full MuonH step: each proposal is rescaled to length $`\eta r`$, then the matrix is projected back to its fixed norm $`r`$. Only validation through update 3150 survives locally.

## Update rule

For each of the 72 hidden weight matrices $`W`$ (shape out × in, gradient $`G_t`$, update $`t`$). The covariance and preconditioner are refreshed on every update using the full batch.

```math
\begin{aligned}
C_t &= \frac{1}{N}\sum_{i=1}^{N} x_i x_i^\top \\
\bar C_t &= 0.95\,\bar C_{t-1} + 0.05\,C_t \qquad (\bar C = C \text{ at update 976}) \\
\delta_t &= \max\!\left(10^{-12},\ 0.01\cdot \operatorname{tr}(\bar C_t)/n\right) \\
P_t &= V\,\operatorname{diag}\!\left((\max(\lambda_j, 0) + \delta_t)^{-1/2}\right) V^\top, \qquad \bar C_t = V \operatorname{diag}(\lambda)\, V^\top \\
M_t &= 0.95\, M_{t-1} + 0.05\, G_t \\
N_t &= 0.05\, G_t + 0.95\, M_t \\
D_t &= \frac{\operatorname{msign}(N_t P_t)}{\lVert \operatorname{msign}(N_t P_t) \rVert_F}\, P_t
\end{aligned}
```

Update 976 replays the plain-covariance ablation step (with weight decay) and fixes the radius:

```math
W_{976} = (1 - 0.05\,\eta)\, W_{975} - \eta\, D_{976}, \qquad r = \lVert W_{976} \rVert_F
```

From update 977 on (full MuonH, no weight decay):

```math
\begin{aligned}
\tilde W_t &= W_{t-1} - \eta_t\, r\, \frac{D_t}{\lVert D_t \rVert_F} \\
W_t &= r\, \frac{\tilde W_t}{\lVert \tilde W_t \rVert_F}
\end{aligned}
```

with $`\eta_t = 0.0275 \cdot \min\!\left(1,\ (1 - s/3250)/0.7\right)`$, $`s`$ = zero-based update index (975 … 3249).

Source:
- `full-muonh-plain/source/train.py:L78-L96` — plain covariance (`sigma = x.T @ x / N`, line 87)
- `full-muonh-plain/source/train.py:L238-L245` — damped inverse square root
- `full-muonh-plain/source/train.py:L248-L257` — momentum, $`\operatorname{msign}(NP)`$, normalise, multiply by $`P`$
- `full-muonh-plain/source/train.py:L283-L298` — EMA refresh
- `full-muonh-plain/source/train.py:L312-L325` — update-976 replay, radius, and MuonH step with projection
- `full-muonh-plain/source/train.py:L575-L578` — learning-rate schedule

| Symbol | Meaning |
|---|---|
| $`x_i`$ | The input vector this layer saw for token $`i`$; $`N`$ = 524,288 tokens |
| $`C_t`$ | Plain input covariance: ordinary average of $`x x^\top`$ (no per-token weighting) |
| $`\bar C_t`$ | Running average (EMA) of $`C`$ |
| $`n`$ | Input width of $`W`$ |
| $`\delta_t`$ | Damping, 1% of the mean eigenvalue |
| $`\lambda, V`$ | Eigenvalues and eigenvectors of $`\bar C_t`$ |
| $`P_t`$ | Preconditioner: inverse square root of the damped covariance |
| $`M_t`$, $`N_t`$ | Momentum and its Nesterov-style blend with the current gradient |
| $`\operatorname{msign}(A)`$ | Matrix sign / polar factor (singular values set to 1), via 12 bfloat16 Newton–Schulz iterations |
| $`D_t`$ | Direction. The normalisation inside $`D_t`$ does not matter after 976, because $`D_t`$ is normalised again in the MuonH step |
| $`r`$ | Fixed radius: each matrix's norm right after update 976 |
| $`\eta_t`$ | Learning rate; each MuonH step moves a matrix by $`\eta_t r`$ before re-projection |

## Settings
- **Start:** restored step-975 ordinary-Muon checkpoint (seed 0), validation loss 3.6683349609375.
- **Seed:** 0 (one seed).
- **Hidden-matrix LR:** peak 0.0275, linear decay to 0 at 3250. Weight decay 0.05 only on update 976, then 0.
- **Refresh interval:** 1 (every update). EMA 0.95. Damping 0.01 × mean eigenvalue, floor 10⁻¹².
- **Covariance sample:** full 524,288-token batch on 8 GPUs.
- **Other parameters:** AdamW for embedding/head/scalars as in the other covariance runs.
- **Hardware:** 8 × H100.
- **Record:** validation observed through update 3150; matrix geometry through update 2350. Final result and final checkpoint not recorded.

## Results

| Run | Validation loss | Files |
|---|---:|---|
| Full MuonH + plain covariance, seed 0 | 3.334926 (update 3150, last observed) | [`observed-validation.txt`](observed-validation.txt), [`validation.csv`](validation.csv) |
| Ordinary Muon, historical | 3.28456 (update 3150) | [`validation.csv`](validation.csv) |

![Validation](validation.png)

## Files

| File | What it is |
|---|---|
| [`source/train.py`](source/train.py) | Trainer that was run |
| [`source/diagnostics.py`](source/diagnostics.py), [`source/parent-config.json`](source/parent-config.json), [`source/checkpoint-audit.json`](source/checkpoint-audit.json), [`source/historical-baseline.log`](source/historical-baseline.log) | Helpers, parent config, checkpoint hashes, Muon reference |
| [`observed-validation.txt`](observed-validation.txt) | Validation loss at each recorded update (975 → 3150) |
| [`validation.csv`](validation.csv), [`validation.png`](validation.png) | Validation loss compared with ordinary Muon |
| [`movement.csv`](movement.csv), [`relative-step-and-turn.png`](relative-step-and-turn.png), [`weight-and-update-norms.png`](weight-and-update-norms.png) | Per-update step size, rotation angle, weight and update norms |
| [`run/matrix-norms.csv.gz`](run/matrix-norms.csv.gz), `run/replay-rank*.json` | Per-matrix norms and first-update replay hashes |
| [`../../full-muonh-plain/`](../../full-muonh-plain/) | Per-matrix plots, overlays with ordinary Muon, and raw spectrum tensors |
