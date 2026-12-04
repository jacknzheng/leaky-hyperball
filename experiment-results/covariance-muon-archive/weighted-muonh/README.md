# Weighted covariance MuonH, full batch, refresh every 25

**What this run changes:** Replaces ordinary Muon after update 975 with a covariance-preconditioned direction, and keeps every hidden matrix on a sphere of fixed Frobenius norm ("MuonH", hyperball). The covariance is estimated on the whole batch and refreshed every 25 updates.

All four weighted-MuonH runs share one update rule; they differ only in how often the covariance is refreshed ($`k`$) and whether it is estimated on the whole batch or a 1/8 sample. This run: $`k = 25`$, full batch.

## Update rule

For each of the 72 hidden weight matrices $`W`$ (shape out × in, gradient $`G_t`$, update $`t`$). Every $`k`$ updates (a "refresh") the input covariance and its inverse square root are recomputed; in between, the last $`P`$ is reused.

```math
\begin{aligned}
f_t &= \max\!\left(10^{-12},\ 10^{-6}\cdot \tfrac{1}{N}\textstyle\sum_{j} \lVert W_{t-1} x_j \rVert^2\right) \\
C_t &= \frac{1}{N}\sum_{i=1}^{N} \frac{x_i x_i^\top}{\max\!\left(\lVert W_{t-1} x_i \rVert^2,\ f_t\right)} \\
\bar C_t &= 0.95\,\bar C_{t-k} + 0.05\,C_t \qquad (\bar C = C \text{ at the first refresh}) \\
\delta_t &= \max\!\left(10^{-12},\ 0.01\cdot \operatorname{tr}(\bar C_t)/n\right) \\
P_t &= V\,\operatorname{diag}\!\left((\max(\lambda_j, 0) + \delta_t)^{-1/2}\right) V^\top, \qquad \bar C_t = V \operatorname{diag}(\lambda)\, V^\top
\end{aligned}
```

Then on every update:

```math
\begin{aligned}
M_t &= 0.95\, M_{t-1} + 0.05\, G_t \\
N_t &= 0.05\, G_t + 0.95\, M_t \\
D_t &= \operatorname{msign}(N_t P)\, P \\
\tilde W_t &= W_{t-1} - \eta_t\, r\, \frac{D_t}{\lVert D_t \rVert_F} \\
W_t &= r\, \frac{\tilde W_t}{\lVert \tilde W_t \rVert_F}
\end{aligned}
```

with $`r = \lVert W_{975} \rVert_F`$ (each matrix's own norm in the step-975 checkpoint) and $`\eta_t = 0.018 \cdot \min\!\left(1,\ (1 - s/3250)/0.7\right)`$, where $`s`$ is the zero-based update index (975 … 3249). Because $`s \ge 975`$, this is a straight linear decay from 0.018 to 0.

Source:
- `weighted-muonh/train.py:L78-L98` — weighted covariance with the floor `collect_covariance`
- `weighted-muonh/train.py:L232-L239` — damped inverse square root `inverse_root`
- `weighted-muonh/train.py:L242-L248` — momentum and $`\operatorname{msign}(NP)P`$ `covariance_update`
- `weighted-muonh/train.py:L251-L258` — MuonH step and radius projection `apply_muonh`
- `weighted-muonh/train.py:L285-L306` — EMA, refresh and radius bookkeeping inside `CadenceMuon.step`
- `weighted-muonh/train.py:L520` (refresh test) and `weighted-muonh/train.py:L560-L563` (learning-rate schedule)

| Symbol | Meaning |
|---|---|
| $`W`$ | One hidden weight matrix (attention q, k, v, output; MLP expansion, projection) in one of 12 blocks |
| $`x_i`$ | The input vector that this layer saw for token $`i`$ (what $`W`$ multiplies) |
| $`N`$ | number of token activations in the batch: 524,288 |
| $`f_t`$ | A floor so that tokens with almost-zero output do not get a huge weight |
| $`C_t`$ | Fresh "weighted covariance": an average of $`x x^\top`$ where each token counts more if its output $`Wx`$ is small |
| $`\bar C_t`$ | Running average (EMA) of $`C`$: keep 95% of the old estimate, add 5% of the new one, once per refresh |
| $`n`$ | Input width of $`W`$ (768, or 3,072 for the MLP projection) |
| $`\delta_t`$ | Damping: 1% of the average eigenvalue, added so tiny eigenvalues do not explode |
| $`\lambda, V`$ | Eigenvalues and eigenvectors of $`\bar C_t`$ (negative rounding errors are clipped to 0) |
| $`P`$ | Preconditioner, the inverse square root of the damped covariance. It stretches rarely-used input directions and shrinks common ones |
| $`M_t`$ | Momentum: a running average of gradients (carried over from the ordinary-Muon checkpoint) |
| $`N_t`$ | Nesterov-style blend of the current gradient and the momentum |
| $`\operatorname{msign}(A)`$ | Matrix sign / polar factor: keeps $`A`$'s singular vectors and sets every singular value to 1. Approximated by 12 bfloat16 Newton–Schulz iterations with coefficients (2, −1.5, 0.5) |
| $`D_t`$ | Update direction: $`P`$ is applied on both sides of the matrix sign |
| $`r`$ | The fixed radius (Frobenius norm) each matrix is held at |
| $`\eta_t`$ | Learning rate; the step moves each matrix by $`\eta_t r`$ before re-projection |
| $`\lVert\cdot\rVert_F`$ | Frobenius norm: square root of the sum of all squared entries |

## Settings
- **Start:** restored step-975 checkpoint (seed 0, ordinary Muon at peak LR 0.0275 for updates 1–975), validation loss 3.6683349609375. Trains updates 976 → 3250.
- **Seed:** 0 (one seed).
- **Hidden-matrix LR:** peak 0.018, linear decay to 0 at update 3250 (formula above). No weight decay on hidden matrices.
- **Refresh interval:** $`k = 25`$; refreshes on updates 976, 1001, 1026, … EMA half-life ≈ 338 updates.
- **Covariance sample:** every token of the 524,288-token batch.
- **Covariance EMA:** 0.95 per refresh. **Damping:** 0.01 × mean eigenvalue, floor 10⁻¹². **Output floor:** max(10⁻¹², 10⁻⁶ × mean squared output norm).
- **Other parameters:** AdamW (β = 0.8, 0.95; ε = 10⁻¹⁰; weight decay 0.001) for embedding (LR 0.7), output head (0.004) and scalar/1-D parameters (0.015), same decay schedule.
- **Batch:** 524,288 tokens (8 GPUs × 64 sequences × 1,024). Validation on 10,485,760 tokens.
- **Stopping guards:** stop if validation is ≥ 0.20 above the run's best, or > 0.40 above historical ordinary Muon at a matched step (not triggered).
- **Hardware:** 8 × H100, PyTorch 2.11.0+cu128, CUDA 12.8, Python 3.12.

## Results

| Run | Validation loss (update 3250) | Files |
|---|---:|---|
| This run, seed 0 | 3.2834839820861816 | [`results/result.json`](results/result.json), [`validation.csv`](validation.csv) |
| Ordinary Muon, historical reference | 3.27748 | [`historical-baseline.log`](historical-baseline.log) |

Lower is better. One seed. See the [archive overview](../README.md) for the side-by-side table of all covariance runs.

![Validation](validation.png)

## Files

| File | What it is |
|---|---|
| [`train.py`](train.py) | Exact trainer that was run (byte-identical to `results/source.py`) |
| [`diagnostics.py`](diagnostics.py) | Helper that measures update geometry and feature changes |
| [`checkpoint-audit.json`](checkpoint-audit.json) | Hashes of the step-975 input checkpoint |
| [`historical-baseline.log`](historical-baseline.log) | Historical ordinary-Muon validation curve used for the stopping guard |
| [`validation.csv`](validation.csv) | Validation loss per evaluation, with gaps to historical ordinary Muon and to the earlier (non-MuonH) interval-25 covariance run |
| [`validation.png`](validation.png) | Validation-loss curve of this run |
| [`verification.json`](verification.json) | Post-run checks (replay hashes, finite values, update counts) |
| [`results/`](results/) | Config, result, metrics, per-matrix norms, spectrum summaries, feature probes and replay hashes per GPU |
| [`training-geometry/by-block`](training-geometry/by-block) | The covariance-and-activation panels split out per transformer block |
| [`training-geometry/covariance-and-activations-by-matrix.csv`](training-geometry/covariance-and-activations-by-matrix.csv) | Condition number, inverse-root amplification and output size for every matrix |
| [`training-geometry/covariance-and-activations.png`](training-geometry/covariance-and-activations.png) | Median covariance conditioning and activation size per matrix type |
| [`training-geometry/optimizer-by-update.csv`](training-geometry/optimizer-by-update.csv) | Per-update weight norm, update size and learning rate |
| [`training-geometry/weights-and-learning-rate.png`](training-geometry/weights-and-learning-rate.png) | Weight norms, update sizes and learning rate over training |
| [`../../weighted-muonh/`](../../weighted-muonh/) | Compressed console log of this run |
