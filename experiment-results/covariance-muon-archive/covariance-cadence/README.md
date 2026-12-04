# Earlier weighted covariance Muon: refresh every 15, 5 or 1 updates

**What this run changes:** Three runs replace ordinary Muon after update 975 with a covariance-preconditioned direction and test how often the covariance is refreshed (every 15, 5 or 1 updates). Unlike the later MuonH runs, weights are *not* held on a fixed-norm sphere: they use ordinary decoupled weight decay, and the step size depends on the preconditioner, so the weight norms grew a lot.

## Update rule

For each of the 72 hidden weight matrices $`W`$ (shape out × in, gradient $`G_t`$, update $`t`$). Every $`k`$ updates (a "refresh", $`k`$ = 15, 5 or 1) the input covariance and its inverse square root are recomputed on the full batch; in between, the last $`P`$ is reused.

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
Q_t &= \operatorname{msign}(N_t P) \\
D_t &= \frac{Q_t}{\lVert Q_t \rVert_F}\, P \\
W_t &= (1 - 0.05\,\eta_t)\, W_{t-1} - \eta_t\, D_t
\end{aligned}
```

with $`\eta_t = 0.0275 \cdot \min\!\left(1,\ (1 - s/3250)/0.7\right)`$, where $`s`$ is the zero-based update index (975 … 3249): a straight linear decay from 0.0275 to 0.

Source (pilot 975 → 1250 used `train.py`; the 1250 → 3250 continuation used `train-continuation.py`, whose update code is identical):
- `covariance-cadence/train.py:L78-L98` — weighted covariance with the floor
- `covariance-cadence/train.py:L240-L247` — damped inverse square root
- `covariance-cadence/train.py:L250-L259` — momentum, $`\operatorname{msign}(NP)`$, normalise, multiply by $`P`$
- `covariance-cadence/train.py:L285-L316` — EMA refresh, weight decay and step
- `covariance-cadence/train.py:L517` (refresh test) and `covariance-cadence/train.py:L557-L560` (learning-rate schedule)
- `covariance-cadence/train-continuation.py:L251-L259`, `L315-L316`, `L563-L566` — same lines in the continuation trainer

| Symbol | Meaning |
|---|---|
| $`W`$ | One hidden weight matrix (attention q, k, v, output; MLP expansion, projection) in one of 12 blocks |
| $`x_i`$ | The input vector that this layer saw for token $`i`$ |
| $`N`$ | Number of token activations in the batch (524,288) |
| $`f_t`$ | Floor so tokens with almost-zero output do not get a huge weight |
| $`C_t`$ | Fresh weighted covariance: average of $`x x^\top`$, each token weighted by one over its squared output size |
| $`\bar C_t`$ | Running average (EMA) of $`C`$, updated once per refresh |
| $`n`$ | Input width of $`W`$ (768, or 3,072 for the MLP projection) |
| $`\delta_t`$ | Damping, 1% of the mean eigenvalue |
| $`\lambda, V`$ | Eigenvalues and eigenvectors of $`\bar C_t`$ |
| $`P`$ | Preconditioner: inverse square root of the damped covariance |
| $`M_t`$, $`N_t`$ | Momentum and its Nesterov-style blend with the current gradient |
| $`\operatorname{msign}(A)`$ | Matrix sign / polar factor (all singular values set to 1), via 12 bfloat16 Newton–Schulz iterations |
| $`Q_t / \lVert Q_t \rVert_F`$ | The matrix sign scaled to unit Frobenius norm, **before** the outer $`P`$. The final step size $`\lVert D_t \rVert_F`$ is therefore set by $`P`$ and is not fixed |
| $`\eta_t`$ | Learning rate |
| $`0.05`$ | Decoupled weight decay on hidden matrices |

## Settings
- **Start:** restored step-975 checkpoint (seed 0, ordinary Muon at peak LR 0.0275), validation loss 3.6683349609375. Pilot 975 → 1250, then each arm resumed its own complete step-1250 state through 3250.
- **Seed:** 0 (one seed).
- **Hidden-matrix LR:** peak 0.0275, linear decay to 0 at 3250. Weight decay 0.05.
- **Refresh interval:** 15, 5 or 1; refreshes on updates 976 + j·k. EMA 0.95 per refresh (half-lives ≈ 203, 68, 13.5 updates).
- **Covariance sample:** every token of the 524,288-token batch, all 8 GPUs.
- **Damping:** 0.01 × mean eigenvalue, floor 10⁻¹². **Output floor:** max(10⁻¹², 10⁻⁶ × mean squared output norm).
- **Other parameters:** AdamW (embedding 0.7, head 0.004, scalars 0.015; β = 0.8, 0.95; weight decay 0.001), same schedule.
- **Hardware:** 8 × H100 SXM, PyTorch 2.11.0+cu128.

## Results

| Run | Validation loss (update 1250, pilot) | Validation loss (update 3250) | Files |
|---|---:|---:|---|
| Refresh 15, seed 0 | 3.752529 | 3.320777 | [`pilot/covariance-15/`](pilot/covariance-15/), [`full/covariance-15/`](full/covariance-15/) |
| Refresh 5, seed 0 | 3.835299 | 3.367416 | [`pilot/covariance-5/`](pilot/covariance-5/), [`full/covariance-5/`](full/covariance-5/) |
| Refresh 1, seed 0 | 4.093565 | 3.460030 | [`pilot/covariance-1/`](pilot/covariance-1/), [`full/covariance-1/`](full/covariance-1/) |
| Refresh 25, historical reference (not rerun) | — | 3.306494 | [`references/normalized-source.py`](references/normalized-source.py) |
| Ordinary Muon, historical reference | — | 3.27748 | [`historical-baseline.log`](historical-baseline.log) |

Lower is better. Full discussion, weight-growth accounting and diagnostics are in [RESULTS.md](RESULTS.md).

![Loss and movement comparison](full-comparison.png)

## Files

| File | What it is |
|---|---|
| [`RESULTS.md`](RESULTS.md) | Full write-up: results, timing, weight-growth accounting, provenance, follow-ups |
| [`train.py`](train.py) | Pilot trainer (975 → 1250) |
| [`train-continuation.py`](train-continuation.py) | Continuation trainer (1250 → 3250) |
| [`diagnostics.py`](diagnostics.py) | Geometry and feature-probe helpers |
| [`references/normalized-source.py`](references/normalized-source.py) | Trainer of the historical interval-25 run (same update rule, `--refresh-every 25`) |
| [`references/prefix-source.py`](references/prefix-source.py) | Trainer that produced the step-975 ordinary-Muon checkpoint |
| `references/historical-covariance-25-*.jsonl.gz` | Metrics of the historical interval-25 run |
| [`pilot/`](pilot/), [`full/`](full/) | Per-arm config, result, metrics, per-matrix norms, spectrum summaries, feature probes, replay hashes, source snapshot |
| [`full-comparison.png`](full-comparison.png), [`pilot-comparison.png`](pilot-comparison.png) | Loss and weight-movement comparison |
| [`covariance-diagnostics.png`](covariance-diagnostics.png), `covariance-spectra*.png`, [`covariance-stable-rank.png`](covariance-stable-rank.png) | Covariance conditioning and eigenvalue spectra |
| [`relative-weight-update.png`](relative-weight-update.png), [`relative-weight-update.csv`](relative-weight-update.csv) | Update size relative to weight size |
| [`layer-diagnostics.csv`](layer-diagnostics.csv), [`full-summary.json`](full-summary.json), [`pilot-summary.json`](pilot-summary.json), [`diagnostic-summary.json`](diagnostic-summary.json) | Machine-readable summaries |
| [`checkpoint-audit.json`](checkpoint-audit.json), [`completion-verification.json`](completion-verification.json), [`continuation-tests.json`](continuation-tests.json), `*cpu-tests.json` | Audit and test records |
| [`../../covariance-cadence/`](../../covariance-cadence/) | PDF figures and compressed console logs for these runs |
