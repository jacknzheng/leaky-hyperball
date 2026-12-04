# Covariance Muon cadence experiments

**What this run changes:** Three runs replace ordinary Muon after update 975 with weighted-covariance-preconditioned Muon and test how often the covariance is refreshed: every 15, 5 or 1 updates. Weights use ordinary weight decay (no fixed-norm sphere), and the step size depends on the preconditioner.

## Update rule

For each of the 72 hidden weight matrices $`W`$ (gradient $`G_t`$, update $`t`$). Every $`k`$ updates ($`k`$ = 15, 5 or 1) the covariance and preconditioner are recomputed on the full batch; in between, the last $`P`$ is reused.

```math
\begin{aligned}
f_t &= \max\!\left(10^{-12},\ 10^{-6}\cdot \tfrac{1}{N}\textstyle\sum_{j} \lVert W_{t-1} x_j \rVert^2\right) \\
C_t &= \frac{1}{N}\sum_{i=1}^{N} \frac{x_i x_i^\top}{\max\!\left(\lVert W_{t-1} x_i \rVert^2,\ f_t\right)} \\
\bar C_t &= 0.95\,\bar C_{t-k} + 0.05\,C_t \\
P_t &= V\,\operatorname{diag}\!\left((\max(\lambda_j, 0) + \delta_t)^{-1/2}\right) V^\top, \qquad \delta_t = \max\!\left(10^{-12},\ 0.01\cdot \operatorname{tr}(\bar C_t)/n\right) \\
M_t &= 0.95\, M_{t-1} + 0.05\, G_t \\
N_t &= 0.05\, G_t + 0.95\, M_t \\
Q_t &= \operatorname{msign}(N_t P) \\
W_t &= (1 - 0.05\,\eta_t)\, W_{t-1} - \eta_t\, \frac{Q_t}{\lVert Q_t \rVert_F}\, P
\end{aligned}
```

with $`\eta_t = 0.0275 \cdot \min\!\left(1,\ (1 - s/3250)/0.7\right)`$, $`s`$ = zero-based update index (975 … 3249), i.e. linear decay to 0.

Source: `covariance-muon-archive/covariance-cadence/train.py:L78-L98` (covariance), `L240-L247` (inverse root), `L250-L259` (direction), `L285-L316` (refresh, decay, step), `L557-L560` (schedule). The 1250 → 3250 continuation used [`train-continuation.py`](../covariance-muon-archive/covariance-cadence/train-continuation.py), with identical update code at `L251-L259` and `L315-L316`.

| Symbol | Meaning |
|---|---|
| $`x_i`$ | The input vector this layer saw for token $`i`$; $`N`$ = 524,288 tokens |
| $`f_t`$ | Floor on the squared output size, so near-silent tokens do not dominate |
| $`C_t`$ | Weighted covariance: average of $`x x^\top`$, each token weighted by one over its squared output size |
| $`\bar C_t`$ | Running average (EMA) of $`C`$, updated once per refresh |
| $`\lambda, V`$ | Eigenvalues and eigenvectors of $`\bar C_t`$ |
| $`\delta_t`$ | Damping, 1% of the mean eigenvalue; $`n`$ = input width of $`W`$ |
| $`P`$ | Preconditioner: inverse square root of the damped covariance |
| $`M_t`$, $`N_t`$ | Momentum and its Nesterov-style blend with the current gradient |
| $`\operatorname{msign}(A)`$ | Matrix sign / polar factor (all singular values set to 1), via 12 bfloat16 Newton–Schulz iterations |
| $`Q_t / \lVert Q_t \rVert_F`$ | Matrix sign scaled to unit Frobenius norm before the outer $`P`$, so the final step size is set by $`P`$ |
| $`\eta_t`$ | Learning rate; 0.05 is the decoupled weight decay |

The full rule with every symbol is also in the [archive README for this experiment](../covariance-muon-archive/covariance-cadence/README.md).

## Settings
- Start: step-975 ordinary-Muon checkpoint (seed 0), validation 3.6683349609375. Pilot 975 → 1250, then each arm resumed its own step-1250 state through 3250.
- Seed 0, one seed per arm.
- Hidden-matrix peak LR 0.0275, linear decay to 0 at 3250; weight decay 0.05.
- Refresh interval 15, 5 or 1; EMA 0.95 per refresh; damping 0.01 × mean eigenvalue; full-batch covariance on all 8 GPUs.
- 8 × H100 SXM, PyTorch 2.11.0+cu128.

## Results

| Run | Validation loss (update 1250) | Validation loss (update 3250) | Files |
|---|---:|---:|---|
| Refresh 15, seed 0 | 3.752529 | 3.320777 | [`pilot/covariance-15.console.log.gz`](pilot/covariance-15.console.log.gz), [`full/covariance-15.console.log.gz`](full/covariance-15.console.log.gz) |
| Refresh 5, seed 0 | 3.835299 | 3.367416 | [`pilot/covariance-5.console.log.gz`](pilot/covariance-5.console.log.gz), [`full/covariance-5.console.log.gz`](full/covariance-5.console.log.gz) |
| Refresh 1, seed 0 | 4.093565 | 3.460030 | [`pilot/covariance-1.console.log.gz`](pilot/covariance-1.console.log.gz), [`full/covariance-1.console.log.gz`](full/covariance-1.console.log.gz) |
| Refresh 25, historical reference | — | 3.306494 | — |
| Ordinary Muon, historical reference | — | 3.27748 | — |

Full analysis: [archive RESULTS.md](../covariance-muon-archive/covariance-cadence/RESULTS.md).

## Files

| File | What it is |
|---|---|
| [`full-comparison.pdf`](full-comparison.pdf), [`pilot-comparison.pdf`](pilot-comparison.pdf) | Loss and weight-movement comparison (full run, pilot) |
| [`covariance-diagnostics.pdf`](covariance-diagnostics.pdf) | Covariance conditioning and feature diagnostics |
| [`covariance-spectra.pdf`](covariance-spectra.pdf), [`covariance-spectra-normalized.pdf`](covariance-spectra-normalized.pdf) | Covariance eigenvalue spectra (absolute and shape-normalised) |
| [`experiment-plan.md`](experiment-plan.md) | Original audit and experiment plan |
| `pilot/*.console.log.gz`, `full/*.console.log.gz` | Compressed console logs for each arm |
| [`../covariance-muon-archive/covariance-cadence/`](../covariance-muon-archive/covariance-cadence/) | Trainers, per-step data, PNG figures and audit records |

## Original notes

**Complete:** the three requested runs (15, 5 and 1) reached update 3250 from the audited ordinary-Muon step-975 fork, continuing their intermediate step-1250 states. No baseline or interval-25 rerun was performed.

[RESULTS.md](LOCAL_HOME/Documents/Codex/2026-11-28/referenced-chatgpt-conversation-this-is-an/outputs/covariance-cadence/RESULTS.md) contains the comparison, plots, provenance, limitations and proposed follow-ups.

[completion-verification.json](LOCAL_HOME/Documents/Codex/2026-11-28/referenced-chatgpt-conversation-this-is-an/outputs/covariance-cadence/completion-verification.json) records the final checks. [execution.json](LOCAL_HOME/Documents/Codex/2026-11-28/referenced-chatgpt-conversation-this-is-an/outputs/covariance-cadence/execution.json) records resource status and the approved budget.

Raw results and the verified 1250/3250 checkpoints are in `pilot/` and `full/`. The original training code, isolated continuation trainer, launchers, tests and checkpoint audit are preserved beside this file.

Note: the three `LOCAL_HOME/...` links above point to the original machine and do not resolve in this repository. The RESULTS.md and completion-verification.json copies are in [`../covariance-muon-archive/covariance-cadence/`](../covariance-muon-archive/covariance-cadence/); execution.json is not in the repository. Trainers, tests and checkpoint audit are also there, not beside this file.
