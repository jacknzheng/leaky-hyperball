# Soft angular update (input-covariance preconditioned momentum, no msign)

**What this run changes:** starting from the ordinary-Muon seed-0 checkpoint at update 975, the hidden matrices stop using Muon. Each matrix instead steps along its momentum multiplied by the inverse of a damped, output-normalized input covariance, with no orthogonalization (msign) and no step normalization. One global step size was calibrated once so the first step turned features by the same angle as Muon would have. The run diverged and was stopped by the user at update 2225.

## Update rule

For each hidden weight matrix $`W_t \in \mathbb{R}^{m \times n}`$ (maps an input $`x \in \mathbb{R}^n`$ to $`W_t x`$), summed-over-tokens gradient $`G_t`$, step $`t`$ (update number $`t+1`$), for updates 976–2225:

```math
\begin{aligned}
B_t &= 0.95\, B_{t-1} + 0.05\, G_t \\
M_t &= \big(0.05\, G_t + 0.95\, B_t\big) / 524288 \\
S_t &= \operatorname{mean}_{x \in \text{batch}} \frac{x x^\top}{\max\left(\lVert W_t x \rVert^2,\ f_t\right)} \\
\tilde{\Sigma} &\leftarrow 0.95\, \tilde{\Sigma} + 0.05\, S_t \quad \text{(only at refresh updates 976, 1001, 1026, ...; first refresh sets } \tilde{\Sigma} = S_t) \\
P &= \big(\tilde{\Sigma} + \epsilon I\big)^{-1} \\
\gamma_t &= 0.0275 \cdot \min\left(1,\ \frac{1 - t/3250}{0.7}\right) \\
\lambda_t &= \lambda_{\text{base}} \cdot \gamma_t / 0.0275 \\
W_{t+1} &= (1 - 0.05\,\gamma_t)\, W_t - \lambda_t\, M_t P
\end{aligned}
```

with floor $`f_t = \max(10^{-12},\ 10^{-6} \cdot \operatorname{mean}_x \lVert W_t x \rVert^2)`$ and damping $`\epsilon = \max(10^{-12},\ 0.01 \cdot \operatorname{tr}(\tilde{\Sigma}) / n)`$. Negative round-off eigenvalues of $`\tilde{\Sigma}`$ are clipped to 0 before adding $`\epsilon`$. $`P`$ is held fixed between refreshes.

Source: `train.py:L79-L98` (covariance $`S_t`$ and floor), `train.py:L237-L242` (damped inverse), `train.py:L274-L289` (covariance EMA, momentum, direction), `train.py:L299-L350` (one-time calibration of $`\lambda_{\text{base}}`$), `train.py:L360-L365` (weight step), `train.py:L548` (refresh cadence), `train.py:L580-L583` (LR schedule). `run/source.py` is byte-identical to `train.py`.

| Symbol | Meaning |
|---|---|
| $`W_t`$ | One hidden weight matrix (72 in total) |
| $`G_t`$ | Gradient of the loss summed over the 524,288 tokens of the batch |
| $`B_t`$ | Momentum buffer (kept in summed-gradient units, as in the parent checkpoint) |
| $`M_t`$ | Nesterov momentum blend, divided by the token count (mean-token-loss units) |
| $`x`$ | One token's input vector to this matrix |
| $`S_t`$ | Input covariance where each token is down-weighted by how large its output $`W x`$ is |
| $`\tilde{\Sigma}`$ | Running average of $`S_t`$, updated every 25 updates |
| $`P`$ | Damped inverse of $`\tilde{\Sigma}`$: it amplifies input directions that are rarely seen |
| $`\gamma_t`$ | Scheduled Muon learning rate, now only used for weight decay and to cool down $`\lambda_t`$ |
| $`\lambda_t`$ | Step size. $`\lambda_{\text{base}} = 0.13949`$ was solved once at update 976 so the RMS feature angle matched Muon's (0.010217 rad) |
| $`\epsilon`$ | Damping: 1% of the average eigenvalue of $`\tilde{\Sigma}`$ |

## Settings

- Continuation from the ordinary-Muon seed-0 checkpoint at update 975 (peak LR 0.0275); planned to stop at update 3250.
- 524,288 tokens per update, 10,485,760 validation tokens; 12 blocks, width 768.
- Auxiliary AdamW unchanged: LR 0.7 / 0.004 / 0.015, betas (0.8, 0.95), eps 1e-10, decay 0.001, same cooldown.
- Covariance from all 524,288 batch tokens, EMA 0.95 per refresh, refresh every 25 updates.
- Hardware: 8 × H100 (RunPod), PyTorch 2.11.0 / CUDA 12.8.

## Results

The run was **stopped by the user** after update 2225; it never finished. Loss jumped from ~3.7 to 18.8 within five updates of the switch and never recovered.

| Run | Validation loss (update 2,125, last measured) | Historical Muon, same update | Files |
|---|---:|---:|---|
| Soft angular, seed 0 | 6.39329 | 3.44164 | [validation.csv](validation.csv) · [summary.json](summary.json) |

Full table and diagnosis: [results.md](results.md), [comparison/diagnosis.md](comparison/diagnosis.md).

## Files

- [experiment.md](experiment.md): design, pre-registered settings and interpretation.
- [results.md](results.md): what happened and why the run was stopped.
- [train.py](train.py): trainer that was run.
- [validation.csv](validation.csv), [summary.json](summary.json): validation losses.
- `matrix-metrics.csv.gz`: per-matrix geometry at every refresh.
- [loss.png](loss.png), [geometry.png](geometry.png): figures.
- [comparison/](comparison/diagnosis.md): comparison against ordinary Muon (plots, aggregate metrics, evidence).
- `run/`: raw logs (`metrics.jsonl.gz`, `geometry.jsonl.gz`, `console.log.gz`, `gpu.csv`), [calibration.json](run/calibration.json), [config.json](run/config.json), `source.py`.
- `baseline.log.gz`: historical ordinary-Muon log used for comparison.
- [parent-config.json](parent-config.json), [dataset.json](dataset.json), [cpu-tests.json](cpu-tests.json), [log-verification.json](log-verification.json): provenance and checks.
