# Frobenius-normalized covariance-aware Muon from initialization

**What this run changes:** uses the [normalized covariance-aware Muon](../covariance-muon-normalized/README.md) update for all 3,250 updates, starting from the baseline's random initialization with fresh momentum and AdamW state, instead of switching from Muon at update 975. Baseline: the existing ordinary Muon run (peak LR 0.0275, seed 0; 3.277479 at update 3,250).

## Update rule

For each hidden weight matrix $`W \in \mathbb{R}^{m \times n}`$ (gradient $`G_t`$, update $`t \ge 1`$):

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\, G_t, \qquad M_0 = 0 \\
D_t &= (1-\mu)\, G_t + \mu M_t \\
f &= \max\!\Big( 10^{-6} \cdot \tfrac{1}{N} \textstyle\sum_{i} \lVert W x_i \rVert^2,\ 10^{-12} \Big) \\
\hat\Sigma_k &= \frac{1}{N} \sum_{i=1}^{N} \frac{x_i x_i^\top}{\max(\lVert W x_i \rVert^2,\ f)} \qquad \text{(refresh updates } t = 1, 26, 51, \ldots, 3226) \\
S_k &= \begin{cases} \hat\Sigma_1 & k = 1 \\ 0.95\, S_{k-1} + 0.05\, \hat\Sigma_k & k > 1 \end{cases} \\
\lambda_k &= \max\!\left( 0.01\, \frac{\operatorname{tr}(S_k)}{n},\ 10^{-12} \right) \\
P_k &= V \operatorname{diag}\!\big( \max(s_j, 0) + \lambda_k \big)^{-1/2} V^\top, \qquad S_k = V \operatorname{diag}(s)\, V^\top \\
O_t &= \operatorname{msign}(D_t P_k) \\
Q_t &= \frac{O_t}{\max(\lVert O_t \rVert_F,\ 10^{-30})}\, P_k \\
W_t &= (1 - 0.05\, \eta_t)\, W_{t-1} - \eta_t\, Q_t
\end{aligned}
```

Source: `train.py:L79-L98` (weighted covariance), `train.py:L240-L259` (inverse root and normalized update), `train.py:L278-L293` (EMA, refresh, weight decay and step), `train.py:L499` and `train.py:L528-L531` (refresh cadence, LR schedule). `run/source.py` is byte-identical to `train.py`.

| Symbol | Meaning |
|---|---|
| $`W`$ | one of the 72 hidden weight matrices ($`m`$ outputs × $`n`$ inputs) |
| $`G_t`$, $`M_t`$, $`D_t`$ | gradient, momentum buffer (starts at zero), Nesterov look-ahead direction |
| $`\mu`$ | momentum coefficient, 0.95 |
| $`x_i`$, $`N`$ | input to $`W`$ for token $`i`$ (bias excluded); every token of the batch on all 8 GPUs (no sampling) |
| $`f`$ | floor on the squared output norm; it is active at the start because the projection matrices are initialized to zero, so $`W x = 0`$ |
| $`\hat\Sigma_k`$, $`S_k`$ | fresh and smoothed (95% old / 5% new) weighted covariance |
| $`\lambda_k`$ | damping, 1% of the mean eigenvalue |
| $`P_k`$ | $`(S_k + \lambda_k I)^{-1/2}`$, held fixed between refreshes |
| $`\operatorname{msign}`$ | approximate polar factor (12 bfloat16 Newton–Schulz iterations) |
| $`O_t`$ | whitened polar factor, made unit-size before the outer $`P_k`$ |
| $`\eta_t`$ | $`0.0275 \cdot \min\!\big(1,\ (1 - s/3250)/0.7\big)`$ at zero-based step $`s`$ (flat to update 975, then linear to 0) |

## Settings
- Seed 0; baseline initializer (all 173 initial tensors bit-identical to the Muon baseline; [initialization test](initialization-test.json)); 3,250 updates; no loss-gap early stopping.
- Peak matrix LR 0.0275, flat for 30% then linear cooldown; matrix weight decay 0.05 (decoupled); no shape multiplier.
- Covariance: all tokens, refresh every 25 updates from update 1 (130 refreshes), EMA 0.95, relative damping 0.01, floor $`10^{-6}`$ / $`10^{-12}`$.
- Auxiliary AdamW unchanged from the baseline (0.7 / 0.004 / 0.015, betas (0.8, 0.95), eps 1e-10, decay 0.001).
- 8× H100 SXM (Runpod), PyTorch 2.11.0+cu128, Python 3.12; 524,288 tokens/update; validation 10,485,760 tokens.

## Results

| Run | Validation loss (update 3,250, seed 0) | Files |
|---|---|---|
| Normalized covariance Muon from step 0 | 3.578259 (Muon 3.277479; +0.301) | [result](run/result.json) · [metrics](run/metrics.jsonl.gz) · [validation](validation.csv) · [config](run/config.json) · [log](console.log.gz) |

## Files
- Trainer: [train.py](train.py) (= [run/source.py](run/source.py))
- Notes: [experiment.md](experiment.md), [report.md](report.md), [relative-update-analysis/analysis.md](relative-update-analysis/analysis.md)
- Plots: [results.png](results.png), [side-by-side-metrics.png](side-by-side-metrics.png), [relative-update-analysis/relative-updates.png](relative-update-analysis/relative-updates.png), [relative-update-analysis/initialization-metric.png](relative-update-analysis/initialization-metric.png)
- Data: [summary.json](summary.json), [side-by-side-validation.csv](side-by-side-validation.csv), [norms.csv](norms.csv), [matrix-measurements.csv.gz](matrix-measurements.csv.gz), [run/geometry.jsonl.gz](run/geometry.jsonl.gz), [final-geometry-summary.json](final-geometry-summary.json)
- Checks: [source-audit.json](source-audit.json), [cpu-tests.json](cpu-tests.json), [checkpoint-verification.json](checkpoint-verification.json), [expected-manifest.json](expected-manifest.json); failed startup [startup-check-failed.log.gz](startup-check-failed.log.gz)
- Baseline log: [baseline-seed0-lr0.0275.log.gz](baseline-seed0-lr0.0275.log.gz)
