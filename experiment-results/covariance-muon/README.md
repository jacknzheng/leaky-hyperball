# Covariance-aware Muon continuation (unnormalized, from update 975)

**What this run changes:** resumes the seed-0 ordinary-Muon run at update 975 and replaces Muon's step $`\operatorname{msign}(D)`$ with $`\operatorname{msign}(D P)\,P`$, where $`P`$ is the inverse square root of an output-norm-weighted input covariance, with no rescaling of the step size. Baseline: the existing ordinary Muon run (peak LR 0.0275, seed 0), compared at update 1,250.

## Update rule

For each hidden weight matrix $`W \in \mathbb{R}^{m \times n}`$ (gradient $`G_t`$, update $`t > 975`$):

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\, G_t \\
D_t &= (1-\mu)\, G_t + \mu M_t \\
f &= \max\!\Big( 10^{-6} \cdot \tfrac{1}{N} \textstyle\sum_{i} \lVert W x_i \rVert^2,\ 10^{-12} \Big) \\
\hat\Sigma_k &= \frac{1}{N} \sum_{i=1}^{N} \frac{x_i x_i^\top}{\max(\lVert W x_i \rVert^2,\ f)} \qquad \text{(refresh updates } t = 976, 1001, \ldots, 1226) \\
S_k &= \begin{cases} \hat\Sigma_1 & k = 1 \\ 0.95\, S_{k-1} + 0.05\, \hat\Sigma_k & k > 1 \end{cases} \\
\lambda_k &= \max\!\left( 0.01\, \frac{\operatorname{tr}(S_k)}{n},\ 10^{-12} \right) \\
P_k &= V \operatorname{diag}\!\big( \max(s_j, 0) + \lambda_k \big)^{-1/2} V^\top, \qquad S_k = V \operatorname{diag}(s)\, V^\top \\
Q_t &= \sqrt{\max(1,\ m/n)}\ \operatorname{msign}(D_t P_k)\, P_k \\
W_t &= (1 - 0.05\, \eta_t)\, W_{t-1} - \eta_t\, Q_t
\end{aligned}
```

Source: `train.py:L79-L98` (weighted covariance), `train.py:L237-L253` (inverse root and update), `train.py:L271-L287` (EMA, refresh, weight decay and step), `train.py:L460` and `train.py:L489-L492` (refresh cadence, LR schedule). The executed `pilot/source.py` has the same code (identical up to L435; it differs only in checkpoint saving, so later line numbers shift by 7).

| Symbol | Meaning |
|---|---|
| $`W`$ | one of the 72 hidden weight matrices ($`m`$ outputs × $`n`$ inputs) |
| $`G_t`$, $`M_t`$, $`D_t`$ | gradient, momentum buffer (restored from the Muon checkpoint), Nesterov look-ahead direction |
| $`\mu`$ | momentum coefficient, 0.95 |
| $`x_i`$, $`N`$ | input to $`W`$ for token $`i`$ (bias excluded); every token of the batch on all 8 GPUs is used (no sampling) |
| $`f`$ | floor on the squared output norm (global mean over all GPUs) |
| $`\hat\Sigma_k`$, $`S_k`$ | fresh and smoothed (95% old / 5% new) weighted covariance |
| $`\lambda_k`$ | damping, 1% of the mean eigenvalue |
| $`P_k`$ | $`(S_k + \lambda_k I)^{-1/2}`$, held fixed between refreshes |
| $`\operatorname{msign}`$ | approximate polar factor (12 bfloat16 Newton–Schulz iterations) |
| $`Q_t`$ | update; the outer $`P_k`$ is *not* normalized away, so its size is set by the covariance scale |
| $`\eta_t`$ | $`0.0275 \cdot \min\!\big(1,\ (1 - s/3250)/0.7\big)`$ at zero-based step $`s`$ |

## Settings
- Seed 0; resume the update-975 checkpoint of ordinary Muon (decay 0.05) with model, AdamW, per-rank momentum and RNG restored; run updates 976–1,250 (pilot).
- Peak matrix LR 0.0275, flat to 30% of 3,250 then linear cooldown; matrix weight decay 0.05 (decoupled).
- Covariance: all tokens, refresh every 25 updates (11 refreshes), EMA 0.95, relative damping 0.01, floor $`10^{-6}`$ / $`10^{-12}`$; computed in a separate no-grad eager forward pass.
- Auxiliary AdamW 0.7 / 0.004 / 0.015, betas (0.8, 0.95), eps 1e-10, decay 0.001.
- 8× NVIDIA H100 80GB HBM3, PyTorch 2.11.0+cu128; 524,288 tokens/update; validation 10,485,760 tokens.
- Stop rule: abort if more than 0.004 worse than the Muon baseline at update 1,250.

## Results

| Run | Validation loss (update 1,250, seed 0) | Files |
|---|---|---|
| Covariance-aware Muon (pilot) | 4.744312 (Muon baseline 3.59924; +1.145) | [summary](summary.json) · [validation](validation.csv) · [metrics](pilot/metrics.jsonl.gz) · [config](pilot/config.json) · [log](pilot/console.log.gz) |

Stopped for `validation_gap_gt_0.004`. The first update moved the median matrix's outputs by about 75% of their size; see [report.md](report.md). No complete final checkpoint was written (save failure after validation).

## Files
- Trainer: [train.py](train.py) (save-fixed); executed [pilot/source.py](pilot/source.py)
- Notes: [experiment.md](experiment.md), [report.md](report.md)
- Data: [matrix-measurements.csv](matrix-measurements.csv), [pilot/geometry.jsonl.gz](pilot/geometry.jsonl.gz), [cpu-tests.json](cpu-tests.json), [checkpoint-save-test.json](checkpoint-save-test.json)
- Baseline log: [baseline-seed0-lr0.0275.log.gz](baseline-seed0-lr0.0275.log.gz); failed first attempt: [attempt1-oom/console.log.gz](attempt1-oom/console.log.gz)
- Plot: [pilot-results.png](pilot-results.png)
