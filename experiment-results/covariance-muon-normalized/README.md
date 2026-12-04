# Frobenius-normalized covariance-aware Muon continuation (from update 975)

**What this run changes:** same as [covariance-muon](../covariance-muon/README.md) (resume seed-0 ordinary Muon at update 975, whiten with an output-norm-weighted input covariance), except the polar factor is divided by its Frobenius norm before the outer $`P`$ and the rectangular shape multiplier is dropped. Baseline: the existing ordinary Muon run (peak LR 0.0275, seed 0; 3.277479 at update 3,250).

## Update rule

For each hidden weight matrix $`W \in \mathbb{R}^{m \times n}`$ (gradient $`G_t`$, update $`t > 975`$):

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\, G_t \\
D_t &= (1-\mu)\, G_t + \mu M_t \\
f &= \max\!\Big( 10^{-6} \cdot \tfrac{1}{N} \textstyle\sum_{i} \lVert W x_i \rVert^2,\ 10^{-12} \Big) \\
\hat\Sigma_k &= \frac{1}{N} \sum_{i=1}^{N} \frac{x_i x_i^\top}{\max(\lVert W x_i \rVert^2,\ f)} \qquad \text{(refresh updates } t = 976, 1001, 1026, \ldots) \\
S_k &= \begin{cases} \hat\Sigma_1 & k = 1 \\ 0.95\, S_{k-1} + 0.05\, \hat\Sigma_k & k > 1 \end{cases} \\
\lambda_k &= \max\!\left( 0.01\, \frac{\operatorname{tr}(S_k)}{n},\ 10^{-12} \right) \\
P_k &= V \operatorname{diag}\!\big( \max(s_j, 0) + \lambda_k \big)^{-1/2} V^\top, \qquad S_k = V \operatorname{diag}(s)\, V^\top \\
O_t &= \operatorname{msign}(D_t P_k) \\
Q_t &= \frac{O_t}{\max(\lVert O_t \rVert_F,\ 10^{-30})}\, P_k \\
W_t &= (1 - 0.05\, \eta_t)\, W_{t-1} - \eta_t\, Q_t
\end{aligned}
```

Source: `train.py:L79-L98` (weighted covariance), `train.py:L237-L256` (inverse root and normalized update), `train.py:L275-L290` (EMA, refresh, weight decay and step), `train.py:L464` and `train.py:L493-L496` (refresh cadence, LR schedule). The update code in `continuation/train.py:L240-L293` is the same.

| Symbol | Meaning |
|---|---|
| $`W`$ | one of the 72 hidden weight matrices ($`m`$ outputs × $`n`$ inputs) |
| $`G_t`$, $`M_t`$, $`D_t`$ | gradient, momentum buffer (restored from the Muon checkpoint), Nesterov look-ahead direction |
| $`\mu`$ | momentum coefficient, 0.95 |
| $`x_i`$, $`N`$ | input to $`W`$ for token $`i`$ (bias excluded); every token of the batch on all 8 GPUs (no sampling) |
| $`f`$ | floor on the squared output norm (global mean over all GPUs) |
| $`\hat\Sigma_k`$, $`S_k`$ | fresh and smoothed (95% old / 5% new) weighted covariance |
| $`\lambda_k`$ | damping, 1% of the mean eigenvalue |
| $`P_k`$ | $`(S_k + \lambda_k I)^{-1/2}`$, held fixed between refreshes |
| $`\operatorname{msign}`$ | approximate polar factor (12 bfloat16 Newton–Schulz iterations) |
| $`O_t`$ | whitened polar factor; dividing by $`\lVert O_t \rVert_F`$ makes it unit-size before the outer $`P_k`$ |
| $`\eta_t`$ | $`0.0275 \cdot \min\!\big(1,\ (1 - s/3250)/0.7\big)`$ at zero-based step $`s`$ |

## Settings
- Seed 0; resume the same update-975 ordinary-Muon checkpoint as [covariance-muon](../covariance-muon/README.md) (model, AdamW, momentum, RNG, data position).
- Two stages: **pilot** updates 976–1,250 with `train.py` (stop if > 0.004 worse than Muon at 1,250, which triggered); then **full** continuation 1,251–3,250 from the pilot's verified update-1,250 checkpoint with [continuation/train.py](continuation/train.py), early stopping disabled.
- Peak matrix LR 0.0275, flat to 30% of 3,250 then linear cooldown; matrix weight decay 0.05 (decoupled); no shape multiplier.
- Covariance: all tokens, refresh every 25 updates, EMA 0.95, relative damping 0.01, floor $`10^{-6}`$ / $`10^{-12}`$.
- Auxiliary AdamW 0.7 / 0.004 / 0.015, betas (0.8, 0.95), eps 1e-10, decay 0.001.
- 8× NVIDIA H100 80GB HBM3, PyTorch 2.11.0+cu128; 524,288 tokens/update; validation 10,485,760 tokens.
- Note: [experiment.md](experiment.md) describes only the pilot; the full continuation to 3,250 is recorded in `full/` and `continuation/`. `continuation/train.py` differs from `train.py` only in an early return during the covariance-collection pass, validation every 25 updates after 2,925, periodic checkpoints and the `--no-early-stop` flag ([source audit](continuation/source-audit.json)).

## Results

| Run | Validation loss (seed 0) | Files |
|---|---|---|
| Pilot (976–1,250) | 3.738887 at update 1,250 (Muon 3.59924; +0.140) | [result](pilot/result.json) · [metrics](pilot/metrics.jsonl.gz) · [config](pilot/config.json) · [log](pilot/console.log.gz) |
| Full continuation (to 3,250) | 3.306494 at update 3,250 (Muon 3.277479; +0.029) | [metrics](full/metrics.jsonl.gz) · [geometry](full/geometry.jsonl.gz) · [checkpoint check](full/checkpoint-verification.json) |

## Files
- Trainers: [train.py](train.py) (pilot), executed [pilot/source.py](pilot/source.py), [continuation/train.py](continuation/train.py) (full run)
- Notes: [experiment.md](experiment.md), [continuation/source-audit.json](continuation/source-audit.json)
- Plots and tables: [plots/loss-weight-update-norms.png](plots/loss-weight-update-norms.png), [plots/loss.csv](plots/loss.csv), [plots/norms.csv](plots/norms.csv), [plots/summary.json](plots/summary.json)
- Baseline: [baseline-result.json](baseline-result.json), [baseline-seed0-lr0.0275.log.gz](baseline-seed0-lr0.0275.log.gz)
- Tests: [cpu-tests.json](cpu-tests.json), [checkpoint-save-test.json](checkpoint-save-test.json), [checkpoint-verification.json](checkpoint-verification.json); startup failure log [continuation/startup-oom.log.gz](continuation/startup-oom.log.gz)
