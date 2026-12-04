# Step-zero whitened MuonH: refresh every 5, 15 or 25 updates (plus a partial Muon arm)

**What this run changes:** starting from random initialization (seed 0), MuonH's update direction is "whitened" by the inverse square root of each matrix's input covariance, refreshed every 5, 15 or 25 updates. The baseline is unwhitened MuonH with the same 3,125-update PR #351 learning-rate schedule (historical reference); a same-initialization ordinary Muon arm was also started but only reached update 1,500.

## Update rule

### Whitened MuonH arms (`whitened-5`, `whitened-15`, `whitened-25`)

For each hidden weight matrix $`W \in \mathbb{R}^{m \times n}`$ (gradient $`G_t`$, update $`t`$, refresh interval $`K`$):

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\, G_t \\
D_t &= (1-\mu)\, G_t + \mu M_t \\
\hat\Sigma_k &= \frac{1}{N} \sum_{i=1}^{N} x_i x_i^\top \qquad \text{(only on refresh updates } t = 1,\ 1+K,\ 1+2K,\ \ldots) \\
S_k &= \begin{cases} \hat\Sigma_1 & k = 1 \\ 0.95\, S_{k-1} + 0.05\, \hat\Sigma_k & k > 1 \end{cases} \\
\lambda_k &= \max\!\left( 0.01\, \frac{\operatorname{tr}(S_k)}{n},\ 10^{-12} \right) \\
P_k &= V \operatorname{diag}\!\big( \max(s_j, 0) + \lambda_k \big)^{-1/2} V^\top, \qquad S_k = V \operatorname{diag}(s)\, V^\top \\
O_t &= \operatorname{msign}(D_t P_k) \\
U_t &= \frac{O_t}{\lVert O_t \rVert_F}\, P_k \\
W' &= W_{t-1} - \eta_t\, r\, \frac{U_t}{\lVert U_t \rVert_F} \\
W_t &= r\, \frac{W'}{\lVert W' \rVert_F}
\end{aligned}
```

Source: `source/train.py:L79-L96` (covariance collection), `source/train.py:L238-L257` (inverse root and whitened direction), `run/train_pair25.py:L170-L219` (sampling, EMA, Hyperball step and projection). `run/train_pair.py` (5 and 15) has the same lines.

### Muon arm (`muon`, partial)

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\, G_t \\
D_t &= (1-\mu)\, G_t + \mu M_t \\
Q_t &= \sqrt{\max(1,\ m/n)}\ \operatorname{msign}(D_t) \\
W_t &= (1 - 0.05\, \eta_t)\, W_{t-1} - \eta_t\, Q_t
\end{aligned}
```

Source: `source/train.py:L231-L236`, `run/train_muon_executed.py:L225-L227`

| Symbol | Meaning |
|---|---|
| $`W`$ | one hidden weight matrix ($`m`$ outputs × $`n`$ inputs); there are 72 (6 per block × 12 blocks) |
| $`G_t`$ | gradient of the training loss for $`W`$ at update $`t`$ |
| $`M_t`$ | momentum buffer: a running average of recent gradients |
| $`\mu`$ | momentum coefficient, 0.95 |
| $`D_t`$ | Nesterov "look-ahead" direction mixing the fresh gradient and the momentum |
| $`x_i`$ | the input vector the matrix sees for token $`i`$ (bias not included) |
| $`N`$ | number of sampled tokens: 65,536 (⅛ of the batch) |
| $`\hat\Sigma_k`$ | fresh input covariance (average of $`x x^\top`$) at refresh $`k`$ |
| $`S_k`$ | smoothed covariance: 95% old, 5% new per refresh |
| $`\lambda_k`$ | damping: 1% of the average eigenvalue, so the inverse never blows up |
| $`P_k`$ | the "whitening" matrix $`(S_k + \lambda_k I)^{-1/2}`$, held fixed between refreshes |
| $`\operatorname{msign}`$ | approximate matrix sign / polar factor (12 bfloat16 Newton–Schulz iterations): keeps the directions, sets all singular values to ≈1 |
| $`U_t`$ | whitened direction (the $`O_t`$ normalization cancels because $`U_t`$ is renormalized next) |
| $`r`$ | fixed radius: the matrix's Frobenius norm at initialization |
| $`\eta_t`$ | matrix learning rate at update $`t`$ |
| $`Q_t`$ | ordinary Muon step, with the rectangular-shape multiplier |

## Settings
- Start: random initialization, seed 0; all arms share the same initial weights and first batches (checked by hash).
- Updates: 3,125. Matrix learning rate (zero-based step $`s`$, `run/train_pair25.py:L20-L27`): warm up $`0.030\,(s+1)/100`$ for $`s<100`$; hold 0.030 to $`s=200`$; power decay $`0.030 - 0.024\,((s-200)/1550)^{0.6}`$ to $`s=1750`$; then linear $`0.006\,(1-(s-1750)/1375)`$ (PR #351 schedule).
- Whitened arms: no matrix weight decay (Hyperball radius projection instead). Muon arm: decoupled weight decay 0.05 × LR, no radius projection.
- Covariance: each GPU draws 16 of its 128 sequences (all 1,024 tokens), seed $`91237 + 4\,s + \text{rank}`$; refresh every 5, 15 or 25 updates (625, 209, 125 refreshes); EMA 0.95 per refresh; relative damping 0.01.
- Auxiliary AdamW: LR 0.7 (embedding) / 0.004 (head) / 0.015 (1-D), betas (0.8, 0.95), eps 1e-10, weight decay 0.001; flat for the first 30%, then linear decay.
- Batch 524,288 tokens/update, context 1,024, validation 10,485,760 tokens; evaluated at 0, 1, 5, 10 and every 25 updates.
- Hardware: 4 GPUs (`world: 4` in the configs); GPU model not recorded in the config files.
- Stop rules: nonfinite loss, a validation rise ≥ 0.20 above the best, or > 0.40 above Muon.

## Results

| Run | Validation loss (update 3,125, seed 0) | Files |
|---|---|---|
| whitened-25 | 3.289172 | [result](run/whitened-25/result.json) · [validation](run/whitened-25/validation.jsonl.gz) · [config](run/whitened-25/config.json) · [log](run/whitened-25.log.gz) |
| whitened-15 | 3.290754 | [result](run/whitened-15/result.json) · [validation](run/whitened-15/validation.jsonl.gz) · [config](run/whitened-15/config.json) · [log](run/whitened-15.log.gz) |
| whitened-5 | 3.298554 | [result](run/whitened-5/result.json) · [validation](run/whitened-5/validation.jsonl.gz) · [config](run/whitened-5/config.json) · [log](run/whitened-5.log.gz) |
| muon (partial) | 3.496017 at update 1,500; no result file, process was terminated (signal 15) | [validation](run/muon/validation.jsonl.gz) · [config](run/muon/config.json) · [log](run/muon.log.gz) |

Historical references stored with the runs: ordinary Muon at update 3,125 = 3.2876 ([historical-muon.json](source/historical-muon.json)); unwhitened MuonH (historical) = 3.27859 at update 3,125 ([CSV](whitened-15-vs-muon-and-muonh.csv)).

## Files
- Trainers: [source/train.py](source/train.py) (model + optimizer helpers), [run/train_pair.py](run/train_pair.py) (refresh 5/15), [run/train_pair25.py](run/train_pair25.py) (refresh 25), [run/train_muon_executed.py](run/train_muon_executed.py) (Muon arm), [source/diagnostics.py](source/diagnostics.py)
- Data/parent records: [run/dataset.json](run/dataset.json), [source/parent-config.json](source/parent-config.json)
- Plots and tables: [validation.png](validation.png) / [validation.csv](validation.csv), [refresh-25-comparison.png](refresh-25-comparison.png) / [csv](refresh-25-comparison.csv), [whitened-15-vs-muon-and-muonh.png](whitened-15-vs-muon-and-muonh.png) / [csv](whitened-15-vs-muon-and-muonh.csv), [whitened-5-vs-15-validation.png](whitened-5-vs-15-validation.png), [whitened-15-loss.png](whitened-15-loss.png)
- Weighted-covariance counterpart of the refresh-25 arm: [../weighted-step0-refresh25/](../weighted-step0-refresh25/RUN_SETTINGS.md)
