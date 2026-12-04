# Step-zero weighted-covariance MuonH, refresh every 25 updates

**What this run changes:** identical to the unweighted `whitened-25` run in [../step0-pair](../step0-pair/README.md) (same seed, initialization, batches and covariance samples), except each sampled token's contribution to the input covariance is divided by its squared output norm $`\max(\lVert W x \rVert^2, f)`$.

## Update rule

For each hidden weight matrix $`W \in \mathbb{R}^{m \times n}`$ (gradient $`G_t`$, update $`t`$):

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\, G_t \\
D_t &= (1-\mu)\, G_t + \mu M_t \\
f &= \max\!\Big( 10^{-6} \cdot \tfrac{1}{N} \textstyle\sum_{i} \lVert W x_i \rVert^2,\ 10^{-12} \Big) \\
\hat\Sigma_k &= \frac{1}{N} \sum_{i=1}^{N} \frac{x_i x_i^\top}{\max(\lVert W x_i \rVert^2,\ f)} \qquad \text{(refresh updates } t = 1, 26, 51, \ldots, 3101) \\
S_k &= \begin{cases} \hat\Sigma_1 & k = 1 \\ 0.95\, S_{k-1} + 0.05\, \hat\Sigma_k & k > 1 \end{cases} \\
\lambda_k &= \max\!\left( 0.01\, \frac{\operatorname{tr}(S_k)}{n},\ 10^{-12} \right) \\
P_k &= V \operatorname{diag}\!\big( \max(s_j, 0) + \lambda_k \big)^{-1/2} V^\top, \qquad S_k = V \operatorname{diag}(s)\, V^\top \\
U_t &= \frac{\operatorname{msign}(D_t P_k)}{\lVert \operatorname{msign}(D_t P_k) \rVert_F}\, P_k \\
W' &= W_{t-1} - \eta_t\, r\, \frac{U_t}{\lVert U_t \rVert_F} \\
W_t &= r\, \frac{W'}{\lVert W' \rVert_F}
\end{aligned}
```

Source: `train.py:L79-L97` (weighted covariance), `train.py:L239-L258` (inverse root and whitened direction), `train_pair25.py:L170-L219` (sampling, EMA, Hyperball step and projection)

| Symbol | Meaning |
|---|---|
| $`W`$ | one of the 72 hidden weight matrices ($`m`$ outputs × $`n`$ inputs), as it is when the covariance is sampled |
| $`G_t`$, $`M_t`$, $`D_t`$ | gradient, momentum buffer, and Nesterov look-ahead direction |
| $`\mu`$ | momentum coefficient, 0.95 |
| $`x_i`$ | input to $`W`$ for sampled token $`i`$ (bias excluded) |
| $`\lVert W x_i \rVert^2`$ | how "loud" that token's output is; dividing by it makes the metric measure *relative* output change |
| $`f`$ | floor so near-silent tokens cannot dominate; the mean is over all sampled tokens on all 4 GPUs |
| $`N`$ | 65,536 sampled tokens per refresh (⅛ of the batch) |
| $`\hat\Sigma_k`$, $`S_k`$ | fresh and smoothed (95% old / 5% new) weighted covariance |
| $`\lambda_k`$ | damping, 1% of the mean eigenvalue |
| $`P_k`$ | whitening matrix $`(S_k + \lambda_k I)^{-1/2}`$, held between refreshes |
| $`\operatorname{msign}`$ | approximate polar factor (12 bfloat16 Newton–Schulz iterations) |
| $`r`$ | fixed radius: the matrix's Frobenius norm at initialization |
| $`\eta_t`$ | matrix learning rate (PR #351 schedule, peak 0.030) |

## Settings
- Seed 0, random initialization, 3,125 updates; identical initial weights, first batches and all 125 covariance samples to `whitened-25` ([verification](verification.json)).
- Matrix LR: warm up 0.0003→0.030 over 100 updates, hold to 200, power-0.6 decay to 0.006 at 1,750, linear to 0 at 3,125 (`train_pair25.py:L20-L27`). No matrix weight decay.
- Covariance: 16 of 128 sequences per GPU, seed $`91237 + 4\,s + \text{rank}`$; refresh every 25 updates (125 refreshes); EMA 0.95; damping 0.01.
- Auxiliary AdamW 0.7 / 0.004 / 0.015, betas (0.8, 0.95), eps 1e-10, decay 0.001, flat 30% then linear decay.
- 4 GPUs (H100 per [RUN_SETTINGS.md](RUN_SETTINGS.md)), 524,288 tokens/update, validation 10,485,760 tokens.
- Full settings and PR provenance: [RUN_SETTINGS.md](RUN_SETTINGS.md).

## Results

| Run | Validation loss (update 3,125, seed 0) | Files |
|---|---|---|
| weighted-25 (this run) | 3.288687 | [result](weighted25/result.json) · [validation](weighted25/validation.jsonl.gz) · [config](weighted25/config.json) |
| whitened-25 (unweighted pair) | 3.289172 | [validation](../step0-pair/run/whitened-25/validation.jsonl.gz) · [config](../step0-pair/run/whitened-25/config.json) |

Weighted finished 0.000485 lower on one seed. [Paired evaluations](validation-comparison.csv) · [plot](validation-comparison.png)

## Files
- Trainer: [train.py](train.py), [train_pair25.py](train_pair25.py), [diagnostics.py](diagnostics.py), [stage_data.py](stage_data.py)
- Records: [RUN_SETTINGS.md](RUN_SETTINGS.md), [verification.json](verification.json), [parent-config.json](parent-config.json), [historical-muon.json](historical-muon.json)
- Plot: [validation-comparison.png](validation-comparison.png)
