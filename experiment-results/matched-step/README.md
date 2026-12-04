# Matched-step whitened MuonH from the update-975 checkpoint (7 arms)

**What this run changes:** every arm resumes the same seed-0 ordinary-Muon checkpoint at update 975 (validation 3.66833) and replaces the matrix update with a covariance-whitened direction whose size is rescaled to match the output change of Muon's own step, then projected back to the matrix's update-975 norm. The baseline is the same rule with whitening switched off (damping $`10^6`$), i.e. "MuonH control"; arms vary the covariance weighting, damping, step-size multiplier and when whitening starts.

## Update rule

For each hidden weight matrix $`W \in \mathbb{R}^{m \times n}`$ (gradient $`G_t`$, update $`t > 975`$):

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\, G_t \\
D_t &= (1-\mu)\, G_t + \mu M_t \\
\hat\Sigma_k &= \frac{1}{N} \sum_{i=1}^{N} \omega_i\, x_i x_i^\top, \qquad \omega_i = \begin{cases} 1 / \max(\lVert W x_i \rVert^2,\ f) & \text{weighted} \\ 1 & \text{plain} \end{cases} \\
S_k &= \begin{cases} \hat\Sigma_1 & k = 1 \\ 0.95\, S_{k-1} + 0.05\, \hat\Sigma_k & k > 1 \end{cases} \qquad \text{(refresh updates } t = 976, 1001, 1026, \ldots) \\
\lambda_k &= \max\!\left( d_k\, \frac{\operatorname{tr}(S_k)}{n},\ 10^{-12} \right), \qquad d_k = \begin{cases} d & t > t_{\mathrm{switch}} \\ 10^{6} & \text{otherwise} \end{cases} \\
P_k &= V \operatorname{diag}\!\big( \max(s_j, 0) + \lambda_k \big)^{-1/2} V^\top, \qquad S_k = V \operatorname{diag}(s)\, V^\top \\
Q_t &= \sqrt{\max(1,\ m/n)}\ \operatorname{msign}(D_t) \\
U_t &= \operatorname{msign}(D_t P_k)\, P_k \\
c_t &= \frac{\sqrt{\operatorname{tr}(Q_t S_k Q_t^\top)}}{\sqrt{\operatorname{tr}(U_t S_k U_t^\top)}} \\
W' &= W_{t-1} - \rho\, \eta_t\, c_t\, U_t \\
W_t &= r_{975}\, \frac{W'}{\lVert W' \rVert_F}
\end{aligned}
```

Source: `train.py:L79-L99` (weighted/plain covariance), `train.py:L233-L255` (inverse root, Muon step, whitened direction, size matching), `train.py:L281-L305` (EMA, damping switch, step and radius projection), `train.py:L529` and `train.py:L550-L557` (refresh cadence and sampling), `train.py:L575-L578` (LR schedule)

With $`d = 10^6`$, $`P_k \approx c I`$, so $`c_t U_t = Q_t`$ and the rule reduces to "Muon step, then project to the update-975 radius" (the MuonH control).

| Symbol | Meaning |
|---|---|
| $`W`$ | one of the 72 hidden weight matrices ($`m`$ outputs × $`n`$ inputs) |
| $`G_t`$, $`M_t`$, $`D_t`$ | gradient, momentum buffer (restored from the Muon checkpoint), Nesterov look-ahead direction |
| $`\mu`$ | momentum coefficient, 0.95 |
| $`x_i`$, $`N`$ | input to $`W`$ for sampled token $`i`$ (bias excluded); $`N`$ = 65,536 sampled tokens |
| $`\omega_i`$, $`f`$ | per-token weight; $`f = \max(10^{-6} \cdot \text{global mean } \lVert W x \rVert^2,\ 10^{-12})`$ |
| $`S_k`$ | smoothed covariance (95% old / 5% new per refresh) |
| $`d`$ | relative damping (arm setting); $`10^6`$ makes $`P`$ a multiple of the identity, i.e. no whitening |
| $`t_{\mathrm{switch}}`$ | updates up to this point use $`d_k = 10^6`$; whitening applies from the first refresh after it |
| $`P_k`$ | whitening matrix $`(S_k + \lambda_k I)^{-1/2}`$ |
| $`\operatorname{msign}`$ | approximate polar factor (12 bfloat16 Newton–Schulz iterations) |
| $`Q_t`$ | Muon's own step, used only as a size reference |
| $`U_t`$ | whitened direction |
| $`c_t`$ | scale making $`U_t`$ change the layer's outputs (measured with $`S_k`$) by as much as $`Q_t`$ would |
| $`\rho`$ | step-ratio multiplier (arm setting) |
| $`\eta_t`$ | $`0.0275 \cdot \min\!\big(1,\ (1 - s/3250)/0.7\big)`$ at zero-based step $`s`$ |
| $`r_{975}`$ | fixed radius: the matrix's Frobenius norm at update 975 |

## Settings

| Arm | Weighting | Damping $`d`$ | Step ratio $`\rho`$ | Whitening from | Executed source |
|---|---|---|---|---|---|
| weighted | weighted | 0.01 | 1.0 | update 976 | [results-weighted/source.py](results-weighted/source.py) |
| plain | plain | 0.01 | 1.0 | update 976 | [results-plain/source.py](results-plain/source.py) |
| weighted-d1 | weighted | 1.0 | 1.0 | update 976 | [results-weighted-d1/source.py](results-weighted-d1/source.py) |
| control-d1e6 (no-whitening check) | weighted | $`10^6`$ | 1.0 | never | [results-control-d1e6/source.py](results-control-d1e6/source.py) |
| weighted-half | weighted | 0.01 | 0.5 | update 976 | [results-weighted-half/source.py](results-weighted-half/source.py) |
| control-half (MuonH ×0.5) | weighted | $`10^6`$ | 0.5 | never | [results-control-half/source.py](results-control-half/source.py) |
| late2600 | weighted | 0.01 | 1.0 | update 2,601 ($`t_{\mathrm{switch}}`$ = 2,600) | [results-late2600/source.py](results-late2600/source.py) |

- Shared: seed 0; resume the audited update-975 checkpoint (model, AdamW, Muon momentum, RNG, data position); planned stop 3,250 updates; peak matrix LR 0.0275, flat to 30% then linear cooldown to 3,250; matrix weight decay 0.
- Covariance: each of 8 GPUs samples 8 of its 64 sequences (65,536 tokens globally), seed $`91237 + 8\,s + \text{rank}`$; refresh every 25 updates from update 976; EMA 0.95; floor $`10^{-6}`$ relative / $`10^{-12}`$ absolute.
- Auxiliary AdamW 0.7 / 0.004 / 0.015, betas (0.8, 0.95), eps 1e-10, decay 0.001.
- 8× NVIDIA H100 80GB HBM3, PyTorch 2.11.0+cu128; 524,288 tokens/update; validation 10,485,760 tokens.
- Note: four different trainer versions were executed (see SHA in each `config.json`). Older versions hard-code $`\rho = 1`$ and/or $`t_{\mathrm{switch}} = 975`$ (and `weighted` hard-codes $`d = 0.01`$); otherwise the update math is identical to [train.py](train.py), which matches the `control-half` and `late2600` sources byte for byte.

## Results

All arms were stopped by hand once the outcome was clear (`stop_reason` is null); none reached 3,250. Last recorded validation, seed 0:

| Run | Last validation loss (update) | Files |
|---|---|---|
| weighted | 3.737803 (1,200) | [metrics](results-weighted/metrics.jsonl.gz) · [config](results-weighted/config.json) · [log](console-weighted.log.gz) |
| plain | 3.713627 (1,025) | [metrics](results-plain/metrics.jsonl.gz) · [config](results-plain/config.json) · [log](console-plain.log.gz) |
| weighted-d1 | 3.662621 (1,250) | [metrics](results-weighted-d1/metrics.jsonl.gz) · [config](results-weighted-d1/config.json) · [log](console-weighted-d1.log.gz) |
| control-d1e6 | 3.617586 (1,175) | [metrics](results-control-d1e6/metrics.jsonl.gz) · [config](results-control-d1e6/config.json) · [log](console-control-d1e6.log.gz) |
| weighted-half | 3.482201 (1,950) | [metrics](results-weighted-half/metrics.jsonl.gz) · [config](results-weighted-half/config.json) · [log](console-weighted-half.log.gz) |
| control-half | 3.547958 (1,175) | [metrics](results-control-half/metrics.jsonl.gz) · [config](results-control-half/config.json) · [log](console-control-half.log.gz) |
| late2600 | 3.342725 (2,750) | [metrics](results-late2600/metrics.jsonl.gz) · [config](results-late2600/config.json) · [log](console-late2600.log.gz) |

Side-by-side table at matched updates and the findings: [RESULTS.md](RESULTS.md). The "MuonH control" column there comes from a separate run whose logs are not in this folder.

## Files
- Trainer: [train.py](train.py), [diagnostics.py](diagnostics.py); per-arm executed copies in `results-*/source.py`
- Write-up: [RESULTS.md](RESULTS.md)
- Per-arm spectra, norms, feature probes and replay checks: `results-*/` (`spectra-*.tar.gz`, `norms-01.tar.gz`, `features-rank*.jsonl.gz`, `replay-rank*.json`)
