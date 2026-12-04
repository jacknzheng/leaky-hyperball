# Normalized input-only spike-capped MuonH: refresh interval 5 vs 25

**What this run changes:** same rule as [input-only spike-capped MuonH](../input-only-full/README.md) (inner-only $`\operatorname{msign}(\tilde M B)`$, normalized hyperball step), but the brake $`B`$ is rebuilt every **5** or every **25** updates instead of every 15. The refresh-15 run (3.274692) is the reference; the outer baseline is tuned MuonH ([PR #324](https://github.com/KellerJordan/modded-nanogpt/pull/324)).

## Update rule

For each hidden weight matrix $`W \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}`$ (gradient $`G_t`$, step $`t`$):

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\,G_t \\
\tilde M_t &= \mu M_t + (1-\mu)\,G_t \\
U_t &= c\,\operatorname{msign}(\tilde M_t B), \qquad c = \sqrt{\max(1,\ d_{\mathrm{out}}/d_{\mathrm{in}})} \\
W' &= W_t - \eta_t\,\lVert W_t \rVert_F\,\frac{U_t}{\lVert U_t \rVert_F} \\
W_{t+1} &= \lVert W_t \rVert_F\,\frac{W'}{\lVert W' \rVert_F}
\end{aligned}
```

Every $`k`$ steps ($`k = 5`$ or $`k = 25`$), from $`S = 65{,}536`$ sampled layer inputs $`x_n`$:

```math
\begin{aligned}
\hat C &= \frac{1}{S}\sum_{n=1}^{S} \frac{x_n x_n^\top}{\max(\lVert W x_n \rVert_2^2,\ \phi)} \\
K &\leftarrow 0.95\,K + 0.05\,\hat C \qquad (K \leftarrow \hat C \text{ at the first refresh}) \\
K &= Q \operatorname{diag}(\lambda)\,Q^\top, \qquad v_i = \frac{\lambda_i}{\operatorname{tr}(K)/d_{\mathrm{in}}} \\
g_i &= \max(v_i, 1)^{-1/2}, \qquad B = Q \operatorname{diag}(g)\,Q^\top
\end{aligned}
```

Source: `train.py:L88-L99` (covariance), `train.py:L214-L233` (direction and hyperball step), `train.py:L258-L285` (EMA, gains, brake, step), `train.py:L313-L314` (refresh interval from the command line, must be 5 or 25), `train.py:L512` (`refresh = step % refresh_every == 0`)

| Symbol | Meaning |
|---|---|
| $`M_t`$, $`\tilde M_t`$ | momentum buffer and Nesterov look-ahead momentum ($`\mu = 0.95`$) |
| $`B`$ | input-side brake: shrinks input directions with above-average weighted variance |
| $`\operatorname{msign}`$ | orthogonalisation (singular values set to about 1), 12 Newton–Schulz iterations |
| $`c`$ | shape factor; cancels because the step is renormalised |
| $`\eta_t`$ | matrix LR, $`0.018\,(1 - t/3250)`$ |
| $`k`$ | refresh interval: how many updates between rebuilds of $`B`$ |
| $`\phi`$ | floor $`\max(10^{-6}\times\text{mean}\ \lVert W x \rVert^2,\ 10^{-12})`$ |
| $`K`$ | running weighted input covariance; keeping 95% per refresh gives an old-sample half-life of about 68 / 203 / 338 updates for $`k`$ = 5 / 15 / 25 |
| $`v_i`$, $`g_i`$ | relative variance of input direction $`i`$, and its gain (1 at or below average, $`1/\sqrt{v_i}`$ above) |

## Settings

- Seed 0, 3,250 updates, 524,288 tokens/update; refreshes: 650 ($`k=5`$), 130 ($`k=25`$).
- 1/8-batch covariance (65,536 tokens) per refresh, EMA keep 0.95.
- Matrix LR 0.018 peak, linear decay to 0; AdamW 0.910 / 0.0064 / 0.0195, betas (0.8, 0.95), eps 1e-10, decay 0.001, 85% cooldown.
- Stop rule (not triggered): non-finite loss, validation ≥ 0.20 above best, or > 0.40 above tuned Muon seed 0.
- Each run on its own 4× H100 80GB rental, PyTorch 2.11.0+cu128 ([refresh5 log](refresh5/inner/trainer.log), [refresh25 log](refresh25/inner/trainer.log)).
- Launch: `train.py inner 5` / `train.py inner 25` (arm, refresh interval). The refresh-15 reference was run with [../input-only-full/train.py](../input-only-full/train.py), which has the same math.

## Results

| Run | Validation loss (update 3,250) | Files |
|---|---:|---|
| Refresh 5, seed 0 | 3.274371 | [result.json](refresh5/inner/result.json) · [validation.jsonl](refresh5/inner/validation.jsonl) · [config.json](refresh5/inner/config.json) |
| Refresh 15, seed 0 (reference) | 3.274692 | [result.json](../input-only-full/inner/result.json) |
| Refresh 25, seed 0 | 3.274996 | [result.json](refresh25/inner/result.json) · [validation.jsonl](refresh25/inner/validation.jsonl) · [config.json](refresh25/inner/config.json) |

![Validation loss and gap to refresh-15](validation-comparison.png)

## Files

- [train.py](train.py): executed trainer (matches the code logged in both runs' `trainer.log`)
- [RESULTS.md](RESULTS.md): write-up
- [refresh5/](refresh5/), [refresh25/](refresh25/): run outputs (`inner/` holds config, result, validation, geometry / norms / spectrum logs), plus [refresh5/diagnostics-summary.csv](refresh5/diagnostics-summary.csv), [refresh25/diagnostics-summary.csv](refresh25/diagnostics-summary.csv), and console logs [refresh5/training.log](refresh5/training.log), [refresh25/training.log](refresh25/training.log)
- [validation-comparison.csv](validation-comparison.csv), [validation-comparison.png](validation-comparison.png), [tuned-muon-seed0.json](tuned-muon-seed0.json)
