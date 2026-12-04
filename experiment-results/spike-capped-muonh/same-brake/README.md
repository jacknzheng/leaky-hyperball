# Two-sided spike-capped MuonH, refresh 15 (run outputs)

**What this run changes:** this folder holds the raw outputs of the main [spike-capped MuonH run](../README.md): tuned MuonH ([PR #324](https://github.com/KellerJordan/modded-nanogpt/pull/324)) with the same input-side brake $`B`$ applied before and after the matrix sign, $`\operatorname{msign}(\tilde M B)\,B`$, rebuilt every 15 updates.

## Update rule

For each hidden weight matrix $`W`$ (gradient $`G_t`$, step $`t`$):

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\,G_t, \qquad \tilde M_t = \mu M_t + (1-\mu)\,G_t \\
U_t &= c\,\operatorname{msign}(\tilde M_t B)\,B, \qquad c = \sqrt{\max(1,\ d_{\mathrm{out}}/d_{\mathrm{in}})} \\
W' &= W_t - \eta_t\,\lVert W_t \rVert_F\,\frac{U_t}{\lVert U_t \rVert_F}, \qquad W_{t+1} = \lVert W_t \rVert_F\,\frac{W'}{\lVert W' \rVert_F}
\end{aligned}
```

Every 15 steps, from $`S = 65{,}536`$ sampled layer inputs $`x_n`$:

```math
\begin{aligned}
\hat C &= \frac{1}{S}\sum_{n} \frac{x_n x_n^\top}{\max(\lVert W x_n \rVert_2^2,\ \phi)}, \qquad K \leftarrow 0.95\,K + 0.05\,\hat C \\
K &= Q \operatorname{diag}(\lambda)\,Q^\top, \qquad v_i = \frac{\lambda_i}{\operatorname{tr}(K)/d_{\mathrm{in}}}, \qquad g_i = \max(v_i, 1)^{-1/2} \\
B &= Q \operatorname{diag}(g)\,Q^\top
\end{aligned}
```

Source: `../train.py:L86-L97`, `../train.py:L212-L231`, `../train.py:L256-L274`, `../train.py:L477`

| Symbol | Meaning |
|---|---|
| $`M_t`$, $`\tilde M_t`$ | momentum buffer and the Nesterov look-ahead momentum used for the step ($`\mu = 0.95`$) |
| $`B`$ | input-side brake: shrinks only input directions whose weighted variance is above average |
| $`\operatorname{msign}`$ | orthogonalisation (all singular values set to about 1), 12 Newton–Schulz iterations |
| $`\eta_t`$ | matrix LR, $`0.018\,(1 - t/3250)`$ |
| $`\phi`$ | floor $`\max(10^{-6}\times\text{mean}\ \lVert W x \rVert^2,\ 10^{-12})`$ |
| $`v_i`$, $`g_i`$ | variance of input direction $`i`$ relative to the average, and its gain (1 below average, $`1/\sqrt{v_i}`$ above) |

Full symbol table and settings: [parent README](../README.md).

## Settings

- Seed 0, 3,250 updates, 524,288 tokens/update, 217 covariance refreshes, 4× H100 80GB (see [trainer.log](trainer.log)).
- All values recorded in [config.json](config.json) (`direction: "msign(M @ B) @ B"`, `refresh_every: 15`, `cov_ema: 0.95`, `covariance_tokens: 65536`, `peak_lr: 0.018`).

## Results

| Run | Validation loss (update 3,250) | Files |
|---|---:|---|
| Two-sided spike-capped MuonH, refresh 15, seed 0 | 3.280080 | [result.json](result.json) · [validation.jsonl](validation.jsonl) |

## Files

- [config.json](config.json), [result.json](result.json), [validation.jsonl](validation.jsonl), [trainer.log](trainer.log) (includes the full executed code), [initial.json](initial.json) (initial weight hashes)
- `geometry-rank{0..3}.jsonl`: per-refresh brake diagnostics, e.g. [geometry-rank0.jsonl](geometry-rank0.jsonl); `data-rank{0..3}.json`: first-batch fingerprints
- Trainer: [../train.py](../train.py); write-up: [../RESULTS.md](../RESULTS.md)
