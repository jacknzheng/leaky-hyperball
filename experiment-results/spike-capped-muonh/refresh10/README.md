# Two-sided spike-capped MuonH, refresh every 10

**What this run changes:** identical to the [two-sided spike-capped MuonH run](../README.md) (refresh 15), except the brake $`B`$ is rebuilt every 10 updates instead of every 15 (325 refreshes instead of 217). Same seed, init, data and LR.

## Update rule

For each hidden weight matrix $`W \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}`$ (gradient $`G_t`$, step $`t`$):

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\,G_t \\
\tilde M_t &= \mu M_t + (1-\mu)\,G_t \\
U_t &= c\,\operatorname{msign}(\tilde M_t B)\,B, \qquad c = \sqrt{\max(1,\ d_{\mathrm{out}}/d_{\mathrm{in}})} \\
W' &= W_t - \eta_t\,\lVert W_t \rVert_F\,\frac{U_t}{\lVert U_t \rVert_F} \\
W_{t+1} &= \lVert W_t \rVert_F\,\frac{W'}{\lVert W' \rVert_F}
\end{aligned}
```

Every $`k = 10`$ steps (steps $`0, 10, 20, \ldots`$), from $`S = 65{,}536`$ sampled layer inputs $`x_n`$:

```math
\begin{aligned}
\hat C &= \frac{1}{S}\sum_{n=1}^{S} \frac{x_n x_n^\top}{\max(\lVert W x_n \rVert_2^2,\ \phi)} \\
K &\leftarrow 0.95\,K + 0.05\,\hat C \qquad (K \leftarrow \hat C \text{ at the first refresh}) \\
K &= Q \operatorname{diag}(\lambda)\,Q^\top, \qquad v_i = \frac{\lambda_i}{\operatorname{tr}(K)/d_{\mathrm{in}}} \\
g_i &= \max(v_i, 1)^{-1/2}, \qquad B = Q \operatorname{diag}(g)\,Q^\top
\end{aligned}
```

Source: `train.py:L86-L97` (covariance), `train.py:L212-L231` (update and hyperball step), `train.py:L256-L274` (EMA, gains, brake), `train.py:L477` (`refresh = step % 10 == 0`)

| Symbol | Meaning |
|---|---|
| $`M_t`$ | momentum buffer (running average of gradients), $`\mu = 0.95`$ |
| $`\tilde M_t`$ | Nesterov look-ahead momentum used for the step |
| $`B`$ | input-side brake: leaves ordinary input directions alone, shrinks directions with above-average weighted variance |
| $`\operatorname{msign}`$ | orthogonalisation: singular values set to about 1 (12 Newton–Schulz iterations, bfloat16) |
| $`c`$ | shape factor; cancels because the step is renormalised |
| $`\eta_t`$ | matrix LR, $`0.018\,(1 - t/3250)`$ |
| $`x_n`$, $`\phi`$ | sampled layer input; floor $`\max(10^{-6}\times\text{mean}\ \lVert W x \rVert^2,\ 10^{-12})`$ |
| $`K`$, $`\lambda_i`$, $`Q`$ | running weighted input covariance, its eigenvalues and eigenvectors |
| $`v_i`$, $`g_i`$ | relative variance of direction $`i`$, and its gain (1 at or below average, $`1/\sqrt{v_i}`$ above) |

## Settings

- Seed 0, 3,250 updates, 524,288 tokens/update (1,703,936,000 total).
- Refresh every **10** updates → 325 refreshes; 1/8 of the batch (16 of 128 sequences per GPU, 65,536 tokens) per refresh; EMA keep 0.95 (old-sample half-life about 135 updates vs 203 at refresh 15).
- Matrix LR 0.018 peak, linear decay to 0; AdamW 0.910 / 0.0064 / 0.0195, betas (0.8, 0.95), eps 1e-10, decay 0.001, 85% cooldown.
- 4× H100 80GB, PyTorch 2.11.0+cu128 ([trainer.log](same-brake/trainer.log)).
- The trainer differs from [../train.py](../train.py) only in the refresh interval (`L424`, `L477`, `L510`).

## Results

| Run | Validation loss (update 3,250) | Files |
|---|---:|---|
| Two-sided, refresh 10, seed 0 | 3.280486 | [result.json](same-brake/result.json) · [validation.jsonl](same-brake/validation.jsonl) · [config.json](same-brake/config.json) |
| Two-sided, refresh 15, seed 0 (reference) | 3.280080 | [result.json](../same-brake/result.json) |

![Validation loss and paired loss difference](validation-comparison.png)

Full write-up and movement diagnostics: [RESULTS.md](RESULTS.md).

## Files

- [train.py](train.py): executed trainer (matches the code logged in [same-brake/trainer.log](same-brake/trainer.log))
- [RESULTS.md](RESULTS.md): write-up
- [same-brake/](same-brake/): run outputs (the output folder keeps the arm name `same-brake`)
- [validation-comparison.csv](validation-comparison.csv), [validation-comparison.png](validation-comparison.png)
- [paired-layer-metrics.csv](paired-layer-metrics.csv), [refresh-metrics.png](refresh-metrics.png), [early-spike-gain-movement.png](early-spike-gain-movement.png), [early-movement-breakdown.png](early-movement-breakdown.png)
- [dataset.json](dataset.json): FineWeb shard manifest
