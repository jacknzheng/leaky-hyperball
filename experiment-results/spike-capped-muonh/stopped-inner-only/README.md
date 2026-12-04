# Stopped inner-only run

The seed-zero run applied the capped inverse square root only inside the matrix sign. It was stopped when the requested update was clarified. The training log records 990 completed updates. Validation was evaluated through update 875 and covariance diagnostics were saved through update 976. The queued half-strength outer variant never started.

**What this run changes:** like the [two-sided spike-capped run](../README.md), but the brake $`B`$ is applied only inside the matrix sign, $`\operatorname{msign}(\tilde M B)`$, with no second multiplication by $`B`$. Baseline: tuned MuonH ([PR #324](https://github.com/KellerJordan/modded-nanogpt/pull/324)) seed 0. The same rule was later rerun to completion in [input-only-full](../input-only-full/README.md).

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

Every $`k = 15`$ steps, from $`S = 65{,}536`$ sampled layer inputs $`x_n`$:

```math
\begin{aligned}
\hat C &= \frac{1}{S}\sum_{n=1}^{S} \frac{x_n x_n^\top}{\max(\lVert W x_n \rVert_2^2,\ \phi)} \\
K &\leftarrow 0.95\,K + 0.05\,\hat C \qquad (K \leftarrow \hat C \text{ at the first refresh}) \\
K &= Q \operatorname{diag}(\lambda)\,Q^\top, \qquad v_i = \frac{\lambda_i}{\operatorname{tr}(K)/d_{\mathrm{in}}} \\
g_i &= \max(v_i, 1)^{-1/2}, \qquad B = Q \operatorname{diag}(g)\,Q^\top
\end{aligned}
```

Source: `train.py:L86-L97` (covariance), `train.py:L212-L231` (direction and hyperball step), `train.py:L256-L275` (EMA, gains, brake; `outer` is `None` for arm `inner`), `train.py:L479` (refresh every 15). Run with arm `inner` ([inner/config.json](inner/config.json): `outer_exponent: null`).

| Symbol | Meaning |
|---|---|
| $`M_t`$, $`\tilde M_t`$ | momentum buffer and Nesterov look-ahead momentum ($`\mu = 0.95`$) |
| $`B`$ | input-side brake: shrinks input directions with above-average weighted variance |
| $`\operatorname{msign}`$ | orthogonalisation (singular values set to about 1), 12 Newton–Schulz iterations |
| $`c`$ | shape factor; cancels because the step is renormalised |
| $`\eta_t`$ | matrix LR, $`0.018\,(1 - t/3250)`$ |
| $`\phi`$ | floor $`\max(10^{-6}\times\text{mean}\ \lVert W x \rVert^2,\ 10^{-12})`$ |
| $`v_i`$, $`g_i`$ | relative variance of input direction $`i`$, and its gain (1 at or below average, $`1/\sqrt{v_i}`$ above) |

## Settings

- Seed 0, planned 3,250 updates (LR schedule set for 3,250); stopped after 990 updates. 524,288 tokens/update.
- 1/8-batch covariance (65,536 tokens) every 15 updates, EMA keep 0.95.
- Matrix LR 0.018 peak, linear decay; AdamW 0.910 / 0.0064 / 0.0195, betas (0.8, 0.95), eps 1e-10, decay 0.001, 85% cooldown.
- 4× H100 80GB, PyTorch 2.11.0+cu128 ([inner/trainer.log](inner/trainer.log)).
- The trainer also supports an `inner-outer` arm ($`\operatorname{msign}(\tilde M B)\,B^{1/2}`$), which never ran.

## Results

| Run | Validation loss (update 875, last evaluated) | Files |
|---|---:|---|
| Inner-only spike-capped MuonH, seed 0 (stopped) | 3.710331 | [validation.jsonl](inner/validation.jsonl) · [config.json](inner/config.json) · [inner.log](inner.log) |

No `result.json` was written because the run was stopped.

## Files

- [train.py](train.py): executed trainer (matches the code logged in [inner/trainer.log](inner/trainer.log))
- [inner/](inner/): config, validation, per-rank geometry logs (through update 976), initial hashes
- [inner.log](inner.log): console log

## Original notes

At the last common evaluation (875 updates), the inner-only validation loss was 3.710331 and tuned Muon on seed zero was 3.686755. The loss difference was +0.023576. The two optimizers use their own initialization and auxiliary AdamW recipes.

[Training log](inner.log) · [Validation measurements](inner/validation.jsonl) · [Executed trainer](train.py)
