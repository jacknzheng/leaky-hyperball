# Input-only spike-capped MuonH without update normalization

**What this run changes:** same as [input-only spike-capped MuonH](../input-only-full/README.md) (inner-only $`\operatorname{msign}(\tilde M B)`$, refresh 15), except the step is **not** rescaled to $`\eta\,\lVert W\rVert_F`$. The raw orthogonalised direction is subtracted with step $`\eta`$, and the weights are then projected back to their initial Frobenius norm. Baseline: normalized input-only run (3.274692) and tuned MuonH ([PR #324](https://github.com/KellerJordan/modded-nanogpt/pull/324)).

## Update rule

For each hidden weight matrix $`W \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}`$ (gradient $`G_t`$, step $`t`$):

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\,G_t \\
\tilde M_t &= \mu M_t + (1-\mu)\,G_t \\
U_t &= c\,\operatorname{msign}(\tilde M_t B), \qquad c = \sqrt{\max(1,\ d_{\mathrm{out}}/d_{\mathrm{in}})} \\
W' &= W_t - \eta_t\,U_t \\
W_{t+1} &= R\,\frac{W'}{\lVert W' \rVert_F}, \qquad R = \lVert W_0 \rVert_F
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

Source: `train.py:L88-L99` (covariance), `train.py:L214-L222` (direction), `train.py:L245-L263` (radius, EMA, gains, brake), `train.py:L269-L275` (unnormalized step and projection), `train.py:L502` (refresh every 15)

| Symbol | Meaning |
|---|---|
| $`M_t`$, $`\tilde M_t`$ | momentum buffer and Nesterov look-ahead momentum ($`\mu = 0.95`$) |
| $`B`$ | input-side brake: shrinks input directions with above-average weighted variance |
| $`\operatorname{msign}`$ | orthogonalisation (singular values set to about 1), 12 Newton–Schulz iterations |
| $`c`$ | shape factor: 2 for MLP fc, 1 otherwise. Unlike the normalized runs, it does **not** cancel here |
| $`\eta_t`$ | matrix LR, $`0.018\,(1 - t/3250)`$ |
| $`W'`$ | trial weight after subtracting $`\eta_t U_t`$; since $`\lVert U_t\rVert_F \approx c\sqrt{\min(d_{\mathrm{out}}, d_{\mathrm{in}})}`$, the step size is set by the shape of $`W`$, not by $`\lVert W\rVert_F`$ |
| $`R`$ | the matrix's Frobenius norm at its first update, kept fixed for the whole run |
| $`\phi`$ | floor $`\max(10^{-6}\times\text{mean}\ \lVert W x \rVert^2,\ 10^{-12})`$ |
| $`v_i`$, $`g_i`$ | relative variance of input direction $`i`$, and its gain (1 at or below average, $`1/\sqrt{v_i}`$ above) |

## Settings

- Seed 0, 3,250 updates, 524,288 tokens/update; 217 refreshes; 1/8-batch covariance (65,536 tokens), EMA keep 0.95.
- Matrix LR 0.018 peak, linear decay to 0; AdamW 0.910 / 0.0064 / 0.0195, betas (0.8, 0.95), eps 1e-10, decay 0.001, 85% cooldown.
- Stop rule (not triggered; `stop_reason: "completed"`): non-finite loss, validation ≥ 0.20 above best, or > 0.40 above tuned Muon seed 0 ([tuned-muon-seed0.json](tuned-muon-seed0.json)).
- Extra logging: per-step proposal / applied-change / weight norms (`inner/norms-rank*.jsonl`), per-refresh covariance extreme eigenvalues (`inner/spectrum-rank*.jsonl`).
- 4× H100 80GB, PyTorch 2.11.0+cu128 ([inner/trainer.log](inner/trainer.log)).

## Results

| Run | Validation loss (update 3,250) | Files |
|---|---:|---|
| Input-only, no update normalization, seed 0 | 3.289326 | [result.json](inner/result.json) · [validation.jsonl](inner/validation.jsonl) · [config.json](inner/config.json) |
| Input-only, normalized, seed 0 (reference) | 3.274692 | [result.json](../input-only-full/inner/result.json) |

![Validation curves](validation-comparison.png)

## Files

- [train.py](train.py): executed trainer (matches the code logged in [inner/trainer.log](inner/trainer.log))
- [RESULTS.md](RESULTS.md): write-up, including per-matrix-type step sizes at update 1
- [inner/](inner/): run outputs (config, result, validation, geometry / norms / spectrum logs per rank)
- [diagnostics-summary.csv](diagnostics-summary.csv), [validation-comparison.csv](validation-comparison.csv), [validation-comparison.png](validation-comparison.png)
- [training.log](training.log), [dataset.json](dataset.json), [tuned-muon-seed0.json](tuned-muon-seed0.json)
