# Input-only (inner-only) spike-capped MuonH, refresh 15

**What this run changes:** like the [two-sided spike-capped run](../README.md), but the brake $`B`$ is applied only *inside* the matrix sign, $`\operatorname{msign}(\tilde M B)`$, with no second multiplication by $`B`$ afterwards. Baseline: tuned MuonH ([PR #324](https://github.com/KellerJordan/modded-nanogpt/pull/324)) seed 0, whose recipe (init, AdamW, LR schedule, data) is otherwise unchanged. This is the full-length rerun of the [stopped inner-only run](../stopped-inner-only/README.md).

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

Every $`k = 15`$ steps (steps $`0, 15, \ldots, 3240`$), from $`S = 65{,}536`$ sampled layer inputs $`x_n`$:

```math
\begin{aligned}
e_n &= \lVert W x_n \rVert_2^2, \qquad \phi = \max\Big(10^{-6}\cdot\frac{1}{S}\sum_{n} e_n,\ 10^{-12}\Big) \\
\hat C &= \frac{1}{S}\sum_{n=1}^{S} \frac{x_n x_n^\top}{\max(e_n, \phi)} \\
K &\leftarrow 0.95\,K + 0.05\,\hat C \qquad (K \leftarrow \hat C \text{ at the first refresh}) \\
K &= Q \operatorname{diag}(\lambda)\,Q^\top, \qquad \bar\lambda = \operatorname{tr}(K)/d_{\mathrm{in}}, \qquad v_i = \lambda_i/\bar\lambda \\
g_i &= \max(v_i, 1)^{-1/2}, \qquad B = Q \operatorname{diag}(g)\,Q^\top
\end{aligned}
```

Source: `train.py:L93-L104` (covariance), `train.py:L219-L238` (update and hyperball step), `train.py:L263-L282` (EMA, gains, brake; `outer` is `None` for arm `inner`), `train.py:L529` (refresh every 15). Run with arm `inner` ([inner/config.json](inner/config.json): `outer_exponent: null`).

| Symbol | Meaning |
|---|---|
| $`W`$ | one of the 72 hidden matrices (q, k, v, attention output, MLP fc, MLP output in 12 blocks) |
| $`G_t`$ | gradient of the loss for $`W`$ at step $`t`$ |
| $`M_t`$ | momentum buffer (running average of gradients), $`\mu = 0.95`$ |
| $`\tilde M_t`$ | Nesterov look-ahead momentum used for the step |
| $`B`$ | input-side brake: leaves ordinary input directions alone, shrinks above-average-variance directions |
| $`\operatorname{msign}`$ | orthogonalisation: singular values set to about 1 (12 Newton–Schulz iterations, bfloat16) |
| $`c`$ | shape factor (2 for MLP fc, else 1); cancels because the step is renormalised |
| $`\eta_t`$ | matrix LR, $`0.018\,(1 - t/3250)`$ |
| $`\lVert\cdot\rVert_F`$ | Frobenius norm (square root of the sum of squared entries) |
| $`x_n`$, $`e_n`$, $`\phi`$ | sampled layer input, squared size of the layer's output for it, and a small floor |
| $`\hat C`$, $`K`$ | fresh weighted input covariance and its running average |
| $`\lambda_i`$, $`Q`$, $`\bar\lambda`$ | eigenvalues, eigenvectors, average eigenvalue of $`K`$ |
| $`v_i`$, $`g_i`$ | relative variance of direction $`i`$, and its gain (1 at or below average, $`1/\sqrt{v_i}`$ above) |

## Settings

- Seed 0, 3,250 updates, 524,288 tokens/update (1,703,936,000 total); 217 refreshes.
- Covariance: 1/8 of the batch per refresh (16 of 128 sequences per GPU on 4 GPUs = 65,536 tokens), EMA keep 0.95.
- Matrix LR 0.018 peak, momentum 0.95 Nesterov, linear decay to 0 over the full run.
- AdamW: embedding / head / 1-D LR 0.910 / 0.0064 / 0.0195, betas (0.8, 0.95), eps 1e-10, weight decay 0.001, 85% cooldown.
- Validation: 10,485,760 tokens every 125 updates.
- 4× H100 80GB, PyTorch 2.11.0+cu128 ([inner/trainer.log](inner/trainer.log)).
- A model/optimizer checkpoint at update 990 exists locally under `checkpoints/step-990/` but is git-ignored. The raw log ends with a file-exists error from the final checkpoint write *after* final validation; the final loss in [inner/result.json](inner/result.json) is taken from the completed log and validation record (see [RESULTS.md](RESULTS.md)).

## Results

| Run | Validation loss (update 3,250) | Files |
|---|---:|---|
| Inner-only spike-capped MuonH, refresh 15, seed 0 | 3.274692 | [result.json](inner/result.json) · [validation.jsonl](inner/validation.jsonl) · [config.json](inner/config.json) |
| Two-sided, refresh 15, seed 0 (reference) | 3.280080 | [result.json](../same-brake/result.json) |
| Vanilla tuned MuonH, seed 0 (reference) | 3.276420 | [validation.jsonl](../vanilla-tuned-seed0/validation.jsonl) |
| Tuned Muon, seed 0 (reference) | 3.278141 | [validation-comparison.csv](validation-comparison.csv) |

![Validation curves and loss differences](validation-comparison.png)

## Files

- [train.py](train.py): executed trainer (matches the code logged in [inner/trainer.log](inner/trainer.log)); adds resume/checkpoint support over [../stopped-inner-only/train.py](../stopped-inner-only/train.py), same math
- [RESULTS.md](RESULTS.md): write-up
- [inner/](inner/): run outputs (config, result, validation, per-rank geometry logs, initial hashes)
- [training.log](training.log): console log
- [validation-comparison.csv](validation-comparison.csv), [validation-comparison.png](validation-comparison.png)
- [newton-muon-comparison.csv](newton-muon-comparison.csv), [newton-muon-comparison.png](newton-muon-comparison.png)
- [dataset.json](dataset.json): FineWeb shard manifest
