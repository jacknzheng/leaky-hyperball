# Spike-capped weighted MuonH (two-sided brake, refresh every 15)

**What this run changes:** starting from tuned MuonH ([modded-nanogpt PR #324](https://github.com/KellerJordan/modded-nanogpt/pull/324)), the momentum is multiplied on the input side by a "brake" matrix $`B`$ both before and after the matrix sign, $`\operatorname{msign}(\tilde M B)\,B`$. $`B`$ shrinks only the input directions whose weighted variance is above the average ("spikes"). Everything else (init, AdamW recipe, LR schedule, data) is the tuned MuonH seed-0 setup.

This folder is also the parent of several follow-up variants (listed under [Variants](#variants)). This top-level run's outputs are in [`same-brake/`](same-brake/README.md).

## Update rule

For each hidden weight matrix $`W \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}`$ (gradient $`G_t`$, step $`t`$):

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\,G_t \\
\tilde M_t &= \mu M_t + (1-\mu)\,G_t \\
O_t &= \operatorname{msign}(\tilde M_t B) \\
U_t &= c\,O_t B, \qquad c = \sqrt{\max(1,\ d_{\mathrm{out}}/d_{\mathrm{in}})} \\
W' &= W_t - \eta_t\,\lVert W_t \rVert_F\,\frac{U_t}{\lVert U_t \rVert_F} \\
W_{t+1} &= \lVert W_t \rVert_F\,\frac{W'}{\lVert W' \rVert_F}
\end{aligned}
```

The brake $`B`$ is rebuilt every $`k = 15`$ steps (steps $`0, 15, 30, \ldots`$) from a fresh sample of $`S`$ layer inputs $`x_1, \ldots, x_S \in \mathbb{R}^{d_{\mathrm{in}}}`$, and held fixed in between:

```math
\begin{aligned}
e_n &= \lVert W x_n \rVert_2^2, \qquad \phi = \max\Big(10^{-6}\cdot\frac{1}{S}\sum_{n} e_n,\ 10^{-12}\Big) \\
\hat C &= \frac{1}{S}\sum_{n=1}^{S} \frac{x_n x_n^\top}{\max(e_n, \phi)} \\
K &\leftarrow 0.95\,K + 0.05\,\hat C \qquad (K \leftarrow \hat C \text{ at the first refresh}) \\
K &= Q \operatorname{diag}(\lambda_1, \ldots, \lambda_{d_{\mathrm{in}}})\,Q^\top, \qquad \bar\lambda = \operatorname{tr}(K)/d_{\mathrm{in}} \\
v_i &= \lambda_i / \bar\lambda, \qquad g_i = \max(v_i, 1)^{-1/2} \\
B &= Q \operatorname{diag}(g_1, \ldots, g_{d_{\mathrm{in}}})\,Q^\top
\end{aligned}
```

Source: `train.py:L86-L97` (weighted covariance), `train.py:L193-L231` (msign, update, hyperball step), `train.py:L243-L282` (EMA, eigendecomposition, gains, optimizer step), `train.py:L477` (refresh every 15).

| Symbol | Meaning |
|---|---|
| $`W`$ | one hidden weight matrix (q, k, v, attention output, MLP fc, MLP output) in one of the 12 blocks; 72 matrices in total |
| $`G_t`$ | gradient of the training loss for $`W`$ at step $`t`$ (summed over the 524,288-token batch) |
| $`M_t`$ | momentum buffer: a running average of recent gradients |
| $`\mu`$ | momentum coefficient, 0.95 |
| $`\tilde M_t`$ | Nesterov "look-ahead" momentum that is actually used for the step |
| $`B`$ | the brake: a symmetric matrix that acts on input directions; leaves ordinary directions alone and shrinks spike directions |
| $`\operatorname{msign}(X)`$ | matrix sign / orthogonalisation: keeps the singular vectors of $`X`$ and sets all singular values to about 1. Approximated with 12 Newton–Schulz iterations (coefficients 2, −1.5, 0.5) in bfloat16 |
| $`c`$ | shape factor (2 for MLP fc, 1 otherwise); it cancels here because $`U_t`$ is renormalised |
| $`\eta_t`$ | matrix learning rate at step $`t`$: $`0.018\,(1 - t/3250)`$ |
| $`\lVert \cdot \rVert_F`$ | Frobenius norm: square root of the sum of squared entries |
| $`W'`$, $`W_{t+1}`$ | the trial weight after the step, then rescaled so the weight norm never changes ("hyperball") |
| $`x_n`$ | input vector that this layer saw for sampled token $`n`$ |
| $`e_n`$ | squared size of the layer's output for that token; each token is down-weighted by it |
| $`\phi`$ | small floor so a token with near-zero output cannot dominate |
| $`\hat C`$, $`K`$ | fresh weighted input covariance, and its running average (keeps 95% of the old estimate per refresh) |
| $`\lambda_i`$, $`Q`$ | eigenvalues and eigenvectors of $`K`$ (variance along each input direction) |
| $`\bar\lambda`$ | average eigenvalue (mean variance) |
| $`v_i`$ | variance of direction $`i`$ relative to the average |
| $`g_i`$ | gain: 1 for directions at or below average, $`1/\sqrt{v_i}`$ for spikes above average |

## Settings

- Model: Track 3 GPT, 12 blocks, width 768, vocab 50,304; tuned MuonH init (attn.proj ×1.25, mlp.proj ×3.0, mlp.fc ×1.5 on std $`\sqrt{0.33/d_{\mathrm{in}}}`$); `torch.manual_seed(0)` (`train.py:L292`, `L343-L368`).
- Steps: 3,250 updates, 524,288 tokens per update (1,703,936,000 tokens total). Seed: 0.
- Matrix optimizer: peak LR 0.018, momentum 0.95 Nesterov, linear decay to 0 over the whole run (`cooldown_frac = 1.0`) (`train.py:L379-L407`).
- AdamW (embedding / head / 1-D params): LR 0.910 / 0.0064 / 0.0195, betas (0.8, 0.95), eps 1e-10, weight decay 0.001, flat then linear cooldown over the last 85% (`train.py:L375-L391`).
- Covariance: refresh every 15 updates (217 refreshes); each of 4 GPUs samples 16 of its 128 sequences, so $`S = 65{,}536`$ tokens (1/8 of the batch); EMA keep 0.95. Gradients always use the full batch.
- Validation: 10,485,760 FineWeb validation tokens every 125 updates.
- Hardware: 4× NVIDIA H100 80GB, PyTorch 2.11.0+cu128 (from [`same-brake/trainer.log`](same-brake/trainer.log)).
- Note: a code comment at `train.py:L396-L397` says the AdamW group uses `cooldown_frac=0.7`; the value actually set (`train.py:L391`) is 0.85, which matches the prose.

## Results

| Run | Validation loss (update 3,250) | Files |
|---|---:|---|
| Two-sided spike-capped MuonH, refresh 15, seed 0 | 3.280080 | [result.json](same-brake/result.json) · [validation.jsonl](same-brake/validation.jsonl) · [config.json](same-brake/config.json) |
| Tuned Muon, seed 0 (reference) | 3.278141 | [result.json](../muon-reference-sweep/runs/s0-lr0.025-baseline/result.json) |
| Tuned MuonH, 10-run upstream mean (reference) | 3.278635 | [validation-comparison.csv](validation-comparison.csv) |

![Validation loss and difference from each benchmark](validation-comparison.png)

Full write-up and brake diagnostics: [RESULTS.md](RESULTS.md).

## Variants

| Folder | What differs from this run | Final val loss (seed 0) |
|---|---|---:|
| [refresh10/](refresh10/README.md) | same two-sided rule, refresh every 10 | 3.280486 |
| [stopped-inner-only/](stopped-inner-only/README.md) | inner only, $`\operatorname{msign}(\tilde M B)`$; stopped at update 990 | 3.710331 at 875 |
| [input-only-full/](input-only-full/README.md) | inner only, $`\operatorname{msign}(\tilde M B)`$, full run | 3.274692 |
| [input-only-no-update-normalization/](input-only-no-update-normalization/README.md) | inner only, step not normalised to $`\eta\lVert W\rVert_F`$ | 3.289326 |
| [normalized-input-refresh-ablation/](normalized-input-refresh-ablation/README.md) | inner only, refresh 5 / 25 | 3.274371 / 3.274996 |
| [normalized-input-lr-ablation/](normalized-input-lr-ablation/README.md) | inner only, refresh 5, peak LR 0.016 / 0.020 / 0.022 | 3.275240 / 3.274645 / 3.275785 |
| [vanilla-tuned-seed0/](vanilla-tuned-seed0/README.md) | no brake ($`B = I`$): plain tuned MuonH control | 3.276420 |

## Files

- [train.py](train.py): executed trainer (identical to the code logged in [same-brake/trainer.log](same-brake/trainer.log))
- [RESULTS.md](RESULTS.md): original results write-up
- [same-brake/](same-brake/README.md): run outputs (config, per-rank geometry logs, validation, result)
- [validation-comparison.csv](validation-comparison.csv), [validation-comparison.png](validation-comparison.png): curves vs tuned Muon and tuned MuonH
- [geometry-summary.csv](geometry-summary.csv): per-refresh brake diagnostics
- [dataset.json](dataset.json): FineWeb shard manifest
