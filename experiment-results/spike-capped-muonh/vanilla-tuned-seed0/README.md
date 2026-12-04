# Tuned MuonH control on seed zero

Vanilla tuned MuonH reached **3.276420** validation loss after 3,250 updates. Input-only whitening with a refresh every 15 updates reached **3.274692**, a reduction of **0.001728 nats** on the matched seed.

**What this run changes:** nothing in the optimizer. This is the plain tuned MuonH recipe ([PR #324](https://github.com/KellerJordan/modded-nanogpt/pull/324)) on seed 0, with no covariance brake ($`B = I`$). It serves as the matched-seed control for every spike-capped variant.

## Update rule

For each hidden weight matrix $`W \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}`$ (gradient $`G_t`$, step $`t`$):

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\,G_t \\
\tilde M_t &= \mu M_t + (1-\mu)\,G_t \\
U_t &= c\,\operatorname{msign}(\tilde M_t), \qquad c = \sqrt{\max(1,\ d_{\mathrm{out}}/d_{\mathrm{in}})} \\
W' &= W_t - \eta_t\,\lVert W_t \rVert_F\,\frac{U_t}{\lVert U_t \rVert_F} \\
W_{t+1} &= \lVert W_t \rVert_F\,\frac{W'}{\lVert W' \rVert_F}
\end{aligned}
```

Source: `train.py:L191-L208` (direction and hyperball step), `train.py:L220-L235` (optimizer step)

| Symbol | Meaning |
|---|---|
| $`W`$ | one of the 72 hidden matrices (q, k, v, attention output, MLP fc, MLP output in 12 blocks) |
| $`G_t`$ | gradient of the loss for $`W`$ at step $`t`$ |
| $`M_t`$ | momentum buffer (running average of gradients), $`\mu = 0.95`$ |
| $`\tilde M_t`$ | Nesterov look-ahead momentum used for the step |
| $`\operatorname{msign}`$ | orthogonalisation: singular values set to about 1 (12 Newton–Schulz iterations, bfloat16) |
| $`c`$ | shape factor; cancels because the step is renormalised |
| $`\eta_t`$ | matrix LR, $`0.018\,(1 - t/3250)`$ |
| $`\lVert\cdot\rVert_F`$ | Frobenius norm (square root of the sum of squared entries) |
| $`W_{t+1}`$ | weight after the step, rescaled so its norm never changes ("hyperball") |

## Settings

- Seed 0 (`torch.manual_seed(0)`, `train.py:L245`), 3,250 updates, 524,288 tokens/update.
- Matrix LR 0.018 peak, linear decay to 0 over all updates (`train.py:L328-L338`).
- AdamW: 0.910 / 0.0064 / 0.0195 (embedding / head / 1-D), betas (0.8, 0.95), eps 1e-10, decay 0.001, 85% cooldown (`train.py:L324-L336`).
- 4× H100 80GB, PyTorch 2.11.0+cu128 ([run log](logs/aba9e707-2682-4aef-82b7-5d2db20d436b.txt)).

## Results

| Run | Validation loss (update 3,250) | Files |
|---|---:|---|
| Vanilla tuned MuonH, seed 0 | 3.276420 | [validation.jsonl](validation.jsonl) · [run log](logs/aba9e707-2682-4aef-82b7-5d2db20d436b.txt) · [comparison.csv](comparison.csv) |

No `result.json` or `config.json` was saved for this run; settings come from the executed trainer, which matches the code logged in the run log.

## Files

- [train.py](train.py), [training.log](training.log), [validation.jsonl](validation.jsonl), [initial.json](initial.json), [dataset.json](dataset.json), [comparison.csv](comparison.csv), [comparison.png](comparison.png)

## Original notes

| Seed-zero run | Final validation loss |
|---|---:|
| Input-only MuonH | 3.274692 |
| Vanilla tuned MuonH | 3.276420 |
| Tuned Muon | 3.278141 |

![Seed-zero validation losses from update 125 and over the final 550 updates](comparison.png)

Both MuonH runs used a matrix learning rate of 0.018 with linear decay over all 3,250 updates and momentum of 0.95. AdamW used learning rates of 0.910 for embeddings, 0.0064 for the output head, and 0.0195 for one-dimensional parameters, with 85% cooldown, betas of 0.8 and 0.95, epsilon of 1e-10, and weight decay of 0.001. Both processed 524,288 FineWeb tokens per update on four H100s. All 173 initial parameter tensors and the first training and validation batch fingerprints matched across the two MuonH runs on all four GPUs. The tuned Muon curve comes from its own seed-zero recipe.

[Upstream MuonH recipe](https://github.com/KellerJordan/modded-nanogpt/pull/324) · [Executed trainer](train.py) · [Training log](training.log) · [Losses at all 27 evaluations](comparison.csv) · [Input-only whitening settings](../input-only-full/inner/config.json)
