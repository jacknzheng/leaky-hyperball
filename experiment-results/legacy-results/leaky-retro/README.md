# Leaky Hyperball: retroactive residual retention (MuonH, Track 3)

**What this run changes:** MuonH keeps every hidden weight matrix on a sphere of fixed size, and each step throws away a small "length change" (the residual). Here the next batch's gradient decides, per matrix, how much of that thrown-away residual to keep in a separate store $`C`$, so the weight the model uses is $`W = R + C`$ (sphere part plus store). The baseline is plain MuonH (the `baseline_lam0` run, which keeps nothing).

## Update rule

For one hidden weight matrix with $`m`$ rows and $`n`$ columns, at step $`t`$:

```math
\begin{aligned}
s_t &= \operatorname{sign}(c_{t-1})\,\frac{\langle G_t, R_t\rangle}{\lVert G_t\rVert_F\, r} \\
h_t &= \beta_h\, h_{t-1} + (1-\beta_h)\, s_t \\
\lambda_t &= \mathbb{1}[t \ge t_0]\cdot \operatorname{clip}\!\left(-\eta_h\, h_t,\ \lambda_{\min},\ \lambda_{\max}\right) \\
M_t &= \mu M_{t-1} + (1-\mu)\, G_t \\
U_t &= \operatorname{msign}\!\left((1-\mu)\, G_t + \mu M_t\right) \\
X_t &= R_t - \eta_t\, r\, \frac{U_t}{\lVert U_t\rVert_F} \\
R_{t+1} &= r\,\frac{X_t}{\lVert X_t\rVert_F}, \qquad c_t = \frac{\lVert X_t\rVert_F}{r} - 1 \\
C_{t+1} &= c_\beta\, C_t + \lambda_t\, c_{t-1}\, R_t \\
W_{t+1} &= R_{t+1} + C_{t+1}
\end{aligned}
```

Source: `train_leaky.py:L201-L206` (Muon direction), `train_leaky.py:L250-L293` (MuonH step with retention), `train_leaky.py:L481-L482` (start step $`t_0`$), `train_leaky.py:L405-L415` (learning-rate schedule).

The residual the previous step threw away is $`E_{t-1} = X_{t-1} - R_t = c_{t-1} R_t`$, so $`s_t`$ is the cosine between this batch's gradient and that residual. If $`s_t < 0`$, adding the residual back would lower the loss, so $`\lambda_t > 0`$. With $`\lambda \equiv 0`$ the rule is exactly plain MuonH. Equivalent code form: $`W_{t+1} = c_\beta W_t + (1-c_\beta) R_t + \lambda_t c_{t-1} R_t + (R_{t+1} - R_t)`$.

| Symbol | Meaning |
|---|---|
| $`W_t`$ | the weight matrix the model actually uses |
| $`R_t`$ | the part of the weight that lives on the sphere (its size never changes) |
| $`C_t`$ | the "store" of kept residuals; starts at zero |
| $`r`$ | the fixed size (Frobenius norm, i.e. square root of the sum of squared entries) of $`R`$, set at initialisation |
| $`G_t`$ | the gradient of the loss with respect to $`W_t`$ on this batch |
| $`M_t`$ | the momentum buffer (running average of gradients) |
| $`\mu`$ | momentum decay, 0.95 |
| $`\operatorname{msign}(A)`$ | "matrix sign": replaces every singular value of $`A`$ by 1 (computed with 12 Newton–Schulz iterations) |
| $`\eta_t`$ | MuonH learning rate at step $`t`$: $`0.018\,(1 - t/T)`$, linear decay to 0 over the whole run |
| $`c_t`$ | how much the length grew this step before being squashed back to the sphere (one number per matrix) |
| $`s_t`$ | cosine (alignment, between −1 and 1) of the gradient with the last residual |
| $`h_t`$ | running average of $`s_t`$ with decay $`\beta_h`$ (`EMA_BETA`) |
| $`\eta_h`$ | gain that turns the cosine into a keep-fraction (`ETA_H`) |
| $`\lambda_t`$ | fraction of the last residual that is kept, clipped to $`[\lambda_{\min}, \lambda_{\max}]`$ |
| $`c_\beta`$ | each step the store $`C`$ is shrunk by this factor (`C_BETA`; 1 = never fades) |
| $`t_0`$ | step before which $`\lambda`$ is forced to 0 (`LEAK_START`) |

Note: `baseline_lam0` and `retro_sym` were run with an earlier version of `train_leaky.py` (code snapshot saved in each run's `.txt` log) that has no `EMA_BETA`, `C_BETA` or `LEAK_START`. That version is identical to the current file with $`\beta_h = 0`$, $`c_\beta = 1`$, $`t_0 = 0`$ (the defaults). `retro_sym_cbeta095_start1110` has no code snapshot; its log header matches the current file.

Note: the docstring says "lam = 1 always is plain Muon with no weight decay". This only holds approximately: the step size is $`\eta_t r`$ (fixed by the sphere), not Muon's own scale, and the residual is added back one step late.

## Settings

Shared (from `train_leaky.py` and the log headers): modded-nanogpt Track 3 MuonH recipe, 12-layer, 768-wide GPT, 3,325 steps, 524,288 tokens per step, MuonH on all hidden 2D matrices (lr 0.018, μ = 0.95, no weight decay), AdamW (betas 0.8/0.95) for embedding (lr 0.3), head (lr 1/320) and scalars (lr 0.01). 8 × H100 80GB (recorded in the `.txt` logs of `baseline_lam0` and `retro_sym`; not recorded for `retro_sym_cbeta095_start1110`). Mode `retro` in every run.

| Run | seed | $`\eta_h`$ | $`\lambda_{\min}`$ | $`\lambda_{\max}`$ | fixed $`\lambda`$ | $`\beta_h`$ | $`c_\beta`$ | $`t_0`$ |
|---|---|---|---|---|---|---|---|---|
| `baseline_lam0/pilot` | 0 | 100 | 0 | 1 | 0 (rule switched off) | 0 | 1 | 0 |
| `retro_sym` | 0 | 100 | −1 | 1 | none | 0 | 1 | 0 |
| `retro_sym_cbeta095_start1110` | 0 | 100 | −1 | 1 | none | 0 | 0.95 | 1110 |

## Results

| Run | Validation loss (update 3325) | Files |
|---|---|---|
| Plain MuonH (λ fixed at 0), seed 0 | 3.27975 | [`baseline_lam0/pilot/`](baseline_lam0/pilot/) |
| Symmetric retention, λ ∈ [−1, 1], seed 0 | 3.28058 | [`retro_sym/`](retro_sym/) |
| Symmetric retention, store fades ×0.95/step, starts at step 1110, seed 0 | 3.28042 | [`retro_sym_cbeta095_start1110/`](retro_sym_cbeta095_start1110/) |

Single seed each; the differences (≤ 0.001) are within typical seed noise. Neither retention variant beats plain MuonH. A one-sided variant (λ ∈ [0, 1]) is in [`../measure_and_retro01/retro01/`](../measure_and_retro01/retro01/).

## Files

- [`train_leaky.py`](train_leaky.py) — the trainer (current version).
- `*/run.log.gz` — full console log: header line with settings, `val_loss` every 125 steps, per-matrix-type measurements (`lam`, `c`, `cos_gE`, `W_norm`, `C_norm`, `dphi`) every 25 steps.
- `*/<uuid>.txt` — rank-0 log file including the exact code snapshot that ran.
- `*/measurements-01.tar.gz` — per-matrix measurement tensors (`*_meas.pt`).
- `*/wandb/` — offline Weights & Biases run.
