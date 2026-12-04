# MuonH measurement run + one-sided retention (`retro01`)

**What this run changes:** the parent run is plain Track 3 MuonH with nothing changed in training; it only records, per weight matrix, how much the gradient, the Muon step and a lag-1 "hypergradient" point along the weight itself (radially). The `retro01/` sub-run is the leaky-hyperball retention rule (see [`../leaky-retro/README.md`](../leaky-retro/README.md)) with the keep-fraction restricted to $`\lambda \in [0, 1]`$.

## Update rule

### Parent run: plain MuonH (training unchanged)

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\, G_t \\
U_t &= \operatorname{msign}\!\left((1-\mu)\, G_t + \mu M_t\right) \\
X_t &= W_t - \eta_t\, r\, \frac{U_t}{\lVert U_t\rVert_F} \\
W_{t+1} &= r\,\frac{X_t}{\lVert X_t\rVert_F}
\end{aligned}
```

Source: `train_measure.py:L195-L200` (Muon direction), `train_measure.py:L202-L211` (sphere step), `train_measure.py:L236-L276` (optimizer step incl. measurements).

Measured (not used in training), per matrix, with $`\hat W = W_t / r`$:

```math
\begin{aligned}
\cos_{gR} &= \frac{\langle G_t, W_t\rangle}{\lVert G_t\rVert_F\, r}, \qquad
\cos_{uR} = \frac{\langle U_t, W_t\rangle}{\lVert U_t\rVert_F\, r} \\
c_t &= \frac{\lVert X_t\rVert_F}{r} - 1, \qquad c^{\text{first}}_t = -\eta_t \cos_{uR} \\
H_t &= a_{t-1}\, P_{\hat W_{t-1}}\!\left(P_{\hat W_t}(G_t)\right) - G_t, \qquad a_{t-1} = \frac{r}{\lVert X_{t-1}\rVert_F}, \qquad P_{\hat V}(A) = A - \langle A, \hat V\rangle \hat V
\end{aligned}
```

and it logs $`\lvert\langle H_t, \hat W_t\rangle\rvert / \lVert H_t\rVert_F`$ and $`\lVert H_t\rVert_F / \lVert G_t\rVert_F`$ (`train_measure.py:L213-L221`, `train_measure.py:L248-L273`).

### `retro01` sub-run: retention with λ ∈ [0, 1]

Same rule as [`../leaky-retro/README.md`](../leaky-retro/README.md), run with `train_leaky.py` (code snapshot in `retro01/55cd25cc-….txt`; that snapshot is the earlier version without `EMA_BETA`/`C_BETA`/`LEAK_START`, i.e. $`\beta_h = 0`$, $`c_\beta = 1`$, $`t_0 = 0`$):

```math
\begin{aligned}
\lambda_t &= \operatorname{clip}\!\left(-\eta_h\, \operatorname{sign}(c_{t-1})\,\frac{\langle G_t, R_t\rangle}{\lVert G_t\rVert_F\, r},\ 0,\ 1\right) \\
C_{t+1} &= C_t + \lambda_t\, c_{t-1}\, R_t, \qquad W_{t+1} = R_{t+1} + C_{t+1}
\end{aligned}
```

with $`R_{t+1}`$, $`c_t`$ from the plain MuonH step on $`R_t`$ above. Source: `../leaky-retro/train_leaky.py:L250-L293`.

| Symbol | Meaning |
|---|---|
| $`W_t`$ | a hidden weight matrix (the one the model uses) |
| $`G_t`$ | its gradient on this batch |
| $`M_t`$, $`\mu`$ | momentum buffer and its decay (0.95) |
| $`\operatorname{msign}`$ | "matrix sign": set every singular value to 1 (12 Newton–Schulz iterations) |
| $`r`$ | the matrix's fixed Frobenius norm (size), set at init |
| $`\eta_t`$ | MuonH learning rate $`0.018\,(1 - t/T)`$ |
| $`c_t`$ | how much the step lengthened the matrix before it was squashed back to size $`r`$ |
| $`H_t`$ | lag-1 hypergradient: how this batch's loss would change if the last step had moved the matrix differently |
| $`P_{\hat V}`$ | removes the part of a matrix that points along $`\hat V`$ |
| $`R_t`$, $`C_t`$ | (retro01) sphere part and kept-residual store, $`W = R + C`$ |
| $`\eta_h`$, $`\lambda_t`$ | (retro01) gain 100, and kept fraction of last residual |

## Settings

Track 3 MuonH recipe: 12-layer, 768-wide GPT, 3,325 steps, 524,288 tokens/step, MuonH lr 0.018 (linear decay to 0 over the run), μ = 0.95, AdamW for embed/head/scalars. 8 × H100 80GB (from the `.txt` logs). Parent log header: `seed:0`. `retro01` log header: `seed:0 mode:retro eta_h:100.0 lam_min:0.0 lam_max:1.0 lam_fixed:None`.

## Results

| Run | Validation loss (update 3325) | Files |
|---|---|---|
| Plain MuonH + radial measurements, seed 0 | 3.27995 | [`run.log.gz`](run.log.gz) |
| One-sided retention λ ∈ [0, 1] (`train_leaky.py`), seed 0 | 3.28880 | [`retro01/`](retro01/) |

One-sided retention is about 0.009 worse than plain MuonH (single seed).

## Files

- [`train_measure.py`](train_measure.py) — measurement-only MuonH trainer (parent run).
- [`run.log.gz`](run.log.gz), [`48238244-d255-4b62-bf6e-87c51fdcce45.txt`](48238244-d255-4b62-bf6e-87c51fdcce45.txt) — parent console log and rank-0 log with code snapshot.
- [`measurements-01.tar.gz`](measurements-01.tar.gz) — parent per-matrix measurement tensors.
- [`retro01/`](retro01/) — sub-run log, code snapshot, measurements, offline wandb. Its trainer is [`../leaky-retro/train_leaky.py`](../leaky-retro/train_leaky.py).
- [`wandb/`](wandb/) — offline Weights & Biases run of the parent.
