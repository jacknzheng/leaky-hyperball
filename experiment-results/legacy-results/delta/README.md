# Delta-rule momentum for Muon (Track 3)

**What this run changes:** starting at step 800, Muon's momentum buffer $`\Phi`$ is updated with a "delta rule": besides the usual decay-and-add, it subtracts $`\alpha\,\Phi\Sigma`$, i.e. it forgets whatever it already says about the input directions this layer saw on this batch. Two placements are tested: `outer` (msign applied after the buffer, like normal Muon) and `inner` (msign applied to each gradient before it enters the buffer). Before step 800 both runs are plain Track 3 Muon; there is no plain-Muon baseline run in this folder.

## Update rule

Steps $`t <`$ 800 (plain Muon), for one hidden matrix with $`m`$ rows (outputs) and $`n`$ columns (inputs):

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\, G_t \\
U_t &= \sqrt{\max(1, m/n)}\;\operatorname{msign}\!\left((1-\mu)\, G_t + \mu M_t\right) \\
W_{t+1} &= (1 - \eta_t \lambda_{\text{wd}})\, W_t - \eta_t\, U_t
\end{aligned}
```

Steps $`t \ge`$ 800, with the input tally

```math
\Sigma_t = \operatorname{mean}_{\text{microbatch, rank}}\ \frac{1}{N}\sum_{i=1}^{N} \hat x_i \hat x_i^{\top}, \qquad \hat x_i = \frac{x_i}{\lVert x_i\rVert}
```

**`outer`** ($`\Phi`$ continues from $`M`$, no conversion):

```math
\begin{aligned}
\Phi_t &= \mu\, \Phi_{t-1} + (1-\mu)\, G_t - \alpha\, \Phi_{t-1} \Sigma_t \\
U_t &= \sqrt{\max(1, m/n)}\;\operatorname{msign}\!\left((1-\mu)\, G_t + \mu\, \Phi_t\right)
\end{aligned}
```

**`inner`** (at $`t = 800`$ the buffer is converted once: $`\Phi_{799} \leftarrow \operatorname{msign}(M_{799})`$):

```math
\begin{aligned}
O_t &= \operatorname{msign}(G_t) \\
\Phi_t &= \mu\, \Phi_{t-1} + (1-\mu)\, O_t - \alpha\, \Phi_{t-1} \Sigma_t \\
V_t &= (1-\mu)\, O_t + \mu\, \Phi_t, \qquad U_t = \sqrt{m}\, \frac{V_t}{\lVert V_t\rVert_F}
\end{aligned}
```

and in both modes $`W_{t+1} = (1 - \eta_t \lambda_{\text{wd}})\, W_t - \eta_t\, U_t`$.

Source: `train_delta.py:L232-L238` (plain Muon direction), `train_delta.py:L245-L256` (delta-rule update), `train_delta.py:L280-L309` (optimizer step, buffer conversion, weight decay), `train_delta.py:L82-L89` and `train_delta.py:L488-L500` (input tally $`\Sigma`$, averaged over microbatches and ranks), `train_delta.py:L479-L504` (switch at `DELTA_START`), `train_delta.py:L416-L423` (lr schedule).

Note: $`\sqrt{m}`$ is the Frobenius norm a Muon step has when $`m \le n`$ and also when $`m > n`$ (because of the $`\sqrt{\max(1, m/n)}`$ factor), so `inner` steps are rescaled to plain-Muon size.

| Symbol | Meaning |
|---|---|
| $`W_t`$ | a hidden weight matrix (rows = outputs, columns = inputs) |
| $`G_t`$ | its gradient on this batch |
| $`M_t`$, $`\Phi_t`$ | momentum buffer (called $`\Phi`$ once the delta rule is on) |
| $`\mu`$ | momentum decay, 0.95 |
| $`\alpha`$ | delta-rule strength (`ALPHA` = 0.5); $`\alpha = 0`$ in `outer` mode is exactly plain Muon |
| $`x_i`$ | the input vector (one token) going into this layer; q, k, v share one tally |
| $`\Sigma_t`$ | average over this step's tokens of $`\hat x \hat x^{\top}`$ — which input directions were seen; its eigenvalues sum to 1 |
| $`\operatorname{msign}`$ | "matrix sign": every singular value set to 1 (Newton–Schulz iterations) |
| $`\eta_t`$ | Muon learning rate: 0.025, constant for the first 30 % of training, then linear decay to 0 (cooldown fraction 0.7) |
| $`\lambda_{\text{wd}}`$ | weight decay, 0.05 |

## Settings

Log headers: `seed:0 mode:inner alpha:0.5 delta_start:800` and `seed:0 mode:outer alpha:0.5 delta_start:800`. Track 3 tuned Muon baseline (`train_gpt_simple.py`): 12-layer, 768-wide GPT, 3,250 steps, 524,288 tokens/step, Muon lr 0.025, wd 0.05, μ = 0.95 on all block matrices; AdamW (betas 0.8/0.95, wd 0.001) for embed (0.7), head (0.004), scalars (0.015). 8 × H100 80GB (from the `.txt` logs).

## Results

| Run | Validation loss (update 3250) | Files |
|---|---|---|
| Delta-rule momentum, msign inside buffer (`inner`, α = 0.5, from step 800), seed 0 | 3.29453 | [`delta_inner_a0.5_s0/`](delta_inner_a0.5_s0/) |
| Delta-rule momentum, msign after buffer (`outer`, α = 0.5, from step 800), seed 0 | 3.27892 | [`delta_outer_a0.5_s0/`](delta_outer_a0.5_s0/) |

`outer` is 0.016 better than `inner`. No matched plain-Muon run is stored here, so neither can be judged against the baseline from this folder alone.

## Files

- [`train_delta.py`](train_delta.py) — trainer (identical to the code snapshots in both `.txt` logs).
- `*/run.log.gz` — console log: settings header, `val_loss` every 125 steps (every 25 in the last part of the run), per-matrix-type measurements (`w_norm`, `u_norm`, `u_cos`, `dy`, `y_norm`) every 25 steps.
- `*/<uuid>.txt` — rank-0 log with code snapshot.
- `*/measurements-01.tar.gz` — per-matrix measurement tensors.
