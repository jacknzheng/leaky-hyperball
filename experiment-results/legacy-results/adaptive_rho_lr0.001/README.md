# Leaky Hyperball with a self-tuning leak size ρ (MuonH, Track 3)

**What this run changes:** each hidden weight is split as $`W = R + C`$ ($`R`$ on MuonH's fixed-size sphere, $`C`$ unconstrained). Every step a small transfer $`\Delta R`$ is moved from $`C`$ into $`R`$ along the lag-1 hypergradient (the direction the last step "should" have moved), and its size ρ per matrix tunes itself: ρ grows when consecutive hypergradients agree and shrinks when they disagree. Baseline: plain MuonH (ρ = 0), e.g. [`../measure_and_retro01/`](../measure_and_retro01/) (3.27995) or [`../leaky-retro/baseline_lam0/pilot/`](../leaky-retro/baseline_lam0/pilot/) (3.27975).

## Update rule

For one hidden matrix at step $`t`$ (with $`\hat R_t = R_t / r`$ and $`P_{\hat V}(A) = A - \langle A, \hat V\rangle \hat V`$):

```math
\begin{aligned}
H_t &= a_{t-1}\, P_{\hat Y_{t-1}}\!\left(P_{\hat R_t}(G_t)\right) - G_t, \qquad D_t = \frac{H_t}{\lVert H_t\rVert_F} \\
\rho_t &= \operatorname{clip}\!\left(\rho_{t-1} + \eta_\rho\, \mathbb{1}[t \ge \max(t_0, 1)]\, \langle D_t, D_{t-1}\rangle,\ 0,\ \rho_{\max}\right) \\
M_t &= \mu M_{t-1} + (1-\mu)\, G_t, \qquad U_t = \operatorname{msign}\!\left((1-\mu)\, G_t + \mu M_t\right) \\
K_t &= \eta_t\, r\, \frac{U_t}{\lVert U_t\rVert_F}, \qquad b_t = \left\lVert R_t - r\,\frac{R_t - K_t}{\lVert R_t - K_t\rVert_F}\right\rVert_F \\
\Delta R_t &= -\rho_t\, b_t\, D_t \\
Y_t &= r\,\frac{R_t + \Delta R_t}{\lVert R_t + \Delta R_t\rVert_F}, \qquad X_t = Y_t - K_t \\
R_{t+1} &= r\,\frac{X_t}{\lVert X_t\rVert_F}, \qquad C_{t+1} = C_t - \Delta R_t, \qquad W_{t+1} = R_{t+1} + C_{t+1} \\
a_t &= \frac{r}{\lVert R_t + \Delta R_t\rVert_F}\cdot\frac{r}{\lVert X_t\rVert_F}, \qquad \hat Y_t = Y_t / r
\end{aligned}
```

Source: `train_adaptive_rho.py:L201-L206` (Muon direction), `train_adaptive_rho.py:L276-L281` (hypergradient), `train_adaptive_rho.py:L283-L286` (ρ update), `train_adaptive_rho.py:L288-L301` (transfer + MuonH step), `train_adaptive_rho.py:L495-L496` (ρ frozen on step 0). Initial state: $`C = 0`$, $`\rho = 0`$, $`a = 1`$, $`D = 0`$, $`\hat Y = W_0 / \lVert W_0\rVert_F`$.

The code computes $`H_t`$ in the expanded form $`(a-1)G - a\left(g_R \hat R + \langle G - g_R \hat R, \hat Y\rangle \hat Y\right)`$ with $`g_R = \langle G, \hat R\rangle`$, which equals the line above.

| Symbol | Meaning |
|---|---|
| $`W_t`$ | weight the model uses, $`= R_t + C_t`$ |
| $`R_t`$ | sphere part; its Frobenius norm (size) is always $`r`$ |
| $`C_t`$ | unconstrained part; starts at zero |
| $`G_t`$ | gradient of this batch's loss w.r.t. $`W_t`$ |
| $`H_t`$, $`D_t`$ | lag-1 hypergradient (how the loss would change if the last transfer had been different) and its unit-length version |
| $`a_t`$ | product of the two "squash back to size $`r`$" factors of the last step |
| $`\rho_t`$ | leak size, as a fraction of a plain MuonH step's length; kept in $`[0, \rho_{\max}]`$ |
| $`\eta_\rho`$ | how fast ρ moves (`RHO_LR` = 0.001) |
| $`K_t`$ | the plain MuonH step |
| $`b_t`$ | how far a plain MuonH step would move $`R`$ |
| $`M_t`$, $`\mu`$ | momentum buffer, decay 0.95 |
| $`\operatorname{msign}`$ | "matrix sign": every singular value set to 1 (12 Newton–Schulz iterations) |
| $`\eta_t`$ | MuonH learning rate $`0.018\,(1 - t/T)`$, $`T = 3325`$ |
| $`t_0`$ | step before which ρ is frozen (`LEAK_START` = 0) |

Note: the file's docstring (`train_adaptive_rho.py:L1-L24`) is a stale copy of `train_leaky.py`'s (it names the file `train_leaky.py` and describes the retroactive-residual rule with `ETA_H`/`LAM_*`). The code itself implements the adaptive-ρ rule above; the correct description is in the comment block at `train_adaptive_rho.py:L224-L237`.

## Settings

Log header: `seed:0 rho_lr:0.001 rho_max:1.0 rho_fixed:None leak_start:0`. Track 3 MuonH recipe: 12-layer, 768-wide GPT, 3,325 steps, 524,288 tokens/step, MuonH lr 0.018 linear decay to 0, μ = 0.95, no weight decay; AdamW for embed (0.3), head (1/320), scalars (0.01). GPU type not recorded in the saved log (no `.txt` snapshot).

## Results

| Run | Validation loss (update 3325) | Files |
|---|---|---|
| Adaptive leak ρ (ρ_lr = 0.001, ρ ∈ [0, 1]), seed 0 | 3.27957 | [`run.log.gz`](run.log.gz) |

Equal to plain MuonH within noise (3.27975 / 3.27995 for the two plain-MuonH runs above; single seed).

## Files

- [`train_adaptive_rho.py`](train_adaptive_rho.py) — trainer.
- [`run.log.gz`](run.log.gz) — console log: settings header, `val_loss` every 125 steps, per-matrix-type measurements (`rho`, `cos_hh`, `abs_cos_hh`, `abs_cos_hgR`, `hg_rel`, `W_norm`, `C_norm`, `dphi`) every 25 steps.
