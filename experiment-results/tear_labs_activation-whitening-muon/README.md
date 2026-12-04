# Activation-whitening Muon / bilateral K-FAC-Muon on Track 3 (Tear Labs)

**Source: Tear Labs (tear-labs/vn-nanogpt-speedrun)** — code in [`../tear_labs_source/`](../tear_labs_source/) (see its [README](../tear_labs_source/README.md) and the research note [`whitening-note.pdf`](../tear_labs_source/whitening-note.pdf)).

**What this run changes:** relative to the Track 3 PR #323 Muon baseline, each hidden matrix's gradient is multiplied on the right by an inverse power of the *input-activation covariance* ("ActWhiten"), and optionally on the left by an inverse power of a *gradient covariance* ("bilateral"), before momentum and Newton–Schulz. The loss and model are unchanged.

## Update rule

For a Muon matrix W ∈ ℝ^{m×n} whose layer input is X (rows = tokens):

```math
\begin{aligned}
&\text{refresh updates } ((t+1) \bmod r = 0)\text{:} \\
\hat A &= \frac{1}{N} X^{\top} X \quad (\text{this update's tokens, averaged over micro-batches and GPUs}) \\
A &\leftarrow (1-\beta)\,A + \beta\,\hat A \\
P_R &= \left(A + \delta\,\tfrac{\operatorname{tr} A}{n}\, I\right)^{-p} \\
&\text{every update, only if } p_L > 0\text{:} \\
\hat G_t &= G_t / \lVert G_t \rVert_F, \qquad L \leftarrow (1-\beta)\,L + \beta\,\hat G_t \hat G_t^{\top} \\
P_L &= \left(L + \delta\,\tfrac{\operatorname{tr} L}{m}\, I\right)^{-p_L} \quad (\text{recomputed on refresh updates only}) \\
&\text{every update:} \\
\tilde G_t &= P_L\, G_t\, P_R \\
M_t &= \mu M_{t-1} + (1-\mu)\,\tilde G_t \\
U_t &= \mu M_t + (1-\mu)\,\tilde G_t \\
W_{t+1} &= (1 - \eta_t \lambda)\,W_t - \eta_t \sqrt{\max(1, m/n)}\;\operatorname{msign}(U_t)
\end{aligned}
```

The baseline is the same rule with P_L = P_R = I.

Source (all in `../tear_labs_source/track3_train.py`):
- activation statistics: `accum_xtx_` `L69-L81`; which layers are hooked `L372-L405`; hooks only on refresh updates `L984-L988`
- initialisation (A = 0.001·I, P_R = I until first refresh) `L488-L524`; refresh of A and P_R `L529-L565`; applying P_R `L567-L584`
- left factor L, P_L `L586-L648`; order of operations in `Muon.step` `L714-L742`
- Muon momentum / Nesterov / msign `L412-L434`; LR schedule η_t `L909-L920`; per-module LR `L872-L883`; flags `L767-L775`

| Symbol | Meaning |
|---|---|
| G_t | raw gradient of W this update (summed over 4 GPUs) |
| X, N | layer inputs this update and number of tokens in them |
| A | running average (EMA) of the input-activation covariance — which input directions carry most energy |
| P_R | right preconditioner: shrinks gradient along high-energy input directions, boosts low-energy ones |
| L, P_L | EMA of the normalized gradient outer product and the left preconditioner built from it |
| p, p_L | `precond_power`, `left_power` — how strongly to whiten (1 = full inverse, 0.5 = inverse square root, 0.25 = inverse fourth root, 0 = off) |
| δ | `precond_damping`: adds δ × (average eigenvalue) to every eigenvalue so tiny directions are not blown up |
| β | `precond_ema`: EMA weight for each new estimate |
| r | `refresh_interval`: how many updates between recomputing A and the matrix powers |
| μ | Muon momentum, 0.95 |
| η_t, λ | learning rate (constant for 30% of training then linear decay to 0) and weight decay (`muon_wd`) |
| msign | "matrix sign": keeps the singular vectors of U and sets all singular values to ≈1 (12 Newton–Schulz iterations, coefficients 2, −1.5, 0.5) |

Details from the code:
- q, k, v share one A (same input). `mlp.proj` (input 3,072) uses a block-diagonal A of four 768×768 blocks; `mlp.fc` (3,072×768) uses a block-diagonal L of four 768×768 blocks.
- p = 1 uses a Cholesky inverse (falls back to I if Cholesky fails); other p use an eigendecomposition.
- `precond_center=True` subtracts the token mean from X before forming X^⊤X.
- `per_module_lr=True` scales Muon LR by 0.8 (q,k,v), 1.0 (attn.proj), 1.2 (mlp.fc, mlp.proj).
- `actwhiten_vn` mode additionally adds the Von Neumann entropy loss from [`../tear_labs_vn-entropy-loss/`](../tear_labs_vn-entropy-loss/README.md).

Note: the stats used at a refresh update come from that same update's forward pass, so P_R is refreshed in the same step that it is applied (not strictly lagging).

Note: the research note (`whitening-note.typ:L68-L72`) says the EMAs are maintained "every R = 32 steps". In the code A is updated only on refresh updates, but L is updated **every** update; only P_L is recomputed every r.

Note: the name "K-FAC" is loose — the left factor is the weight-gradient outer product Ĝ Ĝ^⊤ (Shampoo-style), not K-FAC's output-gradient covariance. The note itself lists the "true K-FAC left factor" as future work (`whitening-note.typ:L108`).

## Settings

Track 3 (PR #323 baseline harness): 12-layer, d = 768, 4×H100, 524,288 tokens per update, 3,250 updates (≈1.70B tokens), validation on 10,485,760 tokens. Muon lr 0.025, wd 0.05, μ = 0.95; AdamW for embeddings / head / scalars unchanged; cooldown fraction 0.7. Seed 1337 unless stated.

## Results

"↓3.28 at" = first validation update with loss ≤ 3.28 (Track 3 target). "n/r" = flag not present in that run's `config` (the run predates the flag; the current code default is p = 1.0, p_L = 0, per-module LR off). For `baseline` runs the preconditioner flags are inactive and shown as "—".

| Run | Mode | muon_lr | muon_wd | p | p_L | δ | r | β | per-mod LR | Updates / seed | Final val loss | ↓3.28 at | File |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PR #323 baseline | baseline | 0.025 | 0.05 | — | — | — | — | — | n/r | 3250 / 1337 | 3.277611 | 3200 | [json](runs/full/t3-konstmish-base.json) |
| ActWhiten full inverse | actwhiten | 0.025 | 0.05 | n/r | n/r | 0.2 | 32 | 0.05 | n/r | 3250 / 1337 | 3.276601 | 3200 | [json](runs/full/t3-konstmish-actwhiten-r32.json) |
| ActWhiten, centered A | actwhiten | 0.025 | 0.05 | n/r | n/r | 0.2 | 32 | 0.05 | n/r | 3250 / 1337 | 3.276868 | 3200 | [json](runs/full/t3-konstmish-actwhiten-ctr-r32.json) |
| ActWhiten (centered) + VN λ₀=1e-2 | actwhiten_vn | 0.025 | 0.05 | n/r | n/r | 0.2 | 32 | 0.05 | n/r | 3250 / 1337 | 3.280204 | never | [json](runs/full/t3-konstmish-actwhiten-plus-vn.json) |
| Baseline, lr 0.035 | baseline | 0.035 | 0.05 | — | — | — | — | — | n/r | 3250 / 1337 | 3.281778 | never | [json](runs/lr_sweep/t3-base-lr035.json) |
| ActWhiten p=1, lr 0.035 | actwhiten | 0.035 | 0.05 | 1.0 | n/r | 0.2 | 32 | 0.05 | n/r | 3250 / 1337 | 3.281002 | never | [json](runs/lr_sweep/t3-actwhiten-lr035-p1.json) |
| ActWhiten p=0.5, lr 0.035 | actwhiten | 0.035 | 0.05 | 0.5 | n/r | 0.2 | 32 | 0.05 | n/r | 3250 / 1337 | 3.280125 | never | [json](runs/lr_sweep/t3-actwhiten-lr035-p05.json) |
| ActWhiten p=1, lr 0.045 | actwhiten | 0.045 | 0.05 | 1.0 | n/r | 0.2 | 32 | 0.05 | n/r | 3250 / 1337 | 3.283897 | never | [json](runs/lr_sweep/t3-actwhiten-lr045-p1.json) |
| ActWhiten p=1, lr 0.035, r16 δ0.1 | actwhiten | 0.035 | 0.04 | 1.0 | n/r | 0.1 | 16 | 0.1 | n/r | 3250 / 1337 | 3.277472 | 3200 | [json](runs/lr_sweep/t3-actwhiten-lr035-r16-d01.json) |
| ActWhiten p=0.5, r32 δ0.2 | actwhiten | 0.025 | 0.05 | 0.5 | n/r | 0.2 | 32 | 0.05 | n/r | 3250 / 1337 | 3.276590 | 3200 | [json](runs/p05_sweetspot/t3-actwhiten-lr025-p05-r32-d02.json) |
| ActWhiten p=0.5, r16 δ0.1 | actwhiten | 0.025 | 0.05 | 0.5 | n/r | 0.1 | 16 | 0.1 | n/r | 3250 / 1337 | 3.278747 | 3225 | [json](runs/p05_sweetspot/t3-actwhiten-lr025-p05-r16-d01.json) |
| ActWhiten p=0.25, r16 δ0.1 | actwhiten | 0.025 | 0.05 | 0.25 | n/r | 0.1 | 16 | 0.1 | n/r | 3250 / 1337 | 3.277924 | 3225 | [json](runs/p05_sweetspot/t3-actwhiten-lr025-p025-r16-d01.json) |
| ActWhiten p=0.5, lr 0.03 wd 0.042, r16 | actwhiten | 0.030 | 0.042 | 0.5 | n/r | 0.1 | 16 | 0.1 | n/r | 3250 / 1337 | 3.277974 | 3225 | [json](runs/p05_sweetspot/t3-actwhiten-lr030-wd042-p05-r16.json) |
| ActWhiten p=0.5, δ0.4 | actwhiten | 0.025 | 0.05 | 0.5 | 0 | 0.4 | 32 | 0.05 | off | 3250 / 1337 | 3.276819 | 3200 | [json](runs/kfac_and_damp/t3-actwhiten-p05-r32-d04.json) |
| ActWhiten p=0.5 + per-module LR | actwhiten | 0.025 | 0.05 | 0.5 | 0 | 0.2 | 32 | 0.05 | on | 3250 / 1337 | 3.274678 | 3175 | [json](runs/kfac_and_damp/t3-actwhiten-p05-r32-permod.json) |
| Bilateral (¼, ¼) | actwhiten | 0.025 | 0.05 | 0.25 | 0.25 | 0.2 | 32 | 0.05 | off | 3250 / 1337 | 3.275830 | 3175 | [json](runs/kfac_and_damp/t3-bilateral-L025-A025-r32.json) |
| Bilateral (½, ½) | actwhiten | 0.025 | 0.05 | 0.5 | 0.5 | 0.2 | 32 | 0.05 | off | 3250 / 1337 | 3.276831 | 3200 | [json](runs/kfac_and_damp/t3-bilateral-L05-A05-r32.json) |
| Baseline + per-module LR | baseline | 0.025 | 0.05 | — | — | — | — | — | on | 3250 / 1337 | 3.274919 | 3175 | [json](runs/bilateral_permod/t3-base-permod.json) |
| **Bilateral (¼, ¼) + per-module LR** | actwhiten | 0.025 | 0.05 | 0.25 | 0.25 | 0.2 | 32 | 0.05 | on | 3250 / 1337 | **3.272929** | 3150 | [json](runs/bilateral_permod/t3-bilateral-L025-A025-permod.json) |
| Bilateral (¼, ¼) + per-module LR, short | actwhiten | 0.025 | 0.05 | 0.25 | 0.25 | 0.2 | 32 | 0.05 | on | **3175** / 1337 | 3.276754 | 3125 | [json](runs/bilateral_permod/t3-bilateral-permod-3175-s1337.json) |
| Bilateral (¼, ¼) + per-module LR, short | actwhiten | 0.025 | 0.05 | 0.25 | 0.25 | 0.2 | 32 | 0.05 | on | **3175** / 42 | 3.276517 | 3125 | [json](runs/bilateral_permod/t3-bilateral-permod-3175-s42.json) |

Final validation loss is at the last update (3,250, or 3,175 for the two short runs). Every row is a single seed; only the 3,175-update bilateral arm has two seeds (mean 3.276636).

**Reading:** ActWhiten alone is within ≈0.001 of the baseline at lr 0.025 and hurts at higher LR. The best arm (bilateral ¼/¼ + per-module LR, 3.272929) is −0.0020 vs. its own per-module-LR baseline (3.274919) and −0.0047 vs. the plain baseline; at 3,175 updates it still finishes below 3.28 on both seeds.

## Files

- `runs/full/` — baseline, ActWhiten, centered ActWhiten, ActWhiten+VN
- `runs/lr_sweep/` — higher Muon LR for baseline and ActWhiten
- `runs/p05_sweetspot/` — fractional powers p = 0.5 / 0.25, faster refresh
- `runs/kfac_and_damp/` — damping 0.4, per-module LR, bilateral (¼,¼) and (½,½)
- `runs/bilateral_permod/` — per-module-LR baseline, bilateral + per-module LR at 3,250, and the two 3,175-update seeds
- Each JSON: `config` (all CLI args), `summary` (`final_val_loss`, `best_val_loss`, `total_train_time_s`, `crossed_328`), `history` (validation curve)
- Code: [`../tear_labs_source/track3_train.py`](../tear_labs_source/track3_train.py), launcher [`../tear_labs_source/modal_track3.py`](../tear_labs_source/modal_track3.py)
