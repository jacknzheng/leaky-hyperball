# WhitenNorm: RMSNorm + learnable lagging-EMA whitening (Tear Labs)

**Source: Tear Labs (tear-labs/vn-nanogpt-speedrun)** — code in [`../tear_labs_source/`](../tear_labs_source/) (see its [README](../tear_labs_source/README.md) and the research note [`whitening-note.pdf`](../tear_labs_source/whitening-note.pdf)).

**What this run changes:** the optimizer and loss are the baseline's; the *architecture* changes. Each pre-attention and/or pre-MLP RMSNorm is replaced by "WhitenNorm": the RMSNorm output is blended with a whitened copy of itself, with a learnable blend strength α. When the whitening matrix is refreshed, the downstream weights are rewritten so the network's output does not jump.

## Forward rule

```math
\begin{aligned}
u &= \operatorname{RMSNorm}(x;\, g) \\
a &= \operatorname{sigmoid}(\theta_\alpha) \\
M &= (1-a)\,I + a\,P \\
y &= u\,M = (1-a)\,u + a\,u\,P
\end{aligned}
```

Refresh, every R = 32 steps while step ≤ 0.85·T (after that P is frozen), run after the optimizer step:

```math
\begin{aligned}
\hat C &= \frac{1}{n}\,U^{\top} U \quad (u \text{ from up to 4,096 tokens per micro-batch, averaged over micro-batches}) \\
C &\leftarrow (1-\beta)\,C + \beta\,\hat C \quad (\text{first refresh: } C = \hat C) \\
P_{\text{raw}} &= \left(C + \gamma\,\tfrac{\operatorname{tr} C}{d}\, I\right)^{-p} \\
P_{\text{new}} &= c\,P_{\text{raw}}, \qquad c = \sqrt{\frac{\operatorname{tr} C}{\operatorname{tr}\!\left(P_{\text{raw}}\, C\, P_{\text{raw}}\right)}} \\
M_{\text{old}} &= (1-a)\,I + a\,P_{\text{old}}, \qquad M_{\text{new}} = (1-a)\,I + a\,P_{\text{new}} \\
W &\leftarrow W\, M_{\text{old}}\, M_{\text{new}}^{-1} \quad (\text{only if compensation is on}) \\
B &\leftarrow B\, M_{\text{old}}^{-1}\, M_{\text{new}} \quad (\text{Muon momentum buffer of } W)
\end{aligned}
```

Source (all in `../tear_labs_source/whitennorm.py`):
- WhitenNorm forward `L77-L81`; covariance hook `L39-L50`; refresh + compensation `L83-L142`
- placement (`wn_where` = both / attn / mlp) and which W are compensated (q, k, v after the attention norm; mlp.fc after the MLP norm) `L209-L220`, `L270-L279`
- refresh schedule and freeze `L411-L448`; optimizers (α trained by AdamW lr 0.05, wd 0) `L355-L370`; config defaults `L331-L349`

| Symbol | Meaning |
|---|---|
| x, u | input to the norm, and its RMS-normalized version (g = learnable per-channel gains) |
| θ_α, a | learnable logit and the blend strength a ∈ (0, 1); a = 0 is plain RMSNorm, a = 1 is fully whitened |
| P | whitening matrix: inverse p-th power of the (damped) activation covariance |
| C | lagging EMA of the covariance of u (β = `wn_ema_alpha` = 0.05) |
| γ | damping `wn_damping` = 0.2 (adds γ × average eigenvalue) |
| p | `wn_power`: 0.5 = inverse square root (full whitening), 0.25 = half-way |
| c | rescale so that whitening does not change the average activation size |
| W, B | weight of the next linear layer and its Muon momentum |

Why compensation works: after the refresh, (u M_new)(W M_old M_new^{-1})^⊤ = u M_old W^⊤ because M is symmetric, so the layer's output is unchanged at the moment of the swap.

Note: P is built only from past steps' activations and used in later forwards (a "lagging" estimate), so the forward pass never sees statistics of its own batch.

## Settings

Single H100 (`modal_whitennorm.py`), Track-3-shaped GPT (12 layers, d = 768, `SimpleGPT` in `whitennorm.py`), 32 × 1024 × 8 = 262,144 tokens per step, 1,000 steps (262M tokens), validation every 50 steps on 64 batches (2.1M tokens). Muon (`muon.py`, 5-step NS) lr 0.025, wd 0.05 for block matrices (not in the run config; code defaults `whitennorm.py:L369`); AdamW embed 0.7 / head 0.004 / scalars 0.015 (wd 0.001); no warmup, flat then linear cooldown over the last 50% (floor 0.02). Seed 1337 for every run.

## Results

| Run | Where | p | α init | Compensation | Validation loss (step 1,000) | Final mean α (attn / mlp) | File |
|---|---|---|---|---|---|---|---|
| Baseline (plain RMSNorm) | — | — | — | — | **3.66686** | — | [json](runs/wn-muon-base.json) |
| WhitenNorm both, p=0.5 | attn + mlp | 0.5 | 0.5 | on | 3.66698 | 0.0131 / 0.0058 | [json](runs/wn-muon-both-p05-comp.json) |
| WhitenNorm both, p=0.25 | attn + mlp | 0.25 | 0.5 | on | 3.66692 | 0.0146 / 0.0132 | [json](runs/wn-muon-both-p025-comp.json) |
| WhitenNorm attention only, p=0.25 | attn | 0.25 | 0.5 | on | 3.66724 | 0.0107 / — | [json](runs/wn-muon-attn-p025-comp.json) |
| WhitenNorm both, p=0.25, no compensation | attn + mlp | 0.25 | 0.2 | off | 3.66733 | 0.0051 / 0.0030 | [json](runs/wn-muon-both-p025-nocomp.json) |

**Reading:** all four WhitenNorm arms are within 0.0005 of the baseline (single seed each, no gain). The learned blend strength α collapses from 0.5 (or 0.2) to ≈0.01, i.e. the model learns to switch the whitening almost entirely off.

## Files

- `runs/*.json` — `config`, `summary` (`final_val_loss`, `best_val_loss`, `total_train_time_s`, `final_alphas` per layer), `history` (validation curve with α snapshots)
- Code: [`../tear_labs_source/whitennorm.py`](../tear_labs_source/whitennorm.py), launcher [`../tear_labs_source/modal_whitennorm.py`](../tear_labs_source/modal_whitennorm.py), Muon [`../tear_labs_source/muon.py`](../tear_labs_source/muon.py)
