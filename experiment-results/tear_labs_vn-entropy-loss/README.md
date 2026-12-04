# Von Neumann entropy auxiliary loss (Tear Labs)

**Source: Tear Labs (tear-labs/vn-nanogpt-speedrun)** — code in [`../tear_labs_source/`](../tear_labs_source/) (see its [README](../tear_labs_source/README.md) and the research note [`whitening-note.pdf`](../tear_labs_source/whitening-note.pdf)).

**What this run changes:** the optimizer is untouched; the *loss* gets an extra term −λ(t)·S(ρ) that rewards hidden activations for spreading their energy evenly over many directions (high "Von Neumann entropy"). Compared against the same trainer with λ = 0.

## Objective rule

The model, optimizer and data are the baseline's. Only the scalar being minimized changes:

```math
\begin{aligned}
\hat z_i &= \frac{h_i - \bar h}{\lVert h_i - \bar h \rVert_2}, \qquad i = 1,\dots,M \quad (\text{subtract the mean } \bar h \text{ only if centering is on}) \\
\rho_\ell &= \frac{1}{M} \sum_{i=1}^{M} \hat z_i \hat z_i^{\top} \in \mathbb{R}^{D\times D}, \qquad \operatorname{tr}\rho_\ell = 1 \\
S(\rho_\ell) &= -\sum_{k=1}^{D} \sigma_k \log \sigma_k \quad (\sigma_k = \text{eigenvalues of } \rho_\ell, \text{ clamped} \ge 10^{-7}) \\
H_2(\rho_\ell) &= -\log \operatorname{tr}(\rho_\ell^2) \quad (\text{Rényi-2 variant}) \\
\mathcal{L}(\theta) &= \mathrm{CE}(\theta) - \lambda(t)\cdot \frac{1}{\lvert \mathcal{T} \rvert}\sum_{\ell \in \mathcal{T}} S(\rho_\ell) \\
\lambda(t) &= \begin{cases} \lambda_0 & \text{constant} \\ \lambda_0 \cdot \tfrac12\left(1 + \cos\frac{\pi t}{f T}\right) & \text{cosine decay},\ t < fT \\ 0 & \text{cosine decay},\ t \ge fT \end{cases}
\end{aligned}
```

Source:
- density matrix: `../tear_labs_source/vn_reg.py:L20-L55`; entropy / Rényi-2 losses: `vn_reg.py:L58-L135`; λ schedule: `vn_reg.py:L202-L222`; tap-layer parsing: `vn_reg.py:L275-L299`
- short-budget loss assembly: `../tear_labs_source/train.py:L231-L292` (taps from `model.py:L134-L170`)
- Track 3 loss assembly: `../tear_labs_source/track3_train.py:L993-L1022` (taps = the 12 block outputs, `track3_train.py:L357-L369`; flags `L760-L766`)

| Symbol | Meaning |
|---|---|
| h_i | hidden vector (length D = 768) of one token at a tapped layer |
| M | number of tokens used: 4,096, sampled with a uniform stride from the micro-batch |
| ρ_ℓ | "density matrix": the average outer product of unit-length activations at layer ℓ; its eigenvalues sum to 1 |
| σ_k | eigenvalues of ρ_ℓ — how much activation energy lies along direction k |
| S(ρ) | Von Neumann entropy; maximal (log D) when all σ_k are equal, near 0 when one direction dominates. exp(S) is the "effective rank" |
| H₂ | Rényi-2 entropy, a cheaper (no eigendecomposition) cousin of S |
| 𝒯 | set of tapped layers (`vn_layers`: `L5`, `L5,L9`, `final`, or `all` = L0…L11) |
| λ₀, f, T | weight, decay fraction (`vn_decay_frac`) and total steps |

Note: the entropy term is computed on the **last micro-batch only** of each step (`vn_last_micro_only=True` in `train.py`; hard-coded `i == n_micro - 1` in `track3_train.py`). In `track3_train.py` CE is a sum over tokens and the VN term is multiplied by the per-rank token count before the cross-rank gradient sum (`track3_train.py:L1018-L1019`), which is equivalent to mean-CE − λ·(mean over ranks of S̄).

Note: in `track3_train.py` `--vn-center` is `store_true` with `default=True`, so Track 3 VN is always centered.

Note: the short-budget runs use `train.py`/`model.py`, a different model from Track 3 (U-net skips, x0 mixing, tanh softcap 30, gradient clipping at 1.0, Muon with 5-step NS, LR warmup 20 + cooldown 40%, momentum warmup 0.85→0.95; `train.py:L27-L36, L130-L150, L225-L229, L294`). The folder name `stage3_full` means "stage 3 of the short-budget study", **not** Track 3.

## Settings

| | Short-budget (`smoke`, `stage01`, `stage2_all`, `stage3_full`) | Track 3 (`track3-full`, `track3-smoke`) |
|---|---|---|
| Hardware | 1×H100 (`modal_runner.py`) | 4×H100 (`modal_track3.py`) |
| Tokens / step | 32 × 1024 × 8 = 262,144 | 524,288 |
| Steps | 1,000 (262M tokens); smoke 40 | 3,250; smoke 40 |
| Validation | 64 batches = 2.1M tokens, every 50 steps | 10.5M tokens |
| Matrix optimizer | Muon lr 0.05 (0.08 in `lr08` runs), wd 0; or AdamW lr 1.5e-3 / 2e-3, wd 0.1 | Track 3 Muon lr 0.025, wd 0.05 |
| Seed | 1337 (all runs) | 1337 (all runs) |

## Results — Track 3 (3,250 updates, seed 1337)

| Run | λ₀ / schedule | Validation loss (update 3,250) | Files |
|---|---|---|---|
| PR #323 baseline (reference, from the activation-whitening folder) | — | 3.277611 | [`t3-konstmish-base.json`](../tear_labs_activation-whitening-muon/runs/full/t3-konstmish-base.json) |
| VN, centered, all 12 layers | 5e-3, cosine decay to 0 by 20% | **3.280533** (+0.0029, never reached 3.28) | [`runs/track3-full/t3-konstmish-vn-ctr-decay20.json`](runs/track3-full/t3-konstmish-vn-ctr-decay20.json) |
| ActWhiten + VN (combined) | 1e-2, cosine 20% | 3.280204 | [`t3-konstmish-actwhiten-plus-vn.json`](../tear_labs_activation-whitening-muon/runs/full/t3-konstmish-actwhiten-plus-vn.json) |

Track 3 smoke tests (40 updates, seed 1337): baseline 5.663291 ([`t3-smoke-base.json`](runs/track3-smoke/t3-smoke-base.json)); ActWhiten+VN with refresh 16 5.663112 ([`t3-smoke-actwhiten-vn.json`](runs/track3-smoke/t3-smoke-actwhiten-vn.json)).

## Results — short budget (`train.py`, seed 1337)

Final validation loss at step 1,000 (smoke: step 40). "ctr" = centered.

| Run | Optimizer (lr) | Entropy / layers | λ₀, schedule | Val loss | File |
|---|---|---|---|---|---|
| smoke-adamw-base | AdamW 1.5e-3 | none | — | 7.70761 (step 40) | [json](runs/smoke/smoke-adamw-base.json) |
| smoke-muon-base | Muon 0.05 | none | — | 6.12161 (step 40) | [json](runs/smoke/smoke-muon-base.json) |
| smoke-muon-vn-L5 | Muon 0.05 | VN / L5 | 5e-3 const | 6.10424 (step 40) | [json](runs/smoke/smoke-muon-vn-L5.json) |
| s0-adamw-base | AdamW 2e-3 | none | — | 4.62134 | [json](runs/stage01/s0-adamw-base.json) |
| s1-adamw-vn-L5-lam5e3-decay50 | AdamW 2e-3 | VN / L5 | 5e-3, cosine 50% | **4.26668** (−0.355) | [json](runs/stage01/s1-adamw-vn-L5-lam5e3-decay50.json) |
| s0-muon-base | Muon 0.05 | none | — | **3.70226** | [json](runs/stage01/s0-muon-base.json) |
| s1-muon-vn-L5-lam5e3 | Muon 0.05 | VN / L5 | 5e-3 const | 3.71544 | [json](runs/stage01/s1-muon-vn-L5-lam5e3.json) |
| s1-muon-vn-L5-lam5e3-decay50 | Muon 0.05 | VN / L5 | 5e-3, cosine 50% | 3.71635 | [json](runs/stage01/s1-muon-vn-L5-lam5e3-decay50.json) |
| s1-muon-vn-L5-lam2e2-decay50 | Muon 0.05 | VN / L5 | 2e-2, cosine 50% | 3.71251 | [json](runs/stage01/s1-muon-vn-L5-lam2e2-decay50.json) |
| s1-muon-vn-L5L9-lam5e3-decay50 | Muon 0.05 | VN / L5,L9 | 5e-3, cosine 50% | 3.71633 | [json](runs/stage01/s1-muon-vn-L5L9-lam5e3-decay50.json) |
| s1-muon-vn-final-lam5e3-decay50 | Muon 0.05 | VN / final | 5e-3, cosine 50% | 3.70471 | [json](runs/stage01/s1-muon-vn-final-lam5e3-decay50.json) |
| s2-muon-vn-all-lam5e3-decay50 | Muon 0.05 | VN / all | 5e-3, cosine 50% | 3.70655 | [json](runs/stage2_all/s2-muon-vn-all-lam5e3-decay50.json) |
| s2-muon-vn-all-lam5e3-decay15 | Muon 0.05 | VN / all | 5e-3, cosine 15% | 3.70504 | [json](runs/stage2_all/s2-muon-vn-all-lam5e3-decay15.json) |
| s2-muon-vn-all-lam5e3-ctr-decay15 | Muon 0.05 | VN ctr / all | 5e-3, cosine 15% | 3.70285 | [json](runs/stage2_all/s2-muon-vn-all-lam5e3-ctr-decay15.json) |
| s2-muon-vn-all-lam2e2-decay15 | Muon 0.05 | VN / all | 2e-2, cosine 15% | 3.70960 | [json](runs/stage2_all/s2-muon-vn-all-lam2e2-decay15.json) |
| s2-muon-vn-final-lam5e3-decay15 | Muon 0.05 | VN / final | 5e-3, cosine 15% | 3.70673 | [json](runs/stage2_all/s2-muon-vn-final-lam5e3-decay15.json) |
| s2-muon-renyi2-all-lam5e3-decay15 | Muon 0.05 | Rényi-2 / all | 5e-3, cosine 15% | 3.71012 | [json](runs/stage2_all/s2-muon-renyi2-all-lam5e3-decay15.json) |
| s3-muon-lr05-vn-all-ctr-const-5e3 | Muon 0.05 | VN ctr / all | 5e-3 const | 3.70392 | [json](runs/stage3_full/s3-muon-lr05-vn-all-ctr-const-5e3.json) |
| s3-muon-lr05-vn-all-ctr-const-2e2 | Muon 0.05 | VN ctr / all | 2e-2 const | 3.70962 | [json](runs/stage3_full/s3-muon-lr05-vn-all-ctr-const-2e2.json) |
| s3-muon-lr05-vn-all-ctr-const-5e2 | Muon 0.05 | VN ctr / all | 5e-2 const | 3.71064 | [json](runs/stage3_full/s3-muon-lr05-vn-all-ctr-const-5e2.json) |
| s3-muon-lr08-base | Muon 0.08 | none | — | 3.70783 | [json](runs/stage3_full/s3-muon-lr08-base.json) |
| s3-muon-lr08-vn-all-ctr-const-2e2 | Muon 0.08 | VN ctr / all | 2e-2 const | 3.74226 | [json](runs/stage3_full/s3-muon-lr08-vn-all-ctr-const-2e2.json) |
| s3-muon-lr08-renyi2-all-ctr-const-2e2 | Muon 0.08 | Rényi-2 ctr / all | 2e-2 const | 3.72613 | [json](runs/stage3_full/s3-muon-lr08-renyi2-all-ctr-const-2e2.json) |

**Reading:** with AdamW the entropy term rescues a collapsed run (−0.355). With Muon no VN arm beats the plain Muon baseline (3.70226), and on Track 3 VN is +0.0029 worse at update 3,250.

## Files

- `runs/smoke/`, `runs/stage01/`, `runs/stage2_all/`, `runs/stage3_full/` — short-budget JSONs (`config`, `summary`, per-step `history`, per-layer `rank_history`)
- `runs/track3-full/`, `runs/track3-smoke/` — Track 3 JSONs (`config`, `summary`, `history`)
- Code: [`../tear_labs_source/vn_reg.py`](../tear_labs_source/vn_reg.py), [`train.py`](../tear_labs_source/train.py), [`track3_train.py`](../tear_labs_source/track3_train.py), [`modal_runner.py`](../tear_labs_source/modal_runner.py), [`modal_track3.py`](../tear_labs_source/modal_track3.py)
