# SOAPH (PR #302) baseline vs. Slow-EMA SOAPH

**What this run changes:** the baseline reproduces modded-nanogpt Track 3 record #27 / PR #302 (`SOAPH`: SOAP preconditioning followed by a Hyperball fixed-norm step, no Newton–Schulz). The two Slow-EMA arms build SOAP's left/right covariance matrices from a **smoothed gradient** $`H_t`$ (an EMA of past gradients) instead of the raw gradient $`G_t`$, with slower covariance EMAs; one arm also adds a trace-scaled ridge to the denominator. Everything else (architecture, seed 1, AdamW aux groups, LR schedule, 3,125 steps) is kept verbatim.

## Update rule

For every hidden matrix $`W \in \mathbb{R}^{m \times n}`$ in the transformer blocks (`attn.q/k/v`, `attn.proj`, `mlp.fc`, `mlp.proj`; four SOAPH optimizer instances with identical settings):

```math
\begin{aligned}
M_t &= \beta_f M_{t-1} + (1-\beta_f)\, G_t \\
H_t &= \beta_s H_{t-1} + (1-\beta_s)\, G_t \qquad (\beta_s = 0 \Rightarrow H_t = G_t) \\
L_t &= \beta_L L_{t-1} + (1-\beta_L)\, H_t H_t^\top \\
R_t &= \beta_R R_{t-1} + (1-\beta_R)\, H_t^\top H_t \\
\tilde G_t &= Q_L^\top G_t\, Q_R, \qquad \tilde M_t = Q_L^\top M_t\, Q_R \\
S_t &= \beta_2 S_{t-1} + (1-\beta_2)\, \tilde G_t \odot \tilde G_t \\
D_t &= \begin{cases} \sqrt{S_t} + \varepsilon & \text{PR 302 denominator, mode } \texttt{pr302} \\ \sqrt{S_t + \gamma\, \operatorname{mean}(S_t) + \varepsilon^2} & \text{damped denominator, mode } \texttt{boxed} \end{cases} \\
U_t &= Q_L\, (\tilde M_t \oslash D_t)\, Q_R^\top \\
Q_L &\leftarrow \operatorname{qr}(L_t\, Q_L), \qquad Q_R \leftarrow \operatorname{qr}(R_t\, Q_R) \\
W' &= W_t - \eta_t\, \lVert W_t \rVert_F \,\frac{U_t}{\lVert U_t \rVert_F} \\
W_{t+1} &= \lVert W_t \rVert_F \,\frac{W'}{\lVert W' \rVert_F}
\end{aligned}
```

$`U_t`$ is computed in the basis $`(Q_L, Q_R)`$ from the previous step; the basis is then refreshed with one QR power-iteration step (every step, `q_freq = 1`), before the weight update is applied. On the first step $`Q_L, Q_R`$ are the eigenvectors of $`G_1 G_1^\top`$ and $`G_1^\top G_1`$.

Source: `source/train_soaph_pr302.py:L312-L363` (moments, basis projection, denominator), `source/train_soaph_pr302.py:L416-L450` (basis init and QR refresh), `source/train_soaph_pr302.py:L452-L506` (per-matrix step order), `source/train_soaph_pr302.py:L290-L294` (Hyperball update), `source/train_soaph_pr302.py:L800-L816` (LR schedule). Original PR #302 kernel for comparison: `source/ref_pr302_train_gpt_simple_soaph.py:L186-L235`.

**What each arm sets:**

| Arm | $`\beta_s`$ | $`\beta_L = \beta_R`$ | $`\beta_2`$ | Denominator | $`\gamma`$ |
|---|---:|---:|---:|---|---:|
| PR #302 baseline | 0 (raw $`G_t`$) | 0.90 | 0.90 | $`\sqrt{S_t} + \varepsilon`$ | 0 |
| Slow-EMA, undamped | 0.90 | 0.95 | 0.90 | $`\sqrt{S_t} + \varepsilon`$ | 0 |
| Slow-EMA, damped | 0.90 | 0.95 | 0.90 | $`\sqrt{S_t + \gamma\,\operatorname{mean}(S_t) + \varepsilon^2}`$ | 0.01 |

| Symbol | Meaning |
|---|---|
| $`W`$ | one weight matrix, shape $`m \times n`$ |
| $`G_t`$ | gradient of the loss with respect to $`W`$ at step $`t`$ |
| $`M_t`$ | momentum: running average of gradients, $`\beta_f = 0.95`$ (constant). This is what gets applied |
| $`H_t`$ | a *slower, smoother* running average of gradients, used only to decide the rotated coordinate system |
| $`L_t`$, $`R_t`$ | running averages of the left ($`m \times m`$) and right ($`n \times n`$) covariance of $`H_t`$ |
| $`Q_L`$, $`Q_R`$ | approximate eigenvectors of $`L_t`$ and $`R_t`$: the "rotated coordinate system" SOAP works in |
| $`\tilde G_t`$, $`\tilde M_t`$ | gradient and momentum written in that coordinate system |
| $`S_t`$ | per-entry running average of $`\tilde G_t^2`$ (Adam-style second moment, built from the raw gradient, not from $`H_t`$) |
| $`D_t`$ | per-entry divisor; dividing by it gives each rotated coordinate a similar step size |
| $`\gamma`$ | ridge as a fraction of the mean of $`S_t`$, stops very small entries from producing huge steps |
| $`\varepsilon`$ | 1e-8 |
| $`\odot`$, $`\oslash`$ | element-wise multiply / divide |
| $`\operatorname{qr}`$ | QR decomposition, keeping the orthonormal factor; one step of "power iteration" that nudges $`Q`$ toward the true eigenvectors |
| $`\eta_t`$ | learning rate $`0.018 \cdot (1 - t/3200)^{1.25}`$, decaying from step 0 |
| $`\lVert W \rVert_F`$ | Frobenius norm (size) of the matrix. The Hyperball step moves $`W`$ by a fixed fraction $`\eta_t`$ of its own size, then rescales it back to its old size, so only its *direction* changes |

Note: unlike Track 3 #44 / Muon variants, SOAPH applies **no** Newton–Schulz / $`\operatorname{msign}`$ to the update; the Hyperball normalisation is the only step-size control.

Note: `RESULTS.md` calls this an "exact single-rule swap", but each Slow-EMA arm changes more than one knob relative to the baseline: $`\beta_s`$ (0 → 0.90) **and** $`\beta_L = \beta_R`$ (0.90 → 0.95), and the damped arm also switches the denominator form. The undamped vs. damped pair differs only in the denominator.

## Settings

Shared by all three runs (from each `config.json`): seed 1, 4× NVIDIA H100 80GB, `momentum = 0.95`, `lr = 0.018`, `lr_steps = 3200`, `lr_power = 1.25`, `lr_floor = 0.0`, `train_steps = stop_step = 3125`, `q_freq = 1`, diagnostics every 125 steps on 64 probe sequences per rank. Aux parameters (embedding lr 0.3, LM head lr 1/320, scalars lr 0.01) use AdamW, betas (0.8, 0.95), linear cooldown over the last 40%. Validation: FineWeb held-out, 10,485,760 tokens.

Launch (baseline shown; change the flags per the arm table):

```bash
torchrun --standalone --nproc_per_node=4 experiment-results/soaph-pr302/source/train_soaph_pr302.py \
  --beta-s 0.0 --beta-l 0.90 --beta-r 0.90 --beta2 0.90 --v-gamma 0.0 --denom-mode pr302 \
  --out-dir experiment-results/soaph-pr302/pr302_baseline --run-id pr302_baseline
```

## Results

| Run | Validation loss (update 3,125) | Δ vs baseline | Train time | Files |
|---|---:|---:|---:|---|
| PR #302 SOAPH baseline, seed 1 | 3.281409 | 0 | 3,905.4 s | [`pr302_baseline/`](pr302_baseline/) |
| Slow-EMA SOAPH, $`\beta_s=0.90`$, $`\beta_{L,R}=0.95`$, $`\gamma=0`$, seed 1 | 3.285313 | +0.00390 | 3,920.1 s | [`pr302_slow_ema_bs090_blr095_vg0/`](pr302_slow_ema_bs090_blr095_vg0/) |
| Slow-EMA SOAPH, $`\beta_s=0.90`$, $`\beta_{L,R}=0.95`$, $`\gamma=0.01`$, seed 1 | 3.288169 | +0.00676 | 3,920.9 s | [`pr302_slow_ema_bs090_blr095_vg001/`](pr302_slow_ema_bs090_blr095_vg001/) |

Both Slow-EMA arms trail the baseline at every checkpoint. The ridge ($`\gamma = 0.01`$) accounts for about 0.0029 of the 0.0068 gap; the rest comes from the smoothed basis. Full trajectory table and 33-metric diagnostics: [`RESULTS.md`](RESULTS.md).

### Loss curves

Left panels: loss from step 250 on (earlier steps are cut so the y-axis is readable). Right panels: each run minus the baseline at the same step; above 0 means the run is behind.

![Validation loss](validation-loss.png)

Validation loss on the 10,485,760-token held-out set, from each run's `validation.jsonl`.

![Training loss](training-loss.png)

Training loss on the single batch at each logged step, from each run's `diagnostics.jsonl` (every 125 steps). This file is used because it is the only training-loss log all three runs have. All runs use seed 1, so they see the same batch at each step, and the difference is not batch-to-batch noise. Regenerate both figures with `uv run --with matplotlib python plot_losses.py` from this folder.

The undamped arm folder has only `config.json`, `result.json`, `validation.jsonl` and `diagnostics.jsonl` (no `train_loss.jsonl` or per-matrix `matrix_diagnostics.jsonl.gz`).

## Files

| File | What it is |
|---|---|
| [`RESULTS.md`](RESULTS.md) | trajectory table, diagnostic medians, findings |
| [`plot_losses.py`](plot_losses.py) | makes `validation-loss.png` and `training-loss.png` |
| [`source/train_soaph_pr302.py`](source/train_soaph_pr302.py) | trainer used for all three runs (`--beta-s`, `--beta-l/r`, `--beta2`, `--v-gamma`, `--denom-mode`) |
| [`source/ref_pr302_train_gpt_simple_soaph.py`](source/ref_pr302_train_gpt_simple_soaph.py) | original PR #302 training script, for line-by-line comparison |
| [`source/diagnostics.py`](source/diagnostics.py) | 33-metric zero-perturbation diagnostic suite |
| [`source/test_soaph_pr302_unit.py`](source/test_soaph_pr302_unit.py) | CPU unit tests |
| [`source/slow-ema-soap-muon44/`](source/slow-ema-soap-muon44/) | a **separate** trainer that applies the same Slow-EMA basis idea on top of Track 3 #44 (SOAP inside Muon, with Newton–Schulz, trust gate, radial brake, u/w floor; adds `--s-source raw_grad/momentum` and `--bias-correct-h`). **It has no runs**: its [`README.md`](source/slow-ema-soap-muon44/README.md) lists proposed commands only, and none of the results above come from it |
| `pr302_*/` | per-run `config.json`, `result.json`, `validation.jsonl`, `diagnostics.jsonl` (+ `train_loss.jsonl`, `matrix_diagnostics.jsonl.gz` where present) |
