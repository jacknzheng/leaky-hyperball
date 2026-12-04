# Normalized input-only spike-capped MuonH, refresh 5: peak matrix LR sweep

**What this run changes:** same rule as the [refresh-5 normalized input-only run](../normalized-input-refresh-ablation/README.md) (inner-only $`\operatorname{msign}(\tilde M B)`$, normalized hyperball step, brake rebuilt every 5 updates), but the peak matrix learning rate is **0.016, 0.020 or 0.022** instead of 0.018. The refresh-5, LR 0.018 run (3.274371) is the reference.

## Update rule

For each hidden weight matrix $`W \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}`$ (gradient $`G_t`$, step $`t`$):

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\,G_t \\
\tilde M_t &= \mu M_t + (1-\mu)\,G_t \\
U_t &= c\,\operatorname{msign}(\tilde M_t B), \qquad c = \sqrt{\max(1,\ d_{\mathrm{out}}/d_{\mathrm{in}})} \\
W' &= W_t - \eta_t\,\lVert W_t \rVert_F\,\frac{U_t}{\lVert U_t \rVert_F}, \qquad \eta_t = \eta_{\mathrm{peak}}\,(1 - t/3250) \\
W_{t+1} &= \lVert W_t \rVert_F\,\frac{W'}{\lVert W' \rVert_F}
\end{aligned}
```

Every $`k = 5`$ steps, from $`S = 65{,}536`$ sampled layer inputs $`x_n`$:

```math
\begin{aligned}
\hat C &= \frac{1}{S}\sum_{n=1}^{S} \frac{x_n x_n^\top}{\max(\lVert W x_n \rVert_2^2,\ \phi)} \\
K &\leftarrow 0.95\,K + 0.05\,\hat C \qquad (K \leftarrow \hat C \text{ at the first refresh}) \\
K &= Q \operatorname{diag}(\lambda)\,Q^\top, \qquad v_i = \frac{\lambda_i}{\operatorname{tr}(K)/d_{\mathrm{in}}} \\
g_i &= \max(v_i, 1)^{-1/2}, \qquad B = Q \operatorname{diag}(g)\,Q^\top
\end{aligned}
```

Source: `train.py:L88-L99` (covariance), `train.py:L214-L233` (direction and hyperball step), `train.py:L258-L285` (EMA, gains, brake, step), `train.py:L313-L317` (refresh interval, peak LR and output dir from the command line), `train.py:L396` (`MuonH(..., lr=peak_lr)`), `train.py:L513` (refresh)

| Symbol | Meaning |
|---|---|
| $`M_t`$, $`\tilde M_t`$ | momentum buffer and Nesterov look-ahead momentum ($`\mu = 0.95`$) |
| $`B`$ | input-side brake: shrinks input directions with above-average weighted variance |
| $`\operatorname{msign}`$ | orthogonalisation (singular values set to about 1), 12 Newton–Schulz iterations |
| $`c`$ | shape factor; cancels because the step is renormalised |
| $`\eta_{\mathrm{peak}}`$ | the swept value: 0.016, 0.020 or 0.022 (reference 0.018); decays linearly to 0 |
| $`\phi`$ | floor $`\max(10^{-6}\times\text{mean}\ \lVert W x \rVert^2,\ 10^{-12})`$ |
| $`v_i`$, $`g_i`$ | relative variance of input direction $`i`$, and its gain (1 at or below average, $`1/\sqrt{v_i}`$ above) |

## Settings

- Seed 0, 3,250 updates, 524,288 tokens/update; refresh every 5 (650 refreshes); 1/8-batch covariance (65,536 tokens), EMA keep 0.95.
- Peak matrix LR: 0.016 / 0.020 / 0.022, linear decay to 0. AdamW unchanged: 0.910 / 0.0064 / 0.0195, betas (0.8, 0.95), eps 1e-10, decay 0.001, 85% cooldown.
- Launch: `torchrun --standalone --nproc_per_node=4 train.py inner 5 <LR> lr_<LR>`, run sequentially ([run_all.sh](run_all.sh), [master.log](master.log)).
- 4× H100 80GB on one pod, **PyTorch 2.8.0+cu128** ([lr_0.016/trainer.log](lr_0.016/trainer.log)).
- Note: the LR 0.018 reference was run on PyTorch 2.11.0+cu128 on a different rental. Initial weight and batch hashes match, but the step-0 validation loss differs slightly (10.985349 vs 10.985347 in [validation-comparison.csv](validation-comparison.csv)), so small numeric differences between software versions are mixed into the LR comparison.

## Results

| Run | Validation loss (update 3,250) | Files |
|---|---:|---|
| Peak LR 0.016, refresh 5, seed 0 | 3.275240 | [result.json](lr_0.016/result.json) · [validation.jsonl](lr_0.016/validation.jsonl) · [config.json](lr_0.016/config.json) |
| Peak LR 0.018, refresh 5, seed 0 (reference) | 3.274371 | [result.json](../normalized-input-refresh-ablation/refresh5/inner/result.json) |
| Peak LR 0.020, refresh 5, seed 0 | 3.274645 | [result.json](lr_0.020/result.json) · [validation.jsonl](lr_0.020/validation.jsonl) · [config.json](lr_0.020/config.json) |
| Peak LR 0.022, refresh 5, seed 0 | 3.275785 | [result.json](lr_0.022/result.json) · [validation.jsonl](lr_0.022/validation.jsonl) · [config.json](lr_0.022/config.json) |

## Files

- [train.py](train.py): executed trainer (matches the code logged in [lr_0.016/trainer.log](lr_0.016/trainer.log)); differs from [../normalized-input-refresh-ablation/train.py](../normalized-input-refresh-ablation/train.py) only by the LR and output-dir arguments
- [RESULTS.md](RESULTS.md): write-up with the trajectory table
- [lr_0.016/](lr_0.016/), [lr_0.020/](lr_0.020/), [lr_0.022/](lr_0.022/): run outputs (config, result, validation, geometry / norms / spectrum logs per rank)
- [validation-comparison.csv](validation-comparison.csv), [tuned-muon-seed0.json](tuned-muon-seed0.json), [run_all.sh](run_all.sh), [master.log](master.log)
