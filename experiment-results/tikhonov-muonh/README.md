# Tikhonov-damped and full-inverse gains for input-only MuonH (refresh 15)

**What this run changes:** starting from [input-only spike-capped MuonH](../spike-capped-muonh/input-only-full/README.md) (inner-only $`\operatorname{msign}(\tilde M B)`$, refresh 15, seed 0, val 3.274692), only the gain rule that builds the brake $`B`$ from the covariance eigenvalues is replaced. Three rules were run: Tikhonov-damped inverse square root, Tikhonov-damped full inverse (both with $`\gamma = 0.2`$, as in Newton-Muon), and spike-capped full inverse. The outer baseline is tuned MuonH ([PR #324](https://github.com/KellerJordan/modded-nanogpt/pull/324)), seed 0 (val 3.276420).

## Update rule

For each hidden weight matrix $`W \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}`$ (gradient $`G_t`$, step $`t`$):

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\,G_t \\
\tilde M_t &= \mu M_t + (1-\mu)\,G_t \\
U_t &= c\,\operatorname{msign}(\tilde M_t B), \qquad c = \sqrt{\max(1,\ d_{\mathrm{out}}/d_{\mathrm{in}})} \\
W' &= W_t - \eta_t\,\lVert W_t \rVert_F\,\frac{U_t}{\lVert U_t \rVert_F} \\
W_{t+1} &= \lVert W_t \rVert_F\,\frac{W'}{\lVert W' \rVert_F}
\end{aligned}
```

Every $`k = 15`$ steps, from $`S = 65{,}536`$ sampled layer inputs $`x_n`$:

```math
\begin{aligned}
\hat C &= \frac{1}{S}\sum_{n=1}^{S} \frac{x_n x_n^\top}{\max(\lVert W x_n \rVert_2^2,\ \phi)} \\
K &\leftarrow 0.95\,K + 0.05\,\hat C \qquad (K \leftarrow \hat C \text{ at the first refresh}) \\
K &= Q \operatorname{diag}(\lambda)\,Q^\top, \qquad \bar\lambda = \operatorname{tr}(K)/d_{\mathrm{in}}, \qquad v_i = \lambda_i/\bar\lambda \\
B &= Q \operatorname{diag}(g_1, \ldots, g_{d_{\mathrm{in}}})\,Q^\top
\end{aligned}
```

with the gain $`g_i`$ set by the run's `--mode`:

- `tikhonov_inv_sqrt` (run1):

```math
g_i = \big(\max(v_i, 0) + \gamma + \varepsilon/\bar\lambda\big)^{-1/2}
```

- `tikhonov_inv` (run2):

```math
g_i = \big(\max(v_i, 0) + \gamma + \varepsilon/\bar\lambda\big)^{-1}
```

- `spike_capped_inv` (run3):

```math
g_i = \max(v_i, 1)^{-1}
```

- `spike_capped` (reference run, not rerun here):

```math
g_i = \max(v_i, 1)^{-1/2}
```

Because $`\operatorname{msign}`$ ignores an overall positive scale of $`B`$, the Tikhonov rules are the same as $`B \propto (K + (\gamma\bar\lambda + \varepsilon) I)^{-1/2}`$ and $`B \propto (K + (\gamma\bar\lambda + \varepsilon) I)^{-1}`$.

Source: `train_tikhonov.py:L89-L131` (gain rules), `train_tikhonov.py:L160-L171` (weighted covariance), `train_tikhonov.py:L291-L305` (direction and hyperball step), `train_tikhonov.py:L318-L372` (EMA, eigendecomposition, brake, step), `train_tikhonov.py:L703-L716` (refresh and sampling)

| Symbol | Meaning |
|---|---|
| $`W`$ | one of the 72 hidden matrices (q, k, v, attention output, MLP fc, MLP output in 12 blocks) |
| $`G_t`$ | gradient of the loss for $`W`$ at step $`t`$ |
| $`M_t`$, $`\tilde M_t`$ | momentum buffer and Nesterov look-ahead momentum ($`\mu = 0.95`$) |
| $`B`$ | input-side preconditioner ("brake") built from the covariance |
| $`\operatorname{msign}`$ | orthogonalisation: singular values set to about 1 (12 Newton–Schulz iterations, bfloat16) |
| $`c`$ | shape factor; cancels because the step is renormalised |
| $`\eta_t`$ | matrix LR, $`0.018\,(1 - t/3250)`$ |
| $`x_n`$, $`\phi`$ | sampled layer input; floor $`\max(10^{-6}\times\text{mean}\ \lVert W x \rVert^2,\ 10^{-12})`$ |
| $`K`$, $`\lambda_i`$, $`Q`$ | running weighted input covariance, its eigenvalues and eigenvectors |
| $`\bar\lambda`$, $`v_i`$ | average eigenvalue, and variance of direction $`i`$ relative to the average |
| $`\gamma`$ | Tikhonov damping, 0.2 (in units of the average eigenvalue): every direction is treated as having at least 0.2× average variance. Smooth, so it also shrinks below-average directions a little |
| $`\varepsilon`$ | tiny absolute ridge, $`10^{-8}`$ (negligible) |
| $`g_i`$ | gain for input direction $`i`$; spike-capped rules leave directions at or below average untouched and only shrink spikes |

## Settings

- Seed 0, 3,250 updates, 524,288 tokens/update (1,703,936,000 total); validation 10,485,760 tokens every 125 updates.
- Covariance: refresh every 15 updates (217 refreshes), 1/8 of the batch per refresh (65,536 tokens), EMA keep 0.95.
- Matrix LR 0.018 peak, momentum 0.95 Nesterov, linear decay to 0; AdamW 0.910 / 0.0064 / 0.0195, betas (0.8, 0.95), eps 1e-10, decay 0.001, 85% cooldown (`train_tikhonov.py:L534-L579`).
- Stop rule (not triggered in any run): non-finite loss, validation ≥ 0.20 above best, or > 0.40 above tuned Muon seed 0.
- Hardware: run1 and run2 on 8× A100 80GB, run3 on 4× A100 80GB, PyTorch 2.11.0+cu128 (from each `trainer.log`). The two references ran on 4× H100.
- Launch args (from the logs): `--mode <mode> --gamma 0.2 --ridge-eps 1e-8 --refresh-every 15 --steps 3250`.
- Note: the saved [train_tikhonov.py](train_tikhonov.py) is a later revision than the code logged by run1 and run2. It adds the `spike_capped_inv` mode and changes the table-ID path; the update math for the Tikhonov modes is identical. Run3's logged code differs from the saved file only in that path.
- Note: [RESULTS.md](RESULTS.md) writes the Tikhonov gains without the $`\varepsilon/\bar\lambda`$ term that the code adds (it is $`10^{-8}/\bar\lambda`$, negligible). RESULTS.md also says the run folders hold gzip-compressed per-rank diagnostics; none are present in this folder.

## Results

| Run | Gain rule | Validation loss (update 3,250) | Files |
|---|---|---:|---|
| `run2_full_inv` | Tikhonov full inverse, $`\gamma = 0.2`$ | 3.275210 | [result.json](run2_full_inv/result.json) · [validation.jsonl](run2_full_inv/validation.jsonl) · [config.json](run2_full_inv/config.json) |
| `run1_inv_sqrt` | Tikhonov inverse square root, $`\gamma = 0.2`$ | 3.275835 | [result.json](run1_inv_sqrt/result.json) · [validation.jsonl](run1_inv_sqrt/validation.jsonl) · [config.json](run1_inv_sqrt/config.json) |
| `run3_capped_inv` | spike-capped full inverse | 3.277701 | [result.json](run3_capped_inv/result.json) · [validation.jsonl](run3_capped_inv/validation.jsonl) · [config.json](run3_capped_inv/config.json) |
| Reference: spike-capped inverse square root | $`\max(v_i, 1)^{-1/2}`$ | 3.274692 | [result.json](../spike-capped-muonh/input-only-full/inner/result.json) |
| Reference: vanilla tuned MuonH | $`g_i = 1`$ | 3.276420 | [validation.jsonl](../spike-capped-muonh/vanilla-tuned-seed0/validation.jsonl) |

All runs are seed 0. Full discussion: [RESULTS.md](RESULTS.md).

## Files

- [train_tikhonov.py](train_tikhonov.py): trainer (`--mode` selects the gain rule)
- [test_tikhonov_unit.py](test_tikhonov_unit.py): CPU unit tests for the gain rules
- [RESULTS.md](RESULTS.md): results table and observations
- [tikhonov_experiment.ipynb](tikhonov_experiment.ipynb): analysis and plots
- [run1_inv_sqrt/](run1_inv_sqrt/), [run2_full_inv/](run2_full_inv/), [run3_capped_inv/](run3_capped_inv/): config, result, validation, trainer log, initial hashes
- [stage_fineweb.py](stage_fineweb.py) (FineWeb shard downloader), [seed_baselines.py](seed_baselines.py) (seeds baseline curves into results tables), [table_ids.json](table_ids.json)
