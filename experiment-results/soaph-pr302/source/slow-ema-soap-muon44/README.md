# Slow-EMA-SOAP-Muon Surgical Swap on Modded-NanoGPT Track 3 #44

Controlled surgical swap on modded-nanogpt Track 3 #44 (PR #321, `clean-simplified-soaph`, reference curve in [ref_track3_44.txt](../../../activation-soap-muon44/ref_track3_44.txt)) replacing SOAP's raw-gradient Kronecker factors ($`G_t G_t^\top, G_t^\top G_t`$) with outer products of a denoised gradient EMA $`H_t`$:

```math
\begin{aligned}
H_t &= \beta_s H_{t-1} + (1 - \beta_s) G_t \\
L_t &= \beta_L L_{t-1} + (1 - \beta_L) H_t H_t^\top \\
R_t &= \beta_R R_{t-1} + (1 - \beta_R) H_t^\top H_t \\
(U_t, V_t) &= \operatorname{QRTrack}(L_t, R_t; U_{t-1}, V_{t-1}) \\
\widetilde{G}_t &= U_t^\top G_t V_t \\
S_t &= \beta_2 S_{t-1} + (1 - \beta_2) \widetilde{G}_t^{\odot 2} \\
D_t &= U_t \left(\frac{U_t^\top M_t V_t}{\sqrt{S_t + \gamma \bar{S}_t + \varepsilon^2}}\right) V_t^\top
\end{aligned}
```

Everything else from Track 3 #44 is preserved verbatim: architecture, seed 0, initialization, PowerCool schedule, aux AdamW/Adam, `EMA_Nesterov`, `attn.proj` trust gate, 12-iteration Newton–Schulz, radial brake (`0.5`/`1.0`), `u/w`-floor (`0.3825`), and radius rescaling.

## Recommended Runs

Keep $`\beta_s < \beta_L, \beta_R`$ so $`(L_t, R_t)`$ integrates multiple decorrelated realizations of $`H_t`$ rather than collapsing in effective rank:

1. **Primary denoised basis ($`\beta_s = 0.90`$, $`\beta_L = \beta_R = 0.95`$, raw-gradient $`S_t`$, $`\gamma = 0.01`$):**
   ```bash
   torchrun --standalone --nproc_per_node=8 experiment-results/soaph-pr302/source/slow-ema-soap-muon44/train_slow_ema_soap_muon44.py \
     --beta-s 0.90 --beta-l 0.95 --beta-r 0.95 --v-gamma 0.01 --s-source raw_grad \
     --stop-step 2900 --out-dir experiment-results/soaph-pr302/source/slow-ema-soap-muon44/runs/bs090_blr095_rawg_vg001 \
     --run-id bs090_blr095_rawg_vg001 --no-qualia-tables
   ```

2. **Longer Kronecker horizon ($`\beta_s = 0.90`$, $`\beta_L = \beta_R = 0.98`$, raw-gradient $`S_t`$, $`\gamma = 0.01`$):**
   ```bash
   torchrun --standalone --nproc_per_node=8 experiment-results/soaph-pr302/source/slow-ema-soap-muon44/train_slow_ema_soap_muon44.py \
     --beta-s 0.90 --beta-l 0.98 --beta-r 0.98 --v-gamma 0.01 --s-source raw_grad \
     --stop-step 2900 --out-dir experiment-results/soaph-pr302/source/slow-ema-soap-muon44/runs/bs090_blr098_rawg_vg001 \
     --run-id bs090_blr098_rawg_vg001 --no-qualia-tables
   ```

3. **Pure basis-only isolation ($`\beta_s = 0.90`$, $`\beta_L = \beta_R = 0.95`$, Track 3 #44 momentum $`S_t`$, $`\gamma = 0.0`$):**
   ```bash
   torchrun --standalone --nproc_per_node=8 experiment-results/soaph-pr302/source/slow-ema-soap-muon44/train_slow_ema_soap_muon44.py \
     --beta-s 0.90 --beta-l 0.95 --beta-r 0.95 --v-gamma 0.0 --s-source momentum \
     --stop-step 2900 --out-dir experiment-results/soaph-pr302/source/slow-ema-soap-muon44/runs/bs090_blr095_mom_vg0 \
     --run-id bs090_blr095_mom_vg0 --no-qualia-tables
   ```

4. **Exact Track 3 #44 baseline with full 33-metric diagnostics ($`\beta_s = 0`$, $`\beta_L = \beta_R = 0.90`$, $`\gamma = 0`$, momentum $`S_t`$):**
   ```bash
   torchrun --standalone --nproc_per_node=8 experiment-results/soaph-pr302/source/slow-ema-soap-muon44/train_slow_ema_soap_muon44.py \
     --beta-s 0.0 --beta-l 0.90 --beta-r 0.90 --v-gamma 0.0 --s-source momentum \
     --stop-step 2900 --out-dir experiment-results/soaph-pr302/source/slow-ema-soap-muon44/runs/ref44_baseline_diag \
     --run-id ref44_baseline_diag --no-qualia-tables
   ```

## Full 33-Metric Diagnostic Suite (`diagnostics.py`)

Logged at early steps `{2, 5, 10, 25, 50, 75, 100}`, every `--diag-interval` steps (default `125`), and `stop_step`. Probe passes (`collect_probe_signals`) run on a held-out validation slice at the exact current weights $`W_t`$ while saving/restoring gradients and RNG state (verified bit-for-bit zero perturbation, excluded from `train_time`).

Outputs per run directory:
- `validation.jsonl` — held-out validation loss vs. step and `train_seconds`.
- `train_loss.jsonl` — lightweight training loss every 25 steps between diagnostic snapshots.
- `diagnostics.jsonl` — step-level median summary across all 72 hidden matrices + mean 10-bin `snr_decile_energy`.
- `matrix_diagnostics.jsonl.gz` — full per-matrix records (all 72 hidden matrices × all 33 metrics, including 16-point normalized spectra).

| Category | Metric | Keys in `matrix_diagnostics.jsonl.gz` |
|---|---|---|
| Performance | Validation loss | `validation.jsonl` (`val_loss`, `step`, `train_seconds`) |
| Performance | Training loss | `diagnostics.jsonl` & `train_loss.jsonl` (`train_loss`) |
| Basis stability | Eigenvector rotation | `{row,col}_eigvec_rot_{mean,median,top16_mean}` |
| Basis stability | Top-$`k`$ subspace drift | `{row,col}_subspace_drift_k{8,32,128}` |
| Basis stability | Gram matrix perturbation | `{row,col}_gram_perturbation` |
| Basis stability | Relative eigengaps | `{row,col}_eigengap_{top1,top8_mean,top32_mean,median}` |
| Basis stability | Second-moment inconsistency | `second_moment_inconsistency` |
| Signal concentration | Diagonal momentum energy | `diag_momentum_energy` |
| Signal concentration | Diagonal gradient energy | `diag_grad_energy` |
| Signal concentration | Diagonal slow momentum energy | `diag_slow_momentum_energy` |
| Signal concentration | Top-$`k`$ coordinate energy | `topk_coord_energy_{k64,k256,k1024,1pct,5pct}` |
| Signal concentration | Independent gradient alignment | `{soap,actual}_indep_grad_cosine` |
| Rank collapse | Gram eigenvalue spectrum | `{row,col}_spectrum_norm` (16 log-spaced $`\lambda_i/\lambda_{\max}`$) |
| Rank collapse | Effective rank | `{row,col}_eff_rank`, `{row,col}_eff_rank_frac` |
| Rank collapse | Numerical rank | `{row,col}_numerical_rank_frac` ($`\lambda_i > 10^{-6}\lambda_{\max}`$) |
| Rank collapse | Condition number | `{row,col}_cond_number`, `{row,col}_log10_cond_number` |
| Noise suppression | Coordinate SNR proxy | `snr_{mean,median,p90}` |
| Noise suppression | Update energy by SNR decile | `snr_decile_energy` (10 bins, low→high SNR) |
| Noise suppression | Off-diagonal update energy | `offdiag_update_energy` |
| Noise suppression | Damping-dominated fraction | `damping_dominated_frac` |
| Noise suppression | Preconditioner amplification | `precond_amp_{max,p99}_over_median` |
| Noise suppression | Update stable rank | `soap_update_stable_rank` |
| Non-stationarity | Slow / fast momentum norms | `slow_momentum_norm`, `fast_momentum_norm` |
| Non-stationarity | Slow–fast & slow–grad alignment | `slow_fast_alignment`, `slow_grad_alignment` |
| Optimization | Weight & gradient norms | `weight_norm`, `grad_norm` |
| Optimization | Weight stable rank | `weight_stable_rank` |
| Optimization | Relative update magnitude | `rel_update_mag`, `soap_rel_update_mag` |
| Optimization | Radial update alignment | `{soap,actual}_radial_alignment` |
| Optimization | Relative activation change | `rel_activation_change` ($`\Vert \Delta W_t X\Vert _F / \Vert W_t X\Vert _F`$) |
| Optimization | Descent efficiency | `{soap,actual}_descent_eff`, `{soap,actual}_indep_descent_eff` |

## Unit Tests

```bash
python experiment-results/soaph-pr302/source/slow-ema-soap-muon44/test_slow_ema_soap_unit.py
```
