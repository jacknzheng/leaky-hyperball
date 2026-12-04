# Slow-EMA-SOAP vs. PR #302 (`SOAPH`) — Matched 4× H100 Seed-1 Comparison

Exact single-rule swap on Track 3 Record #27 / PR #302 (`20260518_soaph`, [`source/train_soaph_pr302.py`](source/train_soaph_pr302.py)), preserving architecture, initialization, seed 1, AdamW aux groups, constant `momentum = 0.95`, Hyperball (`scale_invariant_update_`), `lr = 0.018`, `lr_steps = 3200`, `lr_power = 1.25`, `lr_floor = 0.0`, and `train_steps = 3125` verbatim on 4× `NVIDIA H100 80GB HBM3` (`PyTorch 2.8.0+cu128`).

- **Baseline (`pr302_baseline`):** $`\beta_s = 0.0`$, $`\beta_L = \beta_R = \beta_2 = 0.90`$, $`\gamma = 0`$, $`\sqrt{S_t} + \varepsilon`$ ([result.json](pr302_baseline/result.json))
- **Slow-EMA Undamped (`pr302_slow_ema_bs090_blr095_vg0`):** $`\beta_s = 0.90`$, $`\beta_L = \beta_R = 0.95`$, $`\beta_2 = 0.90`$, $`\gamma = 0`$, $`\sqrt{S_t} + \varepsilon`$ ([result.json](pr302_slow_ema_bs090_blr095_vg0/result.json))
- **Slow-EMA Damped (`pr302_slow_ema_bs090_blr095_vg001`):** $`\beta_s = 0.90`$, $`\beta_L = \beta_R = 0.95`$, $`\beta_2 = 0.90`$, $`\gamma = 0.01`$, $`\sqrt{S_t + \gamma \bar{S}_t + \varepsilon^2}`$ ([result.json](pr302_slow_ema_bs090_blr095_vg001/result.json))

## Validation Loss Trajectory (FineWeb-10B Held-Out, 10,485,760 Tokens, Seed 1)

| Step | PR #302 Baseline | Slow-EMA Undamped (`γ=0`) | Δ (`γ=0` − Base) | Slow-EMA Damped (`γ=0.01`) | Δ (`γ=0.01` − Base) |
|---:|---:|---:|---:|---:|---:|
| 0 | `10.82584` | `10.82584` | `+0.00000` | `10.82584` | `+0.00000` |
| 125 | `4.84056` | `4.93497` | `+0.09441` | `4.98780` | `+0.14724` |
| 250 | `4.16905` | `4.21720` | `+0.04815` | `4.25692` | `+0.08787` |
| 500 | `3.88092` | `3.89754` | `+0.01662` | `3.91697` | `+0.03605` |
| 1,000 | `3.68363` | `3.68970` | `+0.00607` | `3.69687` | `+0.01324` |
| 1,250 | `3.62485` | `3.62813` | `+0.00328` | `3.63604` | `+0.01119` |
| 1,750 | `3.51802` | `3.51953` | `+0.00151` | `3.52474` | `+0.00672` |
| 2,000 | `3.46609` | `3.46763` | `+0.00154` | `3.47195` | `+0.00586` |
| 2,500 | `3.36814` | `3.37039` | `+0.00225` | `3.37314` | `+0.00501` |
| 3,000 | `3.29129` | `3.29483` | `+0.00354` | `3.29771` | `+0.00642` |
| **3,125** | **`3.28141`** (`3,905.4s`) | **`3.28531`** (`3,920.1s`) | **`+0.00390`** | **`3.28817`** (`3,920.9s`) | **`+0.00676`** |

## Key 33-Metric Diagnostics (Median across all 72 Hidden Matrices)

| Metric | Step 125 (Base / Undamped / Damped) | Step 2,000 (Base / Undamped / Damped) | Step 3,125 (Base / Undamped / Damped) |
|---|---:|---:|---:|
| Precond amp (`max/med`) | `12.8×` / `13.2×` / `1.15×` | `6.76×` / `6.51×` / `2.77×` | `6.42×` / `6.06×` / `3.36×` |
| Update stable rank | `115.8` / `93.2` / `61.0` | `168.3` / `192.4` / `182.7` | `171.9` / `205.5` / `198.2` |
| Row eigvec rot (mean) | `0.0418` / `0.0215` / `0.0237` | `0.0303` / `0.0151` / `0.0155` | `0.0274` / `0.0134` / `0.0137` |
| 2nd-moment inconsistency | `0.0191` / `0.0064` / `0.0106` | `0.0207` / `0.0106` / `0.0101` | `0.0125` / `0.0075` / `0.0072` |
| Row eff. rank | `14.9` / `51.7` / `39.9` | `69.0` / `181.2` / `174.7` | `146.6` / `124.8` / `129.9` |
| Diag momentum (`diagM`) | `1.38%` / `23.7%` / `10.0%` | `0.56%` / `2.91%` / `2.88%` | `1.18%` / `12.5%` / `11.4%` |
| Diag raw grad (`diagG`) | `27.6%` / `10.6%` / `4.01%` | `2.47%` / `2.22%` / `0.87%` | `1.90%` / `0.46%` / `0.55%` |
| Coord SNR median | `0.01119` / `0.00716` / `0.00555` | `0.00959` / `0.00727` / `0.00726` | `0.01098` / `0.00804` / `0.00802` |
| Rel. activation change | `1.31%` / `1.43%` / `1.52%` | `0.475%` / `0.500%` / `0.501%` | `0.0159%` / `0.0168%` / `0.0160%` |

## Key Findings

1. **`v_gamma = 0.01` over-damping accounted for ~42% (`0.00286` nats) of the original `+0.00676` deficit.** Removing it restored preconditioner dynamic range (`13.2×` at step 125, `6.1–6.5×` late) and lifted late update stable rank above baseline (`192–205` vs `168–172`).
2. **The remaining `+0.00390` deficit is intrinsic to the $`H_t`$ basis (with $`\beta_{L,R}=0.95`$).** Undamped Slow-EMA closed to `+0.00151` at step 1,750–2,000 before losing `0.0024` nats back during late cooldown (steps 2,000–3,125).
3. **Mechanism (EoS curvature visibility vs. basis stability):** $`H_t = \text{EMA}(G_t)`$ cut eigenvector rotation 2×, second-moment inconsistency 2–3×, and raised momentum alignment (`diagM`) 5–17×, but averaging $`G_t`$ before squaring cancels zero-mean high-curvature oscillations (`diagG` up to 4× lower, coordinate `snr_median` 25–36% lower across the entire run, `rel_activation_change` +5–9% larger).
