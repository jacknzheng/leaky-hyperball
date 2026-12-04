# Activation-SOAP-Muon (surgical swap on Track 3 #44)

**What this run changes:** starting from the modded-nanogpt Track 3 #44 record (PR #321, "clean-simplified-soaph", gradient-SOAP inside Muon), the right-hand (input-side) SOAP covariance is built from the layer's **input activations** $`X^\top X / N`$ instead of the gradient $`G^\top G`$, and both that covariance and the SOAP second-moment denominator get a trace-scaled ridge. Everything else (architecture, seed 0, schedules, Nesterov lookahead, trust gate, radial brake, u/w floor, 12-step Newton–Schulz) is kept verbatim.

## Update rule

For every SOAP-handled hidden matrix $`W \in \mathbb{R}^{m \times n}`$ (`mlp.fc`, `mlp.proj`, `attn.q/k/v`, `attn.proj`) with gradient $`G_t`$ and layer input $`X_t`$:

```math
\begin{aligned}
M_t &= \mu M_{t-1} + (1-\mu)\,G_t, \qquad U_t = (1-\mu)\,G_t + \mu M_t \\
P_t &= Q_L^\top U_t\, Q_R \\
V_t &= \beta_2 V_{t-1} + (1-\beta_2)\, P_t \odot P_t \\
D_t &= \sqrt{V_t + \gamma_v\,\operatorname{mean}(V_t) + \varepsilon^2} \\
\tilde U_t &= Q_L \,(P_t \oslash D_t)\, Q_R^\top \cdot \frac{\lVert U_t \rVert_{S4}}{\lVert Q_L (P_t \oslash D_t) Q_R^\top \rVert_{S4}} \\
O_t &= \operatorname{msign}(\tilde U_t)\cdot \sqrt{\max(1, m/n)} \\
O_t &\leftarrow O_t^{\perp} + s\, O_t^{\parallel}, \qquad s = 0.5 \text{ if the radial part pushes } \lVert W \rVert \text{ outward, else } 1 \\
O_t &\leftarrow O_t \cdot \max\!\Big(1, \frac{\rho\, \lVert W_t \rVert_F}{\lVert O_t \rVert_F}\Big) \\
W_{t+1} &= \big(W_t - \eta_t O_t\big)\cdot \frac{r_t}{\lVert W_t - \eta_t O_t \rVert_F}, \qquad r_t = \lVert W_t \rVert_F - \eta_t \frac{\langle O_t, W_t \rangle}{\lVert W_t \rVert_F}
\end{aligned}
```

Then the preconditioner state is refreshed (after the weight step, so it is used from the next step on):

```math
\begin{aligned}
L_t &= \beta\, L_{t-1} + (1-\beta)\, G_t G_t^\top \\
C_t &= \frac{1}{N} X_t^\top X_t \qquad \text{(Track 3 no. 44 reference: } C_t = G_t^\top G_t \text{)} \\
R_t &= \beta\, R_{t-1} + (1-\beta)\, C_t \\
\lambda_t &= \gamma_{\text{cov}}\, \frac{\operatorname{tr}(R_t)}{n} + 10^{-8} \\
Q_L &\leftarrow \operatorname{qr}(L_t\, Q_L), \qquad Q_R \leftarrow \operatorname{qr}\big((R_t + \lambda_t I)\, Q_R\big)
\end{aligned}
```

(On the first step $`Q_L, Q_R`$ come from a full eigendecomposition; afterwards one QR power-iteration step per update, with columns first re-sorted by their Rayleigh quotients and $`V`$ permuted to match.)

Source: `train_act_soap_muon44.py:L420-L509` (damping, eigenbasis, preconditioning, covariance EMA), `train_act_soap_muon44.py:L544-L622` (Muon step: momentum, trust-gate blend, msign, radial brake, u/w floor, radius rescale), `train_act_soap_muon44.py:L139-L173` and `L1129-L1137` (activation covariance collection). Reference rule: `ref_track3_44.txt:L356-L401`.

**Where the two runs differ (only these lines):**

| Piece | Track 3 #44 reference (gradient-SOAP) | Activation-SOAP (this run) |
|---|---|---|
| Right covariance sample $`C_t`$ | $`G_t^\top G_t`$ | $`X_t^\top X_t / N`$ on a random 1/8 of the batch |
| Ridge on $`R_t`$ before QR | none | $`\lambda_t = 0.2 \cdot \operatorname{tr}(R_t)/n + 10^{-8}`$ |
| Denominator $`D_t`$ | $`\sqrt{\max(V_t, \varepsilon^2)}`$ | $`\sqrt{V_t + 0.01\,\operatorname{mean}(V_t) + \varepsilon^2}`$ |

How the trust gate enters: for `attn.proj`, $`\tilde U_t`$ is replaced by a norm-preserving blend $`U_t + g\,(\tilde U_t - U_t)`$, where the gate $`g \in [0,1]`$ measures how well the SOAP direction agrees with the raw momentum and the gradient (clamped to $`[0.45, 0.85]`$ until step 1,375, fading to $`[0, 1]`$ by step 1,625). For `attn.q/k/v` the gate is fixed at 1. Source: `train_act_soap_muon44.py:L353-L389`. This is unchanged from the reference.

| Symbol | Meaning |
|---|---|
| $`W`$ | a weight matrix of shape $`m \times n`$ (outputs × inputs) |
| $`G_t`$ | gradient of the loss with respect to $`W`$ at step $`t`$ |
| $`X_t`$ | the inputs that flowed into this layer (one row per token), from an extra no-grad forward pass on 1/8 of the batch at the lookahead weights, averaged over the 4 GPUs. `q`, `k`, `v` share the same $`X`$ |
| $`N`$ | number of tokens in that sub-batch (summed over GPUs; about 65,536) |
| $`M_t`$, $`U_t`$ | momentum buffer and the Nesterov-style "look-ahead" momentum that actually gets used |
| $`\mu`$ | momentum coefficient: ramps 0.85 → 0.95 over the first 300 steps, back to 0.85 over the last 200 |
| $`L_t`$, $`R_t`$ | running averages of left (output-side, $`m \times m`$) and right (input-side, $`n \times n`$) covariance |
| $`Q_L`$, $`Q_R`$ | the "rotated coordinate systems" (eigenvectors) of $`L`$ and $`R`$; SOAP works in these coordinates |
| $`P_t`$ | the momentum written in that rotated coordinate system |
| $`V_t`$ | per-entry running average of $`P_t^2`$ (Adam-style second moment in the rotated coordinates) |
| $`\oslash`$, $`\odot`$ | element-wise divide / multiply |
| $`\beta_2 = \beta`$ | 0.90, EMA rate for $`V`$, $`L`$, $`R`$ |
| $`\gamma_v`$ | 0.01, ridge on $`V`$ as a fraction of its mean, so tiny entries cannot blow up the division |
| $`\gamma_{\text{cov}}`$ | 0.2, ridge on $`R`$ as a fraction of its average diagonal (its "average variance") |
| $`\varepsilon`$ | 1e-8 |
| $`\lVert \cdot \rVert_{S4}`$ | $`\lVert A^\top A \rVert_F^{1/2}`$ (code: `gram_frobenius_norm_estimate`); the preconditioned matrix is rescaled to the momentum's size in this norm |
| $`\operatorname{msign}`$ | "matrix sign": keep the singular vectors, set every singular value to 1; computed with 12 Newton–Schulz iterations |
| $`O^\parallel`$, $`O^\perp`$ | the part of the update pointing along $`W`$ itself (changes its length) and the rest (rotates it) |
| $`\rho`$ | 0.3825, the minimum update-to-weight size ratio (the "u/w floor") |
| $`\eta_t`$ | Muon learning rate 0.0375, held flat then decayed as $`c\,(2900 - t)^{1.2}`$ ("PowerCool") |
| $`r_t`$ | the weight norm the step is allowed to produce; the weight is rescaled back to exactly this length |

Note: because the ridge $`\lambda_t I`$ is a multiple of the identity, it does not change the eigenvectors of $`R_t`$. In the code it is only applied inside the eigenbasis refresh (`soap_eigenbasis`, `soap_basis_qr`), where it slows the one-step QR power iteration and keeps the QR well-posed when some input channels are dead (ReLU² zeros). The stored EMA $`R_t`$ itself is undamped.

## Settings

| Setting | Value |
|---|---|
| Base record | Track 3 #44 (PR #321, `clean-simplified-soaph`), see `ref_track3_44.txt` |
| Mode | `act_soap` |
| Seed | 0 |
| Steps | 2,900 (`stop_step` 2,900) |
| `cov_gamma` / `v_gamma` / `act_frac` | 0.2 / 0.01 / 8 |
| SOAP basis refresh | every step (`SOAP_PRECONDITION_FREQUENCY = 1`) |
| Hardware | 4× A100 80GB (reference: 8× H100) |
| Validation | FineWeb held-out, 10,485,760 tokens |

Launch command:

```bash
torchrun --standalone --nproc_per_node=4 experiment-results/activation-soap-muon44/train_act_soap_muon44.py \
  --mode act_soap --v-gamma 0.01 --cov-gamma 0.2 --act-frac 8 \
  --stop-step 2900 --out-dir experiment-results/activation-soap-muon44/runs/act_soap_muon44 \
  --run-id act_soap_muon44
```

## Results

| Run | Validation loss (update 2,900) | First update with val ≤ 3.28 | Δ vs reference | Files |
|---|---:|---:|---:|---|
| Track 3 #44 reference, gradient-SOAP, seed 0 | 3.27305 | 2,740 | 0 | [`ref_track3_44.txt`](ref_track3_44.txt) |
| Activation-SOAP (`cov_gamma=0.2`, `v_gamma=0.01`), seed 0 | 3.277338 | 2,800 | +0.004288 | [`runs/act_soap_muon44/`](runs/act_soap_muon44/) |

Activation-SOAP leads early (−0.0077 at step 125) but falls behind by step 250 and stays about +0.0043 behind from step 1,500 to the end. It is also about 4.6× slower in wall-clock (4,417.7 s on 4× A100 vs 965.4 s on 8× H100; hardware differs, so this is not a clean speed comparison). Full write-up: [`RESULTS.md`](RESULTS.md).

![Activation-SOAP vs Track 3 #44 validation loss](validation-comparison.png)

## Files

| File | What it is |
|---|---|
| [`train_act_soap_muon44.py`](train_act_soap_muon44.py) | trainer (`--mode act_soap` or `grad_soap`) |
| [`ref_track3_44.txt`](ref_track3_44.txt) | Track 3 #44 reference source and log (reference curve) |
| [`seed_track3_44_baseline.py`](seed_track3_44_baseline.py) | creates the live tracking tables and seeds them with the Track 3 \#44 reference curve |
| [`test_act_soap_unit.py`](test_act_soap_unit.py) | unit tests for damping / preconditioning |
| [`act_soap_muon44_experiment.ipynb`](act_soap_muon44_experiment.ipynb) | experiment notebook |
| [`runs/act_soap_muon44/`](runs/act_soap_muon44/) | `config.json`, `result.json`, `validation.jsonl`, `trainer.log` |
| [`RESULTS.md`](RESULTS.md) | results write-up |
| [`validation-comparison.png`](validation-comparison.png) | validation curve plot |
| [`table_ids.json`](table_ids.json) | experiment-tracking table IDs |
