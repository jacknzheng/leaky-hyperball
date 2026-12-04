# Activation-SOAP-Muon Surgical Swap on Modded-NanoGPT Track 3 #44

## Summary

Controlled single-variable swap on [modded-nanogpt Track 3 #44 (PR #321, `clean-simplified-soaph`)](ref_track3_44.txt), preserving architecture, seed 0, initialization, PowerCool schedule, aux AdamW/Adam, `EMA_Nesterov`, `u/w`-floor (`0.3825`), radial brake (`0.5`/`1.0`), attention trust gate, and 12-iteration Newton–Schulz verbatim, while replacing **only**:

1. SOAP right-hand covariance `col_gg`: input activation second moment $`\frac{1}{N_{\text{sub}}} X^\top X`$ (1/8 batch = 65,536 tokens/step, shared across QKV) instead of gradient $`G^\top G`$, with Newton–Muon trace-scaled conditioning ridge (`cov_gamma = 0.2`).
2. SOAP eigenbasis second-moment denominator: Newton–Muon trace-scaled ridge $`\sqrt{\hat{V}_t + \gamma \cdot \operatorname{mean}(\hat{V}_t) + \varepsilon^2}`$ (`v_gamma = 0.01`, corresponding to $`\delta = \sqrt{0.01} = 0.10 \cdot \operatorname{rms}(\sqrt{\hat{V}_t})`$).

## Results (FineWeb Held-Out Validation, 10,485,760 Tokens, Seed 0)

| Run | Mode | Steps | First step $`\le 3.28`$ | Final val loss (step 2,900) | $`\Delta`$ vs Track 3 #44 | Training time | Hardware |
|---|---|---:|---:|---:|---:|---:|---|
| `track3_44_ref` | Gradient-SOAP (`G^T G`, `eps=1e-8`) | 2,900 | **2,740** (`3.27976`) | **3.273050** | `+0.000000` | 965.4 s | 8× H100 |
| `act_soap_muon44` | Activation-SOAP (`X^T X / N`, `cov_gamma=0.2`, `v_gamma=0.01`) | 2,900 | 2,800 (`3.27987`) | 3.277338 | `+0.004288` | 4,417.7 s | 4× A100 80GB |

![Activation-SOAP vs Track 3 #44 validation loss](validation-comparison.png)

## Key Observations

- **Early rank-starvation advantage confirmed:** At step 125, Activation-SOAP leads Track 3 #44 by **−0.00772 nats/token** (`4.44045` vs `4.44817`), consistent with having a full-rank 65,536-token input eigenbasis from step 0.
- **Mid-to-late deficit:** By step 250 (`+0.00366`) and step 375 (`+0.01119`), gradient-based $`G^\top G`$ overtakes activation covariance, and Activation-SOAP settles to a persistent **+0.00429 nats/token** deficit across steps 1,500–2,900 (winning 1 of 55 matched evaluation checkpoints).
- **Attention trust gate and SOAP alignment:** Median `attn.proj` trust gate averaged `0.321` (min `0.071`), and median SOAP-to-raw-momentum cosine alignment was `0.449` (IQR `0.409–0.494`).

## Reproduction

```bash
torchrun --standalone --nproc_per_node=4 experiment-results/activation-soap-muon44/train_act_soap_muon44.py \
  --mode act_soap --v-gamma 0.01 --cov-gamma 0.2 --act-frac 8 \
  --stop-step 2900 --out-dir experiment-results/activation-soap-muon44/runs/act_soap_muon44 \
  --run-id act_soap_muon44
```
