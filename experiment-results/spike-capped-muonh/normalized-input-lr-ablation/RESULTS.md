# Peak matrix LR ablation in normalized input-only MuonH (refresh-5, seed 0)

Three seed-zero runs ran sequentially on a single 4× NVIDIA H100 80GB HBM3 pod (`as7xcsawo2pyf7`, `CA-MTL-1`, Secure Cloud). The existing refresh-5 run at peak matrix LR `0.018` supplies the reference. All four runs have identical initial parameter hashes (`initial.json`) and rank-0..3 data batch hashes (`data-rank*.json`).

## Final validation loss (update 3,250)

| Peak matrix LR | Finished updates | Refreshes | Validation loss ↓ | Difference from 0.018 | Training seconds |
|---:|---:|---:|---:|---:|---:|
| 0.016 | 3,250 | 650 | [3.275240](lr_0.016/result.json) | +0.000869 | 1,457.8 |
| **0.018** (reference) | 3,250 | 650 | [**3.274371**](../normalized-input-refresh-ablation/refresh5/inner/result.json) | +0.000000 | 1,427.1 |
| 0.020 | 3,250 | 650 | [3.274645](lr_0.020/result.json) | +0.000274 | 1,439.0 |
| 0.022 | 3,250 | 650 | [3.275785](lr_0.022/result.json) | +0.001414 | 1,449.3 |

## Validation trajectory checkpoints

| Step | 0.016 | 0.018 | 0.020 | 0.022 | Best LR |
|---:|---:|---:|---:|---:|---:|
| 125 | 4.78822 | 4.77245 | 4.76950 | **4.75461** | 0.022 |
| 250 | 4.17446 | **4.16190** | 4.16971 | 4.17683 | 0.018 |
| 500 | **3.86726** | 3.87343 | 3.88162 | 3.89072 | 0.016 |
| 1,000 | **3.66012** | 3.67556 | 3.68249 | 3.70688 | 0.016 |
| 1,500 | **3.54561** | 3.55876 | 3.57243 | 3.58422 | 0.016 |
| 2,000 | **3.45322** | 3.46281 | 3.47446 | 3.48440 | 0.016 |
| 2,500 | **3.37270** | 3.37927 | 3.38578 | 3.39326 | 0.016 |
| 2,750 | **3.33383** | 3.33741 | 3.34209 | 3.34749 | 0.016 |
| 3,000 | **3.29868** | 3.29944 | 3.30156 | 3.30489 | 0.016 |
| 3,125 | 3.28353 | **3.28335** | 3.28421 | 3.28625 | 0.018 |
| 3,250 | 3.27524 | **3.27437** | 3.27465 | 3.27578 | 0.018 |

## Key observations

- **`0.018` remains the optimum** on seed 0 (`3.274371`), forming a clean U-curve across `[0.016, 0.018, 0.020, 0.022]`.
- **`0.020` is close behind** (`3.274645`, `+0.000274`), outperforming `0.016` (`3.275240`, `+0.000869`) and `0.022` (`3.275785`, `+0.001414`).
- `0.016` leads during mid-training (steps 500–3,000), while `0.018` and `0.020` overtake during the final 250 steps of linear LR cooldown.

[Trainer](train.py) · [Validation CSV](validation-comparison.csv) · [Runner script](run_all.sh) · [Master log](master.log)
