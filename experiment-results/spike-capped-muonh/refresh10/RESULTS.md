# Refreshing the weighted covariance every 10 updates

With the same seed, initialization and training data, refreshing every 10 updates finished at **3.280486** validation loss, **0.000407 higher** than refreshing every 15 (3.280080). Lower loss is better. Both runs completed 3,250 updates and 1,703,936,000 training tokens.

| Training update | Refresh every 10 | Refresh every 15 | Difference (10 minus 15) |
|---:|---:|---:|---:|
| 125 | 4.751747 | 4.745158 | +0.006588 |
| 1,000 | 3.673191 | 3.673743 | -0.000552 |
| 1,625 | 3.542303 | 3.539790 | +0.002513 |
| 2,250 | 3.426764 | 3.425539 | +0.001225 |
| 3,250 | 3.280486 | 3.280080 | +0.000407 |

![Validation loss and paired loss difference](validation-comparison.png)

## What changed

Both runs apply the same capped matrix B twice in `D = msign(M B) B`. The matrix learning rate starts at 0.018 and follows the full tuned MuonH linear cooldown. Both use the same auxiliary AdamW settings, 12 Newton–Schulz iterations and fixed-radius update. Each covariance refresh samples 16 of the 128 sequences on each of four GPUs, giving 65,536 tokens from the current 524,288-token batch. Both runs train on every token in each batch.

The 10-update interval gives **325 refreshes** compared with **217** at the 15-update interval. Both retain 95% of the previous estimate at each refresh. In training updates, the time for the contribution of an old observation to halve drops from about **203 to 135**. This experiment changes how frequently fresh samples enter and how quickly old samples lose weight.

I checked that the saved initialization, dataset manifest, and first training and validation batch fingerprints match on all four GPUs. The sampled sequence indices reproduce the logged digests at every refresh, including the **109 updates** at which both runs refresh. Validation uses the same 10,485,760 held-out tokens. One paired seed measures the difference for this training trajectory.

| Diagnostic | Every 10 | Every 15 |
|---|---:|---:|
| Matrix-refresh observations | 23,400 | 15,624 |
| Median fraction of directions braked | 10.5% | 10.8% |
| Median proposal norm retained by the outer brake | 97.0% | 96.9% |
| Recorded training time, minutes | 19.86 | 18.52 |

Training time excludes validation and includes compilation overhead. The runs used separate four-H100 rentals.

## Where the weight update went

The 10-update run had higher validation loss at 24 of 26 evaluations after initialization. Its largest difference in output movement appeared early in the attention and feed-forward output projections. For example, at update 481 in block 6’s attention output projection, the top input direction’s estimated variance was 76.6 times the matrix mean with refresh-10 and 169.0 times with refresh-15. The inverse-square-root rule gave that direction a gain of 0.1143 and 0.0769, respectively. The output change for a unit input in that direction was 0.001081 versus 0.000618, a 75% increase. Total weight movement differed by just 0.009%.

![Estimated spike, applied gain, and output movement through update 1,000](early-spike-gain-movement.png)

Across the nine shared refreshes from updates 391 to 631, the median paired increase in top-direction output movement was **77.1%** for attention output and **32.9%** for feed-forward output. Total weight movement increased by **0.04%** and **0.02%**, respectively. Each comparison pairs the same layer and update. Each run supplies its own top input direction, which can rotate as training progresses. The validation gap was already present at update 125, before this movement difference became large, so the measurements leave its initial cause open.

![Movement along the top and median input directions and total weight movement](early-movement-breakdown.png)

[Full-training metric curves](refresh-metrics.png) · [Paired measurements by layer family](paired-layer-metrics.csv)

[Validation data](validation-comparison.csv) · [Trainer](train.py) · [Configuration](same-brake/config.json) · [Result](same-brake/result.json) · [15-update reference](../RESULTS.md)
