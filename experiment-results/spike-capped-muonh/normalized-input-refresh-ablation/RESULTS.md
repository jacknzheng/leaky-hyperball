# Covariance refresh interval in normalized input-only MuonH

Two seed-zero runs used a four-H100 rental each. The existing refresh-15 run supplies the reference. The table reports the last measured validation loss and its difference from refresh-15 at the same update.

| Refresh interval | Finished updates | Refreshes | Validation loss | Difference from refresh-15 | Training seconds¹ |
|---:|---:|---:|---:|---:|---:|
| 5 | 3,250 | 650 | 3.274371 | -0.000321 | 1,427.1 |
| 15 | 3,250 | 217 | 3.274692 | +0.000000 | 1,167.4 |
| 25 | 3,250 | 130 | 3.274996 | +0.000303 | 1,126.2 |

![Validation loss and gap to refresh-15](validation-comparison.png)

All three runs used the same seed, initial weights, FineWeb data, 524,288 tokens per update, peak matrix LR 0.018 and full linear matrix cooldown. AdamW rates and schedule matched. The normalized update applied the capped input brake inside the matrix sign, scaled the direction to the current matrix weight norm, and restored that norm after the step. Each refresh sampled one eighth of the current training batch and kept 95% of the preceding covariance estimate. This gives covariance half-lives of about 68, 203 and 338 training updates for intervals 5, 15 and 25.

The two new runs used rule A with validation every 125 updates. The run stops on nonfinite loss, a validation increase of at least 0.20 over its previous best, or a gap greater than 0.40 above tuned seed-zero Muon. Neither new trainer writes checkpoints. Each run records three matrix norms every step (proposal, applied change and weight), plus the smallest and largest covariance eigenvalues and their ratio at each refresh. Smallest eigenvalues below the FP32 resolution criterion are flagged in the logs.

¹ The trainer clock excludes validation. The new runs log per-update norms and per-refresh spectra, while the historical refresh-15 run has lighter instrumentation. Times also include setup work during the first updates.

[Trainer](train.py) · [Validation data](validation-comparison.csv) · [Refresh-5 diagnostics](refresh5/diagnostics-summary.csv) · [Refresh-25 diagnostics](refresh25/diagnostics-summary.csv)
