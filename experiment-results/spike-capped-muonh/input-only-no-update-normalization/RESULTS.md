# Input-only MuonH without update normalization

Seed 0 reached update 3,250. The recorded stopping outcome was `completed`. The last validation at update 3,250 was 3.289326.

| Seed-zero run | Validation loss at the same update |
|---|---:|
| Modified input-only MuonH | 3.289326 |
| Normalized input-only MuonH | 3.274692 |
| Tuned Muon | 3.278141 |

![Validation curves](validation-comparison.png)

The trainer uses the previous run’s capped input preconditioner, Muon matrix-sign approximation and shape correction. It subtracts the learning rate times that direction, then projects the weights back to their initial matrix norm. The matrix learning rate starts at 0.018. The data, auxiliary AdamW settings and 3,250-update schedule match the previous seed-zero run. The weighted input covariance uses one eighth of each refresh batch, refreshes every 15 updates, and retains 95% of the previous estimate.

Training stops on a nonfinite loss, a validation rise of at least 0.20 above the best preceding evaluation, or a loss more than 0.40 above tuned Muon at a matched update. Validation is measured every 125 updates. No checkpoints were saved.

## Matrix measurements

Logs cover 72 hidden matrices, 3,250 updates and 217 covariance refreshes. The largest relative weight-norm change from its first logged value was 2.4e-07. Initial weights, first training and validation batches, dataset manifest and covariance sample fingerprints matched the completed normalized run.

| Matrix group | Median applied change at update 1 | Normalized run |
|---|---:|---:|
| attn.k | 0.48513 | 0.28650 |
| attn.proj | 0.48326 | 0.35746 |
| attn.q | 0.49285 | 0.28628 |
| attn.v | 0.47043 | 0.28633 |
| mlp.fc | 0.99730 | 0.85812 |
| mlp.proj | 0.49886 | 0.85834 |

The norm logs record the size of the proposed direction before the learning rate, the actual weight change after projection, and the resulting weight norm. Each is the square root of the sum of squared matrix entries. The spectrum logs contain the extreme eigenvalues of the weighted covariance and their raw ratio whenever the minimum is positive. A flag marks minima at or below matrix dimension × float32 machine epsilon × largest eigenvalue. Summary condition numbers use resolved ratios only.

[Per-update diagnostic summary](diagnostics-summary.csv) · [Validation comparison](validation-comparison.csv) · [Raw per-matrix logs](inner) · [Trainer](train.py)
