# Input-only MuonH from seed zero

The run completed **3,250 updates** with final validation loss **3.274692**. The table compares runs at the same update. Lower validation loss is better.

| Method | Final validation loss | Input-only loss minus reference |
|---|---:|---:|
| Input-only MuonH, seed 0 | 3.274692 | — |
| Same brake twice, seed 0 | 3.280080 | -0.005387 |
| Tuned Muon, seed 0 | 3.278141 | -0.003448 |
| Tuned MuonH, 10-run mean | 3.278635 | -0.003943 |

![Validation curves and loss differences](validation-comparison.png)

The trainer uses the stopped run's configuration, including the same seed, initial weights, FineWeb shards, 524,288 training tokens per update, and 10,485,760 validation tokens. The direction is `msign(M B)`. Capped gain is 1 up to the average variance and falls as the inverse square root above it. Covariance uses a random one-eighth of the batch every 15 updates, with 95% retention per refresh. Peak matrix LR is 0.018 with full linear cooldown. AdamW embedding, head and one-dimensional rates are 0.910, 0.0064 and 0.0195, with 85% cooldown.

Initialization, first training and validation batch fingerprints and all 66 overlapping covariance sample digests on each of four ranks matched the stopped run. Across the eight shared validation evaluations through step 875, the maximum absolute loss difference was 0.0107691. The full run processed 1,703,936,000 tokens and completed 217 refreshes.

The model and optimizer checkpoint at update 990 was downloaded and verified against source checksums. It contains the shared model and AdamW state, plus four files holding the distributed MuonH state and RNG. The final checkpoint was disabled during training at the user's request. After the final validation, a pre-existing empty lock file blocked the trainer's exclusive checkpoint-directory creation, so the raw log ends with a file-exists error. The reported endpoint is reconstructed from the complete 3,250-step training log and the saved validation record. The training trajectory was uninterrupted. The local checkpoint is under `checkpoints/step-990/` and excluded from Git.

[Trainer](train.py) · [Configuration](inner/config.json) · [Validation comparison](validation-comparison.csv)
