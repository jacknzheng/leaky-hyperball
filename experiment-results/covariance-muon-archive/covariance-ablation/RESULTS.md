# Covariance Muon from update 975

Both runs restored the same ordinary-Muon checkpoint at validation loss 3.66833496. Each used all 72 hidden matrices, the historical batches and learning-rate cooldown, and an inverse-square-root preconditioner refreshed every step. The historical ordinary-Muon and original weighted-covariance runs provide the references. This is one seed.

| Run | Validation at 1,000 | Validation at 3,250 | Outcome |
|---|---:|---:|---|
| Ordinary Muon, historical | 3.65738 | 3.27748 | Reference |
| Original every-step weighted covariance, historical | 3.89420 | 3.46003 | Reference |
| Plain input covariance | 3.61823 | 3.36175 | Completed |
| Weighted covariance with fixed weight norms | 3.90964 | — | Stopped at 1,000 |

Plain input covariance removed the division by each token’s squared output norm and retained matrix weight decay of 0.05. Its lead over ordinary Muon narrowed from 0.05873 at step 1,250 to 0.00611 at step 2,125. At the next matched evaluation, 2,250, ordinary Muon was ahead by 0.00359. Plain covariance finished 0.08427 above ordinary Muon and 0.09828 below the original every-step covariance arm.

The fixed-radius arm kept the original weighted covariance, skipped matrix decay, and stored a separate target norm for every matrix after completing update 976. It projected each matrix back to its target after every subsequent update. The maximum relative deviation from a target was 0.0000121%. Its validation loss rose 0.24131 above the initial best, exceeding the spike threshold.

| First update at 976 | Plain covariance | Fixed radius | Historical weighted covariance |
|---|---:|---:|---:|
| Actual update as a percentage of weight norm | 0.152% | 5.96% | 5.95% |
| Median matrix rotation | 0.037° | 3.22° | 3.22° |
| Median of each matrix’s largest preconditioner multiplier | 4.22 | 353.31 | 353.31 |

At step 2,001 the plain arm’s median maximum multiplier was 3.57, versus 65,961 in the historical weighted arm. The plain arm finished with a median maximum multiplier of 3.07 and a combined weight norm of 161.33. Its starting weight norm was 729.05. Removing the denominator prevented the observed amplification and kept turns small. It altered both direction and magnitude, so the advantage of the direction at a matched step size remains open.

Validation was measured at 975, 976, 980, 985, 1,000 and every 25 updates thereafter. An arm stopped at the first evaluation at least 0.20 above its own best, or more than 0.40 above historical ordinary Muon at a matched step. The fixed-radius arm triggered the first condition. The plain arm triggered neither condition.

[Validation plot](validation.png) · [Validation measurements](validation.csv) · [Per-step weight and update geometry](geometry.csv) · [Preconditioner measurements](spectrum-summary.csv) · [Trainer](source/train.py)

Both downloaded checkpoints matched the remote SHA-256 hashes and passed finite-value checks. The first training batch, probe, gradients and momentum matched the earlier every-step experiment on all eight ranks. RunPod reported the eight-H100 pod EXITED after retrieval. Estimated GPU rental cost was approximately $31 of the $75 cap. The existing network volume remains attached to the account.
