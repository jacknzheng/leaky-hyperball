# Soft angular run: stopped at user request

One seed-0 run used the original soft update with the explicitly labeled input-only, damped, periodically refreshed metric. No capped/coherence variant or sweep was run. The user removed the validation-gap stopping rule before launch, then explicitly stopped the run.

The last completed and saved training update is **2225**. There are **1250 contiguous updates**, **11 validation measurements**, and **3600 per-matrix records** (72 matrices at each of 50 refreshes, from 976 through 2201). All seven raw run files were copied locally and SHA256-verified against the persistent-volume originals. See `log-verification.json` and `remote-log-checksums.sha256`.

| Validation step | Soft loss | Historical Muon | Difference |
|---:|---:|---:|---:|
| 975 | 3.66833 | — | — |
| 1000 | 7.75909 | 3.65738 | +4.10171 |
| 1125 | 7.62549 | 3.62805 | +3.99744 |
| 1250 | 7.05659 | 3.59924 | +3.45735 |
| 1375 | 6.72845 | 3.57409 | +3.15436 |
| 1500 | 6.61515 | 3.54383 | +3.07132 |
| 1625 | 6.55631 | 3.52542 | +3.03089 |
| 1750 | 6.50513 | 3.50145 | +3.00368 |
| 1875 | 6.46551 | 3.48138 | +2.98413 |
| 2000 | 6.43450 | 3.46014 | +2.97436 |
| 2125 | 6.39329 | 3.44164 | +2.95165 |

## Saved measurements

`matrix-metrics.csv` and the unmodified `run/geometry.jsonl` contain pre/post weight Frobenius norms, exact weight spectral norms, raw mean-token gradient norms, momentum-buffer and Nesterov-blend norms, actual and optimizer-only update Frobenius norms, exact actual-update spectral norms, gradient–momentum cosine, signed radial update and radial fraction, actual/local-predicted feature angles, input-metric dual norms, covariance spectra/condition/damping and denominator-floor rates. Each row names its matrix and training step.

`run/metrics.jsonl` records every completed step's training loss, timing, tokens, LR, λ and memory, plus validation evaluations. `run/gpu.csv` records all eight GPUs every five seconds. `run/calibration.json`, `run/config.json`, `run/source.py`, `dataset.json`, checkpoint checksums and the experiment plan preserve provenance.

## What happened

The first aggregate finite feature angle was 0.010216786 radians against the Muon calibration target 0.010216786; λ_base was 0.13949136. Calibration succeeded. Training loss stayed near 3.7 for the first three updates, then rose to 3.9454 at 979, 10.3831 at 980 and 18.7690 at 981. It subsequently recovered partially, but remained far above the baseline.

One observed example is block 0's attention-key matrix: weight norm was 63.13 before update 976 and 26322.23 after update 1001. Its Nesterov-blend norm increased from 0.000420 at 976 to 0.463747 at 1001; the input-metric dual norm increased from 0.03008 to 38.35775. These are sampled measurements, not a complete record of the burst.

The leading explanation is amplification and feedback in the preconditioned, unnormalized update: matching one initial average angle does not control later gradient changes, per-layer movement, or loss curvature. The metric was held fixed during the initial burst, and its condition numbers initially reached 46511. Detailed geometry is sampled every 25 updates, so the exact cause at updates 979–981 is not identified. No diagnostic replay or second training run was performed.

The denominator floor first became active in the sampled record at step 1001 and later affected up to 95.75% of inputs in a layer. This is a material limitation: later behavior tests a heavily regularized metric for those inputs. No nonfinite flags were recorded before the user stopped compute.

## Stop and storage status

RunPod pod `0aibhpvor23u2s` is EXITED. A separate file-retrieval-only pod was terminated after the verified copy; no running pods remain. No final trained-model checkpoint was written because the run was interrupted; the original step-975 checkpoint and all flushed logs remain on network volume `3f1385ja4h` in CA-MTL-1. The 100 GB volume remains billable (the guide estimates approximately $7/month) until deleted. This is an incomplete run, not a final-loss result.

![Loss history](loss.png)

![Geometry measurements](geometry.png)
