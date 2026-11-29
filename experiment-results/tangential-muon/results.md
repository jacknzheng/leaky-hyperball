# Two Muon experiments at LR 0.0275

Both seed-0 runs completed 3,250 updates on eight H100 GPUs each. Projected Muon finished at **3.29013515** validation loss and constrained Muon at **3.29702926**. Lower is better. Constrained Muon was **0.00689411 worse** on this seed. It led during much of training, but lost that advantage near the end. This is a single-seed observation, not an estimate of the average effect across seeds.

| Variant | Seed | Steps | Validation loss | Training time | Measured run wall time |
|---|---:|---:|---:|---:|---:|
| Projected | 0 | 3250 | 3.29013515 | 14.53 min | 15.65 min |
| Constrained | 0 | 3250 | 3.29702926 | 19.52 min | 20.38 min |

Times sum the successful ten-update startup and continuation segments. Training time excludes validation; measured run wall time includes validation, checkpointing, and compilation within the trainer. These timers exclude GPU provisioning, process startup, data staging, intervening inspection, and failed startup attempts. Both GPU workers were confirmed released after their final checkpoints were saved. No execution blocker remains.

## What was held fixed

Both arms used the same initialization, seed, ordered FineWeb data, model, auxiliary AdamW settings, Nesterov momentum (.95), spherical rotation and raw-gradient log-radius rule. Peak matrix LR was .0275, followed by full linear cooldown over 3250 steps. α=1; c=√min(rows,columns), which is √768 for these matrices. Each update consumed 524288 tokens: 1703936000 total. Validation used the same 10485760 held-out tokens.

The direction was computed with the same converged 32-iteration FP32 polar approximation in both arms. Projected Muon removed the polar proposal's radial component afterward. Constrained Muon solved the scalar nuclear-norm dual to normalized tolerance 1e-4, mixing opposite-sign endpoint subgradients to handle nonsmooth/rank-deficient cases. The constrained implementation never silently switched to projected or clipped Muon.

Initialization and auxiliary settings follow the actual tuned-MuonH source: nonzero hidden weights, attn.proj scale 1.25, mlp.fc 1.5, mlp.proj 3; auxiliary LRs .910/.0064/.0195, betas (.8,.95), epsilon 1e-10, weight decay .001, cooldown fraction .85. The source's output head is also nonzero despite a stale zero-head comment. Matrix weight decay is replaced by the shared log-radius update. See `experiment.md`, `train.py`, `directions.py`, and each run's `config.json` for exact details and source hashes.

## Geometry and logging checks

Each arm has **9504 per-matrix records**, covering all 72 matrices at 132 sampled updates, and 39 distinct validation points. Raw logs, configuration hashes, resumed configuration equality, complete record counts, and numerical relationships were checked.

| Check | Projected | Constrained |
|---|---:|---:|
| Maximum measured vs intended angle error | 9.31e-09 radians | 9.31e-09 radians |
| Maximum log-radius update error | 2.67e-07 | 2.52e-07 |
| Largest logged tangent-direction spectral norm | 1.48042810 | 0.99999988 |
| Largest logged normalized dual gap | Not applicable | 9.9921846e-05 |
| Median relative weight-norm change | -0.108% | -0.067% |

Actual angular changes matched LR × tangent_norm / c. The constrained direction respected its unit spectral budget; projected directions exceeded it, reaching 1.48043. Enforcing that budget did not improve final loss in this run. The bound concerns D, not the entire finite weight displacement after spherical rotation and radius learning.

The CSVs include pre/post weight norm, raw mean-token gradient norm, raw-gradient and Muon-proposal radial components, intended and actual angle, angle/LR, learned radius change, and derived actual radial/tangential displacement sizes. `measurement-guide.md` defines every field. Whole-model norms and scheduled LR are retained in the raw JSONL logs.

## Baseline comparison and stopping decision

The existing repository's ten-run tuned Muon mean at step 3250 is 3.278659; its ten-run tuned MuonH mean is 3.278635. Relative to the MuonH mean, projected is +0.011500 and constrained is +0.018394. Both are more than .004 worse than these historical reference means.

These are **not matched-seed baseline controls**: the historical recipes and/or seeds differ, including polar precision and matrix LR. Therefore these numbers provide context rather than the originally requested matched baseline rejection test. No new baseline runs or LR sweep were launched in this requested two-run stage. Eligibility under the original matched-baseline gate remains unestablished. A stronger statistical conclusion would require paired baseline runs and additional seeds.

## Preserved artifacts

- `training-and-geometry.png`: loss, norms, radial components, and angles.
- `loss-difference.png`: same-step constrained minus projected validation loss.
- `projected-geometry.csv`, `constrained-geometry.csv`: all per-matrix measurements.
- `projected-loss.csv`, `constrained-loss.csv`: validation curves and timing.
- `runs/`: successful segments, original JSONL logs, configurations, and failed startup logs.
- `summary.json`, `verification.json`: machine-readable results and checks.
- `train.py`, `directions.py`, `test_directions.py`: executed trainer, optimizer solver, and numerical tests.

Final checkpoints, including model weights, Adam state, distributed Muon momentum/dual warm starts, RNG states, and manifests:

- Projected: `/scratch/checkpoints/jackzheng/tangential-muon-20261127/projected/step-3250`
- Constrained: `/scratch/checkpoints/jackzheng/tangential-muon-20261127/constrained/step-3250`

The first projected attempt failed before training because staging had not completed; an explicit shard-integrity gate was added. The first constrained attempt failed a spectral audit caused by inaccurate default FP32 CUDA SVD measurements on nearly orthogonal matrices. FP64 and an independent SVD driver identified the measurement issue; production audits use the verified driver. All successful training began fresh from seed 0 after those fixes. CPU reference checks covered 42 square, rectangular, rank-deficient, zero-gradient, pure-radial, nonsmooth, rotation, and radius cases. No failed attempt was counted as an optimizer-performance result.

## Notebook sync

Local deliverables and checkpoints are complete. The final optional notebook sync was rejected by automatic approval review because it would transfer the conversation and proprietary experiment findings to an external research notebook without specific authorization for that transfer. It was not retried or bypassed. Sync remains pending user approval; all GPU workers were already released before this rejection.
