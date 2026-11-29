# Covariance-aware Muon pilot: rejected at the tested learning rate

The requested optimizer was implemented and tested from the supplied step-975
checkpoint. At step 1250 its validation loss was **4.74431181**, versus **3.59924**
for the existing seed-zero standard Muon run: **+1.14507181 worse**. The +0.004
screening threshold was exceeded. No ordinary Muon rerun, inverse-covariance
ablation, LR sweep, or full continuation was launched.

![Pilot results](pilot-results.png)

| Completed updates | Covariance-aware loss | Existing Muon loss | Difference |
|---:|---:|---:|---:|
| 975 | 3.66833496 | Not logged at this step | — |
| 1000 | 7.20302582 | 3.65738 | +3.54564582 |
| 1125 | 5.56617785 | 3.62805 | +1.93812785 |
| 1250 | 4.74431181 | 3.59924 | +1.14507181 |

## What the measurements show

On the first update, the median matrix's full-batch relative feature displacement
was **0.7483 (74.8%)**; the range was
72.8%–150.7%. This includes actual parameter rounding and decay, with that layer's
inputs held fixed. The median weight displacement was **165.0% of the weight norm**.
The sampled whole-network relative feature displacement had median **201.7%**;
that is a different, 1024-token-per-owning-rank measure including upstream changes.

No tokens hit the output floor at any of the 11 covariance refreshes. The first
refresh's eigenvalues ranged from approximately **1.64e-8 to 0.04758** across matrices;
the median damped condition number was **1916**. Full per-matrix spectra summaries,
floor rates, damping, and update measurements are in `matrix-measurements.csv`.

The evidence points to a severe step-scale mismatch at nominal LR 0.0275. The outer
inverse square root sets a new scale, and the implementation deliberately retained
it. For intuition, with zero damping and an exact full-rank matrix sign, this
shape-scaled rule gives relative feature RMS = LR × sqrt(number of output rows).
For 768 rows, 0.0275 × sqrt(768) ≈ 0.762; for 3072 rows it is ≈1.524. Damping and
the approximate matrix sign change those values, but the measured first update
is close to these scales. Therefore the same numeric LR as ordinary Muon does
not mean the same size of feature change. This is a failure of the tested setting,
not evidence that every smaller-LR or differently scaled version must fail.

## Exact experimental choices

- Parent: seed 0, peak LR 0.0275, ordinary Muon prefix through update 975.
- Restored model, AdamW state, eight Muon momentum shards and random-number state;
  continued the original data-loader position and 3250-step cooldown.
- Same model, 524288 tokens/update, context 1024, and 10485760 validation tokens.
- G in the formula is the baseline's momentum/Nesterov blend: M=.95M+.05g,
  H=.05g+.95M. Q=msign(H P) P × sqrt(max(1,rows/columns)).
- P=(C+λI)^(-1/2), C=mean xxᵀ/max(||Wx||²,floor), bias excluded, all batch tokens
  across all eight ranks. Q/K/V have independent denominators.
- Floor=max(1e-12,1e-6 × global mean output squared norm).
- Refresh every 25 updates, first refresh initializes C, then .95/.05 EMA per refresh.
- λ=max(1e-12,.01 × trace(C)/input dimension). No trace normalization of C and
  no rescaling to match baseline updates. Preserve fixed weight decay .05.
- Baseline's 12 BF16 Newton–Schulz iterations; covariance, inverse root and outer
  multiplication use FP32. Eigenvalues below zero from roundoff are clipped.
- Covariance refresh uses a separate no-grad forward; training remains compiled.

The historical LR-0.0275 baseline finished at 3.27747893 after 3250 updates. Its
eight logged validation values before step 975 match the parent run to printed
precision. The model/training recipe and seed match, but identical checkpoint
tensors were not established. This is a historical comparison, not a new paired run.

## Timing and validation

Median ordinary core step: **0.189 s**.
Median covariance-refresh core step after the first: **1.252 s**.
First update: **34.94 s**, including compilation.
Successful-attempt core training: **97.64 s**; wall time through final validation:
**108.75 s**. These exclude provisioning, staging, the failed startup and final
checkpoint failure. Core time excludes extra feature-probe forward passes.
Historical baseline timing is not a same-machine speed comparison.

Verified **275 contiguous training updates**, **4 validations**, **11 refreshes**,
**792 matrix records**, finite measurements, and the executed source digest.
Eleven CPU numerical checks passed. The CPU checks used PyTorch 2.14.1; the GPU
pilot used the historical runtime PyTorch 2.11.0+cu128 on eight H100s.

## Execution failures and retained files

The first attempt ran out of GPU memory before its first update because eager
autograd retained large vocabulary-loss tensors. That failed log is retained.
The successful training attempt used a separate no-grad covariance pass and
reached the intended comparison step.

**There is no complete final checkpoint.** After final validation, a directory
creation race caused checkpoint saving to fail; the process exited 1. Only one
rank shard was written and no READY marker exists. The validated loss and feature
logs were already written and are intact. The current `train.py` fixes directory
creation ownership and saves measured results before checkpoint I/O. Its actual
save block passed a three-process CPU concurrency test; the fixed saver was not
rerun on GPUs. `pilot/source.py` is the exact code that produced the measurements;
it retains the original save bug for provenance.

All task-owned GPUs were released and an account inventory confirmed no active
GPU leases. Final billed cost was not available from the usage counter, which
still reported its pre-run billing timestamp; no exact spend is claimed.

Artifacts: `summary.json`, `validation.csv`, `matrix-measurements.csv`,
`pilot/metrics.jsonl`, `pilot/geometry.jsonl`, `pilot/config.json`,
`pilot/console.log`, `pilot/source.py`, `baseline-seed0-lr0.0275.log`,
`attempt1-oom/console.log`, corrected `train.py`, numerical and save tests.
