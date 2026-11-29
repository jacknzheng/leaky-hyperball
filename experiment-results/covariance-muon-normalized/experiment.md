# Frobenius-normalized covariance-aware Muon

User authorized this normalized variant after seeing the first pilot's excessive
feature displacement. Run only the normalized seed-0 pilot; reuse existing Muon.

Use the same original step-975 checkpoint, LR 0.0275, data order, model, momentum,
AdamW state, decay 0.05, and 3250-step cooldown. Continue to step 1250 and stop if
loss is more than .004 worse than the existing baseline (3.59924 at step 1250).

The sole optimization change from the previous pilot is:

    M = .95 M + .05 G
    H = .05 G + .95 M
    O = approximate_msign(H P)
    Q = (O / max(||O||F, 1e-30)) P
    W_next = (1 - LR*.05) W - LR*Q

No rectangular shape multiplier. If O is zero, Q is zero. P is unchanged:
the inverse square root of the EMA covariance plus relative damping .01.
Refresh every 25 updates, seed covariance from the first full batch, then use
.95 previous / .05 fresh per refresh. All tokens and all ranks contribute.
The output-squared-norm floor remains max(1e-12,1e-6*global mean output energy).
The covariance is not trace normalized. The baseline's twelve BF16 Newton–Schulz
iterations remain; normalize their actual output in FP32 before multiplying by P.

Prediction: first-update optimizer-only relative feature RMS should be at most
0.0275 up to numerical error, since P is fresh and damping is positive. Later
EMA/periodic estimates need not enforce the current-batch bound. Decay adds to the
actual parameter displacement. Whether this improves validation loss is open.

Log the prior loss, spectrum, displacement and time measurements, plus the polar
factor's original and normalized Frobenius norms and feature-RMS/LR ratio.
Keep separate new output paths. Use the corrected single-rank directory creation
and synchronize before saving all shards; verify READY and all nine state files.
The corrected save block already passed a three-process CPU test; repeat against
this normalized trainer before launch. The original run's failed saver is retained
in its own executed-source snapshot.

No baseline training, inverse-covariance ablation, or LR sweep. The trainer guard
is 300 seconds, based on the prior pilot's 109 seconds through final validation.
The account counter is stale and excludes at least some earlier usage; it must not
be reported as a fresh $8 available. Check launch acceptance and release promptly.
