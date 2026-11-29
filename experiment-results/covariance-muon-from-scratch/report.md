# Normalized covariance Muon from initialization

Completed all **3250 updates** on seed zero, without loss-gap early stopping.
Final validation loss: **3.57825923**, versus existing Muon
**3.27747893**. Difference: **+0.30078030** (lower is better).

![Results](results.png)

The run started with fresh momentum and AdamW states. All 173 initial parameter
tensors were bit-identical to the baseline initializer on GPU, and the actual
training run's initial digests matched that independent audit. Initial validation
loss was 10.825837135314941, exactly the saved reference value.

The update, model and covariance function definitions match the prior normalized
continuation. Peak matrix LR .0275; matrix decay .05; original plateau and
cooldown to 3250; unchanged auxiliary AdamW. The full-batch relative covariance
uses floor max(1e-12,1e-6×global mean output energy), EMA .95 per refresh,
refresh every 25 updates beginning at update 1, and relative damping .01.
The polar factor is divided by its Frobenius norm before the outer inverse root;
there is no rectangular shape multiplier. Zero directions remain zero.

Initialization has zero projection matrices, so their covariance uses the floor
initially. This was retained rather than introducing a warmup. The first sampled
update had 24 matrices with floored tokens;
the last had 0. Spectrum and floor records
are in matrix-measurements.csv. This setting tests the full initialization/floor/EMA
interaction and does not isolate a single cause of any final loss difference.
At the last sampled update, the 24 initially-zero projection matrices had
median weight norm 0.000258154. The initial
covariance contribution still represented a median
68.90% of their
stored covariance trace. This fraction follows directly from the logged initial
trace and the stated EMA recurrence; it is not a causal ablation.


Runtime: eight H100 SXM GPUs, PyTorch 2.11.0+cu128, 524288 training tokens/update,
10485760 validation tokens; 12 layers, width 768, context 1024. Exact 19-file
training manifest checked. Python is 3.12 on Runpod, whereas the previous
continuation used Python 3.10. Hardware/runtime provenance is in run/config.json.
No baseline was rerun. This is an equal-update, single-seed comparison, not a
controlled same-machine speed benchmark or a multi-seed conclusion.

Median ordinary core step: 0.193 s;
refresh core step excluding startup: 1.174 s.
Total core training: 801.49 s; trainer wall time:
897.08 s. These exclude provisioning, installation and setup.

Validation: 3250 consecutive updates, 130 covariance refreshes and 9360 finite
matrix records audited. Nine numerical checks passed on the actual Torch build.
The full run exited zero; the final checkpoint's READY marker and all nine
state files were verified, including model/AdamW, 72 matrix optimizer states,
RNG, tensor shapes and source digest.

Checkpoint: `/workspace/covariance-from-start/checkpoints/step-3250` on the private Runpod network volume.

One startup attempt stopped before update 1 because an overly strict check
compared GPU loss to exact log(vocabulary). It already matched the historical
baseline; the check was corrected to that recorded GPU value. Failed logs were
preserved and training restarted from identical initialization. No optimizer,
floor or learning-rate setting was changed in response to training loss.

See experiment.md, source-audit.json, initialization-test.json, cpu-tests.json,
summary.json, run/metrics.jsonl, run/geometry.jsonl, run/config.json,
run/source.py and checkpoint-verification.json for reproducible evidence.

The temporary GPU pod was terminated after verification and local artifact retrieval.
The checkpoint remains on the existing private network volume; no further run was launched.
