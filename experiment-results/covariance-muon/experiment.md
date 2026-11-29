# Covariance-aware Muon continuation

Approved pilot: seed 0, eight H100s, step 975 to 1250, peak LR 0.0275.
No new ordinary Muon training and no LR sweep. Existing baseline at step 1250:
3.59924. Final historical baseline at 3250: 3.2774789333343506.

Parent checkpoint: `LOCAL_HOME/Documents/Codex/2026-11-26/referenced-chatgpt-conversation-this-is-an/outputs/muon-radial/runs/s0-lr0.0275-adaptive/step-975`.
Parent source SHA256: a6715cd56fbdd8619f8f5f68d4a402f4ff85ce2d42214fc917adc7e9fa81febd.
The parent's first 975 updates are ordinary Muon, with constant decay 0.05.
All eight logged prefix validation values match the historical baseline to printed
precision. This is not a byte-for-byte equality claim for separately trained states.

Preserve model, AdamW, per-rank Muon momentum, RNG, deterministic settings, 524288
tokens/update, context 1024, 10485760 validation tokens, ordered shard manifest,
and linear LR cooldown from 975 through 3250. Auxiliary AdamW settings remain
embed/head/1D LR .7/.004/.015, betas .8/.95, epsilon 1e-10, decay .001.

For each hidden matrix, set M = .95 M + .05 G and H = .05 G + .95 M.
Then use Q = msign(H P) P × sqrt(max(1, rows/columns)), where
P = (C + λI)^(-1/2). Update W = (1 − LR × .05) W − LR × Q.
The msign approximation is the baseline's twelve BF16 Newton–Schulz iterations.
Outer multiplication and covariance arithmetic use FP32; no covariance trace
normalization or update-size matching is applied. Effective η in the requested
formula is the scheduled LR times the explicitly recorded shape multiplier.

At updates 976,1001,..., gather C_batch = mean xxᵀ / max(||Wx||², floor) over
all tokens and all eight ranks. Wx uses FP32 weights and the actual layer inputs,
excluding bias. Each matrix has its own denominator, including Q/K/V separately.
floor = max(1e-12, 1e-6 × GLOBAL mean ||Wx||²). Seed C with the first batch;
subsequent refreshes use C = .95 C + .05 C_batch (EMA is per refresh).
λ = max(1e-12, .01 × trace(C)/input_dimension). Symmetrize C, use eigh,
clip negative roundoff eigenvalues to zero, add λ, invert square roots.
Between refreshes retain P. Every token is included, with no sampling for C.

Question: does this unnormalized feature-sensitive geometry yield useful updates
from the inherited checkpoint at the baseline LR? An alternative is that its
outer inverse root increases update size enough to overwhelm any directional
benefit. Covariance spectrum and actual displacement distinguish these possibilities.
The spectral constraint does not fix average relative displacement or pure angle.

Measurements: train/validation loss; per-step core and total time; refresh flag;
matrix spectrum quantiles/extrema/condition, damping, floor fraction, raw gradient
norm, weight norm, optimizer-only and actual displacement norm. Exact fixed-input
full-batch relative squared displacement is trace(ΔW C_batch ΔWᵀ), with actual
ΔW including weight decay and FP32 parameter rounding. Separately log direct
fixed-input and whole-network before/after feature changes on one 1024-token
sequence per owning rank. Whole-network probes include biases and upstream updates;
these sampled measures are not the full-batch covariance measure.

After a startup OOM before the first update, refresh collection uses a separate
no-grad eager forward because covariance collectives must not enter a CUDA graph.
All training forward/backward passes retain compiled execution. This affects cost
and may cause floating-point differences between covariance and gradient activations; historical timing is context, not a
same-machine benchmark. Core timing excludes probe forward passes; total timing
includes the post-update probe and logging but not the pre-update probe. Overall
wall time includes all probes, validation, compilation, and final checkpointing.

Stop at step 1250 if gap > .004 versus historical baseline. A successful pilot
does not authorize a sweep or establish final-training benefit. Abort nonfinite
updates/losses as numerical failures. A separate 480-second trainer budget guard
saves a checkpoint if compute is running short, reporting budget-limited instead
of pretending the meaningful checkpoint was reached. Initial available allowance
was about $8.02. Preserve failures and raw logs.

Interpretation: lower pilot loss supports practical promise at this checkpoint,
but cannot isolate geometry from effective step size or establish a multi-seed
gain. Higher loss with much larger displacements identifies a scale/calibration
problem at the tested LR, not failure of every covariance-aware formulation.
No finite meaningful comparison means the optimizer hypothesis remains untested.
