# Covariance Muon cadence: audit and proposed experiment

Status: all three approved cadence runs completed through update 3250, retaining the step-975 fork and intermediate step-1250 states. Both temporary Runpod pods were terminated after local verification. See RESULTS.md, completion-verification.json and execution.json for the outcomes, checks and cost estimate. The initial planning inventory and pilot-only approval below are historical; they do not describe current execution status.

## What is verified

The local step-975 checkpoint contains READY plus common.pt and eight rank files. All model, AdamW and momentum tensors are finite. All 72 hidden weight matrices have nonzero norms, from 57.42189484 to 147.40119577. Each rank owns nine momentum states, with no covariance state. CPU and GPU random-number states are present. File SHA256 fingerprints and the per-matrix radii are in checkpoint-audit.json.

The matching source digest is a6715cd56fbdd8619f8f5f68d4a402f4ff85ce2d42214fc917adc7e9fa81febd. The source selects ordinary Muon while step < 975 and saves step 975 before the next update. Thus the checkpoint's `adaptive` label names the planned continuation, not the optimizer used for its first 975 updates. Eight prefix validation records match the historical ordinary-Muon baseline to printed precision.

The normalized pilot records this same parent configuration, starting at 975. The subsequent normalized continuation resumes that pilot at 1250. This supports a healthy ordinary-Muon fork, not a fork of the failed unnormalized covariance run. However, the historical pilot did not record input checkpoint file hashes. Byte identity between its input and today's local copy, or between this checkpoint and the separately trained historical baseline, is not established. The new three-arm execution restored the step-975 loss exactly and matched first-update hashes across its arms. This does not retrospectively establish historical checkpoint-byte identity.

At the initial planning audit, Runpod's inventory returned one EXITED pod, soft-angular-original-seed0 (0aibhpvor23u2s), and one 100 GB network volume, soft-angular-20261127 (3f1385ja4h). There were no running pods at that initial audit. The eight-H100-SXM Secure capacity query returned NONE. The quoted rate is $4.39/GPU-hour, or $35.12/hour for eight. No pod had been created, resumed or queued at that initial audit. The later approved launch and current resource status are recorded in execution.json and README.md. Historical volume contents were not inspected.

## Question and competing explanations

Does a more recent estimate of relative feature covariance improve normalized covariance Muon after switching from the same healthy ordinary-Muon state at update 975?

A covariance estimate is a map of which input directions are sensitive to movement. A stale map may point updates in an unsuitable direction or give them the wrong size. More frequent refreshes may help. Alternatively, faster refreshes also shorten smoothing memory and may simply make updates noisier. Weight growth, damping and numerical approximations may dominate both effects.

Existing Muon and interval-25 results are historical references, not newly matched same-machine runs. Their missing tangent/probe measurements cannot be reconstructed by rerunning them without new authorization. This is a shared-checkpoint switching experiment. It does not establish performance from initialization or performance after each optimizer has independently settled into a particular regime.

## Existing files and required changes

Original prefix and ordinary-Muon rule:
`LOCAL_HOME/Documents/Codex/2026-11-26/referenced-chatgpt-conversation-this-is-an/outputs/muon-radial/train.py`

Normalized covariance update, collector and measurements:
`LOCAL_HOME/Documents/Codex/2026-11-27/referenced-chatgpt-conversation-this-is-an-2/outputs/covariance-muon-normalized/train.py`

Continuation checkpoint handling and covariance-only output-head skip:
`LOCAL_HOME/Documents/Codex/2026-11-27/referenced-chatgpt-conversation-this-is-an-2/outputs/covariance-muon-normalized/continuation/train.py`

The existing normalized trainer already exposes refresh interval and EMA, but couples accumulation, inverse computation and measurements to the same refresh flag. It records weight and update norms and spectrum summaries only on refresh steps. Required changes are independent measurement cadence, tangent/angle logging, full eigenvalue storage, and stricter input fingerprints. Separate accumulation/inverse clocks are a subsequent controlled extension. Work should use a new isolated output directory and preserve all historical trainers and logs.

## First comparison

Exactly three fresh covariance branches (15, 5 and 1) from the identical step-975 checkpoint; first trained update is 976. All covariance arms initialize from the same full batch at update 976, without inheriting covariance from previous experiments.

| Arm | Accumulate covariance every | Recompute inverse root every | EMA old-state weight | EMA half-life in optimizer steps |
|---|---:|---:|---:|---:|
| Healthy ordinary Muon — existing results only | N/A | N/A | N/A | N/A |
| Normalized covariance reference — existing results only | 25 | 25 | .95 | 337.8 |
| Normalized covariance A | 15 | 15 | .95 | 202.7 |
| Normalized covariance B | 5 | 5 | .95 | 67.6 |
| Normalized covariance C | 1 | 1 | .95 | 13.5 |

EMA means exponential moving average: retain 95% of the old estimate and add 5% of a fresh estimate each refresh. Refreshes occur at 976 + k × interval; preserve this phase across checkpoint resumes.

Keep peak LR .0275 and the original cooldown to update 3250; do not compress the schedule for a shorter pilot. Keep matrix decay .05, momentum/Nesterov blend, relative damping .01, denominator floor max(1e-12, 1e-6 × global mean output energy), 12 BF16 Newton–Schulz iterations, all-token/all-rank covariance, auxiliary AdamW, data order, batch 524288 tokens, context 1024, validation 10485760 tokens, eight-rank ownership, model, dtype and deterministic settings.

Let H be the inherited-momentum/Nesterov direction, P the damped inverse square root, and O = approximate_msign(H P). The covariance proposal remains −LR × (O / ||O||F) P, followed by the existing decay/application semantics. Here ||·||F is the square root of the sum of squared matrix entries. Keep zero directions zero.

| Variable | Treatment and why |
|---|---|
| Checkpoint, optimizer state and batches | Identical; avoids confusing prior training history with cadence |
| Refresh interval | Varied as requested |
| EMA per refresh | Fixed .95; memory in training steps therefore changes and remains a confound in this first comparison |
| LR, decay, damping and floor | Fixed; avoids silently correcting one arm's update size |
| Applied update and weight size | Measured, not matched; size changes may mediate the observed effect |
| Hardware/runtime | Matched across new runs; historical baseline is contextual only |
| Probe cadence | Identical across arms and independent of refresh; avoids measuring different subsets of training |

## Measurements, including tangent size

For one matrix, W is its value before the update and Δ = W_after − W_before is its actual displacement. Treat matrix entries as coordinates of one long vector. Dot(A,B) means sum of A_ij × B_ij.

- r = ||W||F
- signed radial movement = dot(W,Δ) / r
- Δ_radial = [dot(W,Δ) / r²] W
- Δ_tangent = Δ − Δ_radial
- tangent size = ||Δ_tangent||F
- relative tangent size = ||Δ_tangent||F / r
- update size = ||Δ||F; relative update size = ||Δ||F / r
- actual weight turn = atan2(||Δ_tangent||F, r + signed radial movement)

Example: W = (3,4), so r = 5. If Δ = (−.4,.3), its dot product with W is zero: all .5 units of the update are tangent, relative tangent size is .1, and the actual angle is atan(.1) ≈ 5.71°. If Δ = (.3,.4), the .5-unit update is entirely radial and the angle is zero. Equal total update sizes can therefore mean very different learning motions.

Record these separately for the optimizer-only proposal and final actual displacement. For radius-constrained follow-ups also record the decayed tentative update before projection. Decompose relative to the old W in all cases. Record pre/post weight norms and radius error. Zero norms or zero post-update features must be flagged; do not invent angles by silently inserting a denominator floor.

Cheap weight/update/tangent norms: all 72 matrices every optimizer step, using buffered logging to avoid one host synchronization per scalar. Aggregate with square-root-of-sum-of-squares where appropriate, while retaining per-matrix records and layer-family summaries so large layers cannot hide a small-layer failure. Retain signed radial movement, tangent fraction, actual angles and per-layer ratios rather than presenting only a global norm.

Covariance: preserve the full sorted eigenvalue vector of the EMA covariance at each inverse refresh; also report min, max, median, quantiles, trace, negative-roundoff count, damping, raw condition (infinite/undefined if nonpositive minimum), damped condition and maximum inverse-root amplification. Label fresh-batch covariance, stored EMA covariance and cached inverse age separately. Save full current/EMA spectra at common diagnostic steps when comparing these objects; charge extra eigendecompositions to diagnostics. Full spectra must not silently be reconstructed from quantiles. Explicitly log ||QP||F / (||Q||F ||W||F), computed from the existing normalized proposal before LR/decay; flag zero-Q cases as undefined. This factor equals the optimizer-only relative weight movement divided by LR, before decay and rounding.

Floor: absolute denominator floor, global mean output energy, fraction of tokens floored and minimum output energy. The fraction matters because a large normalized change may be dominated by tiny denominators.

Features: common probe steps 976, 1001, 1026, ... plus each arm's final step. Use the same fixed held-out probe tokens and unchanged random-number state; do not advance training data for diagnostics. Record fixed-input local feature displacement and angle, separately from whole-network before/after activation displacement and angle (which also includes upstream changes). Record absolute displacement as well as relative displacement. For angular feature change, record sqrt(mean(angle²)) over valid token angles, plus the squared-angle sum and valid/undefined counts so aggregation does not average RMS values incorrectly. Distinguish this common probe from full training-batch covariance metrics available at accumulation steps. Count undefined/zero-output angles.

For the exact current weighted covariance C = mean[x xᵀ / max(||Wx||², floor)], fixed-input relative squared feature change equals trace(Δ C Δᵀ). If P C P = I, normalizing O gives optimizer-only feature RMS = LR. Damping, stale EMA, denominator flooring, approximate matrix sign and final radius projection mean this is not a general guarantee for actual unfloored network feature changes. Measure the quantities rather than assume the equality from the earlier conversation.

Timing: ordinary step, covariance collection, inverse-root calculation, diagnostic probes, validation, compilation and total elapsed time. Include both pre- and post-update probes in total timing; the old `total_seconds` clock missed the pre-update probe. Compare equal optimizer updates first and report wall-clock cost separately.

## Procedure and budget for confirmation

1. Keep today's checkpoint fingerprints and verify uploaded bytes before GPU use. Restore all weights, AdamW, momentum, RNG and data-loader position. Validate the initial loss against the prior recorded 3.66833496 (rounded reference); compare first-batch, gradient, momentum and updated-model hashes across the three requested arms. All three perform the same first refresh/update at 976, so later arms must match the interval-15 arm. Do not launch an additional baseline replay; GPU probe-on/off invariance remains unverified. The CPU audit alone does not establish GPU replay fidelity.
2. Check the ordinary-Muon branch against the source update, including the shape multiplier that belongs to ordinary Muon but was deliberately removed from normalized covariance Muon. Verify matched first gradients/momentum and each arm's first covariance. Test tangent reconstruction/orthogonality and known angle examples, zero cases, refresh phase, EMA and checkpoint resume, and read-only diagnostics that leave RNG/batches/updates unchanged.
3. Approved first paid stage: run only the three requested covariance arms from 975 through 1250 (275 updates each), preserving the original schedule. No loss-gap early stopping; stop only for nonfinite values, failed provenance/replay, or budget exhaustion. Retain every failed or incomplete arm.
4. Primary screening outcome: validation loss at 1250 relative to the existing healthy-Muon and interval-25 references, and directly between the three new cadence arms; also report validations at the shared original schedule and switching transient. A .004 loss difference is the historical practical screening scale, not a statistical significance threshold. Single-seed results are exploratory. A common fixed stopping point prevents extending only promising arms.
5. Approved new-compute cap: $15 total for setup and this three-arm pilot. Existing timings suggest roughly 9 minutes of core training for intervals 15, 5 and 1, about $5–6 at the last quoted eight-GPU rate, before compilation, validation, diagnostics and staging. This is an estimate, not a quote or measured runtime. Install/stage on CPU before renting where practical; start only after an updated live rate/capacity check within the already approved cap. Do not queue or restart the unrelated soft-angular pod automatically. Stop the task's rental before the cap and record incomplete status if needed.
6. Review the common endpoint, spectra and geometry before requesting a full 975→3250 comparison. Full-length continuations remain outside this pilot authorization. A 1250 pilot cannot establish final-training quality. Replicate shortlisted comparisons with independent prefix seeds before a general performance claim.

## EMA and separate-clock follow-ups

To preserve the interval-25 memory half-life, use β(k) = .95^(k/25): β(15) ≈ .96969, β(5) ≈ .98979, β(1) ≈ .99795. All retain about 338 optimizer steps of old-state half-life. This controls age decay, but not how many batches are sampled. Averages over intervening batches and a single fresh batch are different estimators and should not be swapped silently.

The user-specified Phase 2 has exactly two new configurations:

| Arm | Covariance accumulation interval | Inverse-root interval | EMA per optimizer step |
|---|---:|---:|---:|
| D | 1 | 5 | .95 |
| E | 1 | 15 | .95 |

Use the completed Phase-1 interval-1 result as the both-every-step reference. These comparisons keep the EMA clock fixed while varying inverse freshness and cost. Preserve separate covariance/inverse timestamps in checkpoints. The stated hypothesis is that D gives a better loss-versus-wall-time trade-off; report both axes. Do not alter the three Phase-1 arms or insert D/E into their current launcher. The optional fixed-half-life test above remains a separate possible control.

KFAC-JAX exposes curvature_update_period=1, inverse_update_period=5 and curvature_ema=.95. The PyTorch K-FAC implementation independently exposes factor_update_steps, inv_update_steps and accumulation_steps. This supports separating the clocks; it does not establish the optimal cadence for this weighted feature covariance or justify importing Fisher damping settings.

Sources checked:
- https://kfac-jax.readthedocs.io/en/latest/api.html
- https://raw.githubusercontent.com/google-deepmind/kfac-jax/main/kfac_jax/_src/optimizer.py
- https://raw.githubusercontent.com/gpauloski/kfac-pytorch/main/kfac/base_preconditioner.py

## Radius-constrained follow-ups: explicit proposed definitions

These are the user-specified Phase-3 follow-ups, executed only after covariance screening and resource allocation for that phase. Return each follow-up to the same healthy step-975 checkpoint; do not initialize them from the winning arm's later weights. Store each layer's radius r_l = ||W_l at 975||F as a fixed target. Today's audit establishes that all 72 are nonzero; do not substitute a global radius or learn these radii.

Let D = O P, with O = approximate_msign(H P), and S_r(V) = r V / ||V||F. Preserve the same decay factor a = 1 − LR × .05 across these proposed arms so the radius experiment does not also silently change decay:

- Unconstrained normalized covariance control: W_next = a W − LR D / ||O||F.
- Full covariance MuonH proposal: W_next = S_r(a W − LR r D / ||D||F). Normalize the full covariance direction to control its proposed relative weight step, then project weights to their fixed radius.
- Weight-only modified MuonH proposal: W_next = S_r(a W − LR D / ||O||F). Preserve the existing covariance proposal, and only constrain the final weight radius.

Use explicit zero-direction handling. Stop on zero/nonfinite tentative weight norm rather than changing the target radius. The full MuonH optimizer proposal has relative weight norm LR while ||W||=r, but the final displacement and angle generally differ after decay/projection. Decay before projection also changes the effective angle; keeping it in all constrained arms is a deliberate matched choice, and a no-decay version would be a separate ablation.

Compare with the completed unconstrained covariance run using the selected estimator where the setup matches, and retain historical ordinary-Muon/interval-25 results as context. Do not add reruns of those references. Equal nominal LR is a deliberate initial comparison, not a claim of equal feature movement or equal finite rotation. Any later LR matching is a separately labeled proposal.

## How to interpret the first comparison

| Outcome | Supported interpretation | Still unresolved / next test |
|---|---|---|
| Faster cadence improves loss and reduces stale-map geometry errors | Supports usefulness of the combined faster/shorter-memory estimator at this fork | Fixed-half-life and separate-clock controls distinguish freshness from smoothing |
| Faster cadence changes spectra/tangent movement but not loss | Intervention is active; geometry changed without demonstrated practical gain | A single pilot endpoint may be noisy or too early; full matched horizon if justified |
| Faster cadence worsens loss with larger/noisier tangent steps | Challenges the faster-is-better prediction at fixed .95 per refresh | Fixed-half-life control tests whether shorter memory is responsible |
| Improvement disappears after holding half-life fixed | Faster memory adaptation is a candidate explanation | Sampling density and EMA/inverse age still need separation |
| Similar losses with narrow enough uncertainty | Bounds the benefit in the tested regime | One seed by itself cannot supply narrow between-seed uncertainty |
| Bad replay, nonfinite tensors, unavailable GPUs, incomplete budget | No valid scientific comparison | Repair execution/access before interpreting the optimizer |
