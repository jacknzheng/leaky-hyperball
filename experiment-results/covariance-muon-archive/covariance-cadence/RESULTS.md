# Covariance Muon: completed step-975 → step-3250 comparison

All three requested runs completed at update 3250. Each started from the same audited healthy ordinary-Muon state at update 975, saved at the intermediate 1250 pilot boundary, and resumed its own complete state through 3250. No run started from scratch. Ordinary Muon and interval 25 were not rerun.

## Final validation loss

Lower is better. These are one-seed, shared-checkpoint switching experiments, not evidence of a universal optimizer ranking.

| Refresh interval | Final loss | Combined final weight norm | Growth from fork |
|---|---:|---:|---:|
| 15 | 3.32078 | 9,673.1 | 13.3× |
| 5 | 3.36742 | 75,960.2 | 104.2× |
| 1 | 3.46003 | 1,197,449.4 | 1642.5× |
| 25 — existing historical reference | 3.30649 | Not measured here | — |
| Ordinary Muon — existing historical reference | 3.27748 | Not measured here | — |

Among the three new runs, refresh every 15 steps achieved the lowest final loss. More frequent refreshes with EMA .95 per refresh did not help under this unchanged recipe. The historical 25-step result remains lower than all three new results, but it was not freshly paired on this runtime.

Weight norms combine only the 72 matrix parameters handled by Muon; embeddings and auxiliary AdamW parameters are excluded. Their combined norm at the fork was 729.05084. Combined tangent norm means the square root of the sum of squared per-matrix tangent norms, with each tangent measured relative to that matrix’s old weight.

![Loss and movement comparison](full-comparison.png)

The weight, update and tangent norm plots use logarithmic vertical scales. The relative tangent and feature-angle plots retain their original units. The final learning rate is very small, so the full trajectory is more informative than final update size alone.

## Timing and measurements

| Refresh | Updates after fork | Covariance/inverse refreshes | Mean step, excluding first step of each segment | Total trainer wall time |
|---|---:|---:|---:|---:|
| 15 | 2275 | 152 | 0.298 s | 13.01 min |
| 5 | 2275 | 455 | 0.401 s | 16.38 min |
| 1 | 2275 | 2275 | 1.182 s | 46.00 min |

Every-step timing includes the same measurement schedule across arms. Trainer wall time also includes validation and checkpoint work; provision/setup time is separate. The first update of each segment is excluded only from the mean-step column to reduce startup effects. Compilation, instrumentation, file transfers and storage activity prevent treating these timings as a clean optimizer microbenchmark.

| Refresh | Final median damped condition | Final median maximum inverse-root amplification | Matrices at absolute damping floor | Largest observed feature-floor fraction |
|---|---:|---:|---:|---:|
| 15 | 22,765.6 | 2,425.7 | 0/72 | 0 |
| 5 | 35,451.2 | 11,879.1 | 0/72 | 0 |
| 1 | 21,321.2 | 139,033.8 | 12/72 | 0 |

The two floors are different: feature normalization uses max(1e−12, 1e−6 × mean output energy); covariance damping uses max(1e−12, .01 × mean eigenvalue). Both were inherited unchanged. Maximum inverse-root amplification is inferred from the damped covariance eigenvalues. Stored EMA covariance at the final probe is 9, 4 and 0 updates old for intervals 15, 5 and 1 respectively.

![Covariance and feature diagnostics](covariance-diagnostics.png)

![Absolute covariance spectra](covariance-spectra.png)

[covariance-spectra-normalized.png](covariance-spectra-normalized.png) removes each layer’s overall eigenvalue scale to compare spectrum shape. Bands show variation across the 12 layers in each matrix family, not confidence intervals. Nonpositive values are omitted from logarithmic plots rather than drawn at an artificial positive floor. Full signed eigenvalue vectors remain in locally retained tensor files; this GitHub archive contains compact spectrum summaries.

Fixed-input feature probes recompute each tracked linear layer’s output in float32 using unchanged inputs. Whole-network probes measure the actual before/after layer outputs, including upstream changes and the model’s normal numerical precision. They use fixed held-out tokens per rank. RMS angles pool squared token angles over valid nonzero vectors; undefined angles are counted separately.

## Where the weight growth came from

For each matrix, squared norm change equals 2 × old weight norm × signed radial movement, plus squared radial movement, plus squared tangent movement. Summing this identity across steps and matrices separates the first-order radial contribution from the second-order tangent contribution. It explains geometry, not why validation loss changed.

| Refresh | Linear radial contribution to squared-norm growth | Tangent-squared contribution | Relative accounting residual |
|---|---:|---:|---:|
| 15 | 87.88% | 12.08% | 5.98e-09 |
| 5 | 87.40% | 12.55% | 2.41e-08 |
| 1 | 84.47% | 15.46% | 1.05e-08 |

About 84–88% of squared-weight growth comes from the linear radial term in these runs, versus about 12–15% from the squared tangent term. A large tangent norm does not by itself explain the radius growth. The remaining contribution is the squared radial movement. Small accounting residuals reflect stored float32 measurements. Optimizer-only proposals and actual applied displacements, which include decay and rounding, are retained separately.

At the final snapshot, the 15/5/1 arms have 0/270/18 negative EMA eigenvalues, with the most negative values in the latter two about 7.3e−8 and 3.7e−7 of their matrix’s largest eigenvalue. A mathematical weighted covariance is positive semidefinite; these small signed numerical values are consistent with floating-point error. The unchanged implementation clips them to zero before adding damping. Raw condition numbers are flagged undefined when the minimum is nonpositive.

## Provenance and controls

The original nine checkpoint files were fingerprinted before launch. The source uses ordinary Muon for the first 975 updates: the checkpoint’s `adaptive` label describes its planned later phase. All 72 fork radii are finite and nonzero, ranging from 57.42189 to 147.40120. Each new arm restored validation loss 3.6683349609375 exactly and matched first-update batch, gradient, momentum and updated-model hashes across all eight ranks.

At the 1250 boundary, each arm restored its own weights, AdamW, momentum, covariance, cached inverse root, random-number state and data position. The refresh phase and original cooldown to 3250 were retained. All three restored their saved 1250 validation loss exactly. CPU save/load continuation checks also passed; no additional GPU uninterrupted replay or probe-on/off ablation was run.

Controls stayed fixed: peak LR .0275, EMA .95 per refresh, relative damping .01, matrix decay .05, inherited momentum/Nesterov rule, batch 524288 tokens, context 1024, 10485760 validation tokens, all-token/all-rank covariance, auxiliary optimizer, 12 BF16 Newton–Schulz iterations and normalization before the outer inverse root. New runs used eight H100 SXM GPUs and PyTorch 2.11.0+cu128.

Each arm has 2275 contiguous updates and 163800 per-matrix norm records. Refresh timing, learning-rate values, spectrum-file coverage, source fingerprints, start losses and all local checkpoint file hashes were checked. Final model and optimizer tensors passed finite-value checks. The verification records retain the numerical, two-process CPU and four continuation check outcomes.

The previous historical normalized continuation’s source and parent metadata support a healthy Muon fork rather than the damaged unnormalized run. Its historical input checkpoint byte identity was not recorded and cannot be established retrospectively. Nor was this checkpoint compared byte-for-byte with the separately trained historical ordinary-Muon baseline.

Audit records: [checkpoint-audit.json](checkpoint-audit.json), [completion-verification.json](completion-verification.json), [continuation-tests.json](continuation-tests.json).

## Follow-ups, not launched

Changing refresh frequency also changes smoothing memory: .95 per refresh gives half-lives of about 203, 68 and 13.5 training steps for intervals 15, 5 and 1, versus 338 for interval 25. Thus these results do not isolate freshness from smoothing, update size or the resulting weight-scale feedback.

The optional fixed-half-life control uses EMA decay .95^(k/25): about .96969, .98979 and .99795 for intervals 15, 5 and 1. Keep the sampling rule explicit: matching decay in physical training steps does not make a single sampled batch equivalent to averaging all intervening batches.

The requested separate-clock comparisons remain D: collect covariance every step / refresh inverse every 5 steps, and E: collect every step / refresh inverse every 15 steps, both with .95 EMA each training step. Use the completed every-step arm as their matching smoothing-clock reference. KFAC-JAX defaults separate curvature updates every step from inverse updates every five steps, with EMA .95; PyTorch K-FAC also exposes separate factor and inverse update intervals. These are scheduling precedents, not proof that their defaults optimize this weighted covariance. [KFAC-JAX source](https://raw.githubusercontent.com/google-deepmind/kfac-jax/main/kfac_jax/_src/optimizer.py), [PyTorch K-FAC source](https://raw.githubusercontent.com/gpauloski/kfac-pytorch/main/kfac/base_preconditioner.py).

Here covariance collection costs more than the inverse-root calculation, so inverse caching alone cannot remove most of the every-step overhead. Measure any speedup rather than assume a fivefold saving.

After choosing the estimator, test the two radius rules separately from the original step-975 checkpoint. Weight-only modified MuonH preserves the current covariance proposal and rescales each tentative matrix back to its own fixed fork norm. Full covariance MuonH first normalizes the complete covariance direction to LR × that fixed radius, then applies the same radius constraint. Keep decay/application order and other controls matched. Do not take radii from the enlarged final weights.

## Execution and saved artifacts

Estimated compute charge: $54.46, against the approved $65 total cap ($15 initial plus $50 additional). This is an elapsed-time estimate using quoted hourly rates, not a provider invoice. GPU status: complete; GPU pod terminated. Transfer pod status: terminated.

The 1250 stop was the earlier pilot endpoint, not loss-based stopping. All three complete trajectories now extend to 3250. One post-run verifier initially rejected PyTorch version metadata in the successfully saved 15-step pilot checkpoint; the narrow verifier fix reused that checkpoint without rerunning training. An optional transfer to a second pod was blocked by automatic approval review, so the remaining results were retrieved directly to the user’s computer. Cleanup proceeded after explicit approval.

Machine-readable results: [full-summary.json](full-summary.json), [diagnostic-summary.json](diagnostic-summary.json), [layer-diagnostics.csv](layer-diagnostics.csv).

The per-layer CSV gives common snapshots at updates 976, 1250, 2001, 3001 and 3250. Complete per-step norm data remain in the raw files.

The GitHub `pilot/` and `full/` folders contain exported per-step norms, compact spectrum records, feature probes, source snapshots and logs. Intermediate step-1250 and final step-3250 checkpoints and raw spectrum tensors remain in local storage. Periodic checkpoints at 1500/2000/2500/3000 were not retained locally.
