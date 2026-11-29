# Relative-update and covariance-initialization audit

The from-start covariance run does not show a generally larger combined relative
weight step than standard Muon. At updates 501/500 the ratio of combined update
norm to combined pre-update weight norm is 0.7287% versus 1.2071%; at 1001/1000,
0.6615% versus 1.0587%; at 2001/2000, 0.5119% versus 0.6512%. Its ratio becomes
larger late in cooldown. The median individual-matrix ratio is much closer to
Muon than the combined ratio, illustrating how aggregation weights large matrices.

The step-975 switch has a different transient: at update 976 its combined
relative step is 5.9472%, versus Muon's 1.0713% at update 975. Median matrix
rotation is 3.2225 degrees versus 0.6202 degrees. That supports a substantial
weight-space transition as a plausible contributor to the switch loss spike;
it is not a causal isolation of update size, direction, or feature disruption.

From-start median matrix rotation at update 501 is 0.6384 degrees versus Muon's
0.6864 at 500; at 1501 it is 0.4865 versus 0.4911 at 1500. These do not support
general early angular instability. Similar angle magnitudes can still point in
different directions and affect different functions. The measurements do not
show whether a rotation is useful or harmful.

![Relative updates and rotation](relative-updates.png)

## Measurement definitions and limitations

Combined ratio = sqrt(sum of 72 actual-update norms squared) divided by
sqrt(sum of their PRE-update weight norms squared). This is not the average of
the 72 individual ratios; both are plotted. Embeddings, output head and biases
are excluded. Actual covariance updates include weight decay and parameter
rounding. Historical Muon update norms are reconstructed from logged direction
norm, weight norm, their inner product, learning rate and decay; rounding is
excluded in that reconstruction.

Covariance weight rotation is reconstructed from three logged lengths:
A = pre-update weight norm, B = post-update weight norm, D = actual displacement.
The angle is 2×asin(sqrt(max(0,D²−(B−A)²))/(2×sqrt(A×B))). Zero A or B makes the
angle undefined. This is the angle between each flattened weight matrix before
and after an update, not an activation angle. It is reconstructed from FP32
norms rather than directly measured. Applying this reconstruction to the Muon
logs agrees with their directly recorded angles to a maximum absolute error
of 0.000005213 degrees after update 1. This validates the numerical method on
that reference, not an exact error bound for every covariance matrix.

Feature change is the current-batch fixed-input FP32 linear-layer relative RMS of
the actual matrix displacement. This calculation excludes biases and differs from the full mixed-precision network forward pass. The denominator has the recorded output floor.
The separate network probe also includes upstream-input and bias changes and
uses 1024 sampled tokens per matrix's owning rank. No corresponding feature
measurement exists for the saved Muon reference. Neither measurement directly
tracks activation-direction angles or covariance eigenvector drift across
different batches.

## Early covariance: a concrete initialization effect

The covariance uses x xᵀ / max(||Wx||², floor). The 24 transformer projection
matrices start at zero, so the first denominator is the absolute floor 1e-12.
Their first covariance estimate is therefore extremely large. Its inverse
square root strongly reduces their parameter steps. The first estimate directly
initializes the EMA. Each later refresh retains 95% of it; refreshes occur once
per 25 training updates. The EMA coefficient half-life is about 338 updates.

The initial trace contribution at refresh k is .95^k × initial trace. Dividing
by the current trace measures the fraction attributable to that first estimate.
For the zero-initialized projections, its median is about 93.1% at update 501,
91.5% at 1001, and 68.9% at 3226. Their median weight norm at 3226 is 0.000258.
Only about 0.13% of the initial coefficient remains by that last refresh, but the
initial estimate's scale is large enough to dominate the subsequent estimates.
These are observed scale and recurrence facts, not a causal loss ablation.

![Initial metric memory](initialization-metric.png)

Even random features can have a well-defined covariance that correctly describes
current linear sensitivity. For fixed inputs, the batch relative squared output
displacement is exactly the corresponding covariance quadratic form (using the
same floor). Fast changing features can make a cached/averaged metric stale;
randomness alone does not invalidate current-batch covariance. The zero-output
relative-normalization singularity is a distinct issue from statistical noise
or eigenvector drift. Delayed activation at 975 changes both training history
and the initial metric, so the two existing runs do not isolate which matters.

Large absolute updates are also compatible with stable relative changes. In the
idealized fresh-metric case with inactive floors and proportional damping,
scaling W by a positive factor a scales relative covariance by 1/a² and its
inverse square root by a. For the same gradient direction, the normalized
polar update then scales by a too. The ratio of update size to weight size is
unchanged. EMA lag, floor activation and network-wide interactions limit this
simple scaling argument.

## Language-model head clarification

The head starts at zero in this baseline; training does not initially drive it
to zero. Initial logits are all zero, producing a uniform token distribution.
On the first backward pass, the zero head blocks loss gradients to the hidden
layers; weight decay can still change their weights. Head learning then permits
hidden-layer gradients. Early learning of token frequencies is supported by
language-model literature, but this run did not log output-distribution entropy
or its distance to unigram frequencies, so that phase is not directly established
here. This model bounds final logits between -15 and +15, so they cannot tend
to negative infinity.

Relevant primary sources: [A Natural Bias for Language Generation Models](https://arxiv.org/html/2212.09686v2)
and [Characterizing Learning Curves During Language Model Pre-Training](https://arxiv.org/abs/2308.15419).
The first documents early unigram-frequency behavior and a log-frequency bias
initialization; the second finds early n-gram learning followed by refinement.
Neither validates the specific causal explanation for these optimizer runs.

No new training was launched. Raw derived measurements are in aggregate.csv,
per-matrix.csv, and summary.json, with source logs retained in the parent run
directories. A controlled ablation of the floor-dominated EMA initialization,
without changing the training history, would be needed to establish its impact
on final loss. Comparable feature probes on Muon would be needed to test whether
covariance updates disrupt representations more than baseline updates.
