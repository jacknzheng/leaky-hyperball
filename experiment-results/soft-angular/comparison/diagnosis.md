# What failed, compared with ordinary Muon

The soft continuation suffered a rapid loss spike, large weight growth concentrated in the earliest blocks, spectral concentration into a few dominant directions, persistent momentum after the spike, and near-zero median feature rotation afterward. This is not evidence of healthy convergence.

## Comparison provenance

The comparison uses ordinary Muon, seed 0, peak LR .0275 from the original reference sweep. Its console log is byte-identical to the baseline loss log used for this experiment. Both plotted norms cover the same 72 hidden matrices, excluding embedding/output-head and scalar parameters. Raw gradients use mean-token-loss units. The baseline's whole-model aggregate field is intentionally not compared with hidden-only norms.

Muon measurements occur at 975,1000,1025,...; soft measurements occur at 976,1001,1026,... . Curves retain those actual step numbers. Values in the table are adjacent-update comparisons, not same-batch paired measurements. Historical baseline states were not proven bit-identical to the separately trained checkpoint prefix.

| Quantity across the 72 hidden matrices | Muon, update 1000 | Soft, update 1001 |
|---|---:|---:|
| Combined weight Frobenius norm | 731.09 | 50,587.13 |
| Combined actual update Frobenius norm | 7.740 | 1,273.88 |
| Combined raw gradient norm | 0.10538 | 0.00057386 |

Muon actual-update norms are reconstructed from recorded pre/post norms and weight-space angles using the stable chord-length identity. Soft actual updates were directly measured. Feature angles are never overlaid with Muon's weight-space angles. The ordinary-Muon logs do not contain feature-angle, covariance-spectrum, momentum-norm, or weight-spectral-norm time series.

## Findings

1. **The initial angle calibration worked but did not match weight movement.** The initial aggregate feature angle matched the Muon target to about 6.4e-10 radians. Nevertheless, the first soft combined weight update was 21.36 versus 7.81 in the nearby ordinary-Muon sample, about 2.7 times larger. Equal feature rotation is not equal parameter displacement or equal loss stability.
2. **Weight growth was concentrated.** The combined hidden norm reached 69,879 at update 1051, about 96 times the initial 729. The largest relative growth was block 0 attention projection, about 633 times. All six block-0 matrices grew more than 100 times; 28 of 72 matrices grew more than 10 times. Median per-matrix peak growth was 2.38 times, so the aggregate 96-fold figure does not describe every layer.
3. **Spectral concentration changed dramatically.** Median stable rank, defined as (Frobenius norm / largest singular value)², fell from 144 before the first soft update to 2.27 before update 1001 and about 1.96 subsequently. This means matrix strength is dominated by roughly a few directions. It does not prove exact rank deficiency or directly measure representation rank.
4. **The optimizer kept moving on accumulated momentum after raw gradients shrank.** At 1001, combined buffer norm was 1.0303 while raw gradient norm was 0.0005739. The buffer norm fell to .28580 at 1026: a ratio .27738975, almost exactly .95²⁵ = .27738957. This is strong evidence consistent with old momentum driving the post-spike movement. It does not identify the exact original trigger.
5. **Much later movement was radial shrinkage.** At 1251, the actual combined update norm was 67.69, while the decay-only component was 67.68 and the optimizer-only component was 1.61. All 72 matrices had inward radial displacement. The median radial fraction was approximately one and median feature angle approximately 3.7e-8 radians, near numerical precision. Ordinary Muon's median radial fraction remained small. Later a few layers contribute appreciable optimizer updates, so this is not a claim that every later update is pure decay.
6. **Small gradients and angles were not successful convergence.** At 1250 validation loss remained 7.05659 versus Muon's 3.59924. Inflated weights can themselves reduce raw weight-coordinate gradients; their small size is not proof that learning signal disappeared. The floor was active for up to 95.75% of tokens in one matrix. Because the floor depends on mean output energy, this can indicate highly uneven output energies, not necessarily exactly zero activations or dead neurons. The median matrix floor fraction remained zero.

## Likely mechanism, and what remains unknown

Loss was 3.7009, 3.6818 and 3.6656 at updates 976–978, then 3.9454, 10.3831 and 18.7690 at 979–981. The original unnormalized inverse-metric update has no bound on later movement when the momentum changes. Initial angular calibration does not control loss curvature, per-layer allocation or parameter directions that barely affect the sampled features. The covariance inverse stayed fixed through the initial burst and had initial damped condition numbers up to 46,511. These are plausible contributors to a positive feedback loop between gradient changes and large updates.

The logs support a burst → large stored momentum → weight/spectral distortion → tiny median feature rotation sequence. They do **not** isolate whether the initiating cause was stale covariance, insufficient damping, the input-only metric, global calibration, or their interaction. The full projected metric was not tested. Geometry was only recorded every 25 updates; the key 979–981 updates were not individually measured. That cadence was inadequate for precise causal diagnosis, and cannot be repaired from these scalar logs. No replay, rerun or additional GPU training was performed for this analysis.

![Ordinary Muon comparison](muon-comparison.png)

![Additional soft-run diagnostics](failure-diagnostics.png)

![Early loss spike](loss-detail.png)
