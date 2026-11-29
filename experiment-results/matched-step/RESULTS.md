# Covariance-whitened MuonH at Muon's step size (seed 0, from step 975)

Question: does the input-covariance-whitened direction polar(M P) P beat Muon once its step size is fair?
Every arm resumes the audited step-975 checkpoint (val 3.66833). Each matrix's step is sized so its
outputs change by exactly as much as Muon's step Q would, sqrt(tr(U Σ Uᵀ)), times `--step-ratio`.
The weight norm is then projected back to its step-975 radius, as in the MuonH control.
Damping 1e6 turns whitening off; the code then reduces to MuonH (checked: 3.65746 vs 3.6574 at step 1000).

| step | MuonH control | weighted | plain | weighted d=1 | no-whitening check | weighted ×0.5 | **MuonH ×0.5** | Muon→whitened at 2600 |
|---|---|---|---|---|---|---|---|---|
| 976  |        | 3.6568 | 3.6569 | 3.6574 | 3.6675 | 3.6570 | **3.6555** | 3.6675 |
| 1000 | 3.6574 | 3.6833 | 3.6929 | 3.6758 | 3.6575 | 3.6232 | **3.6170** | 3.6575 |
| 1125 | 3.6372 | 3.7296 |        | 3.6784 | 3.6303 | 3.5890 | **3.5624** | 3.6303 |
| 1250 | 3.5980 |        |        | 3.6626 |        | 3.5625 |        | 3.5995 |
| 1500 | 3.5447 |        |        |        |        | 3.5244 |        | 3.5421 |
| 1750 | 3.4962 |        |        |        |        | 3.5020 |        | 3.4966 |
| 2625 | 3.3508 |        |        |        |        |        |        | 3.3537 |
| 2750 | 3.3324 |        |        |        |        |        |        | 3.3427 |

All arms were stopped early once the verdict was clear. None reached step 3250.

## Findings

1. At Muon's step size, whitening hurts. Weighted, plain and damping-1.0 whitening all make validation
   loss rise after the first update. More whitening means faster damage (d=0.01 is worse than d=1).
2. The apparent first-step gain and the half-step lead come from the smaller effective step, not from
   whitening. MuonH at half step beats whitened at half step by 0.006 at 1000 and 0.027 at 1125.
3. Whitening applied only in the final phase (from step 2600) is also slower than Muon: +0.010 at 2750.
4. Mid-training leads from smaller steps are not evidence of a better optimizer. They fade as the
   learning rate decays (weighted ×0.5 went from −0.048 at 1125 to +0.006 at 1750).
