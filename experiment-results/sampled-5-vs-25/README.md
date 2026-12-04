# Sampled covariance: refresh every 5 vs. every 25

Compares two weighted-covariance MuonH runs that estimate the covariance on a random 1/8 of the batch: refresh every 5 updates vs. every 25 (seed 0, both continued from the step-975 checkpoint to update 3250; final validation 3.286831 vs. 3.283764). The plots look at validation-loss gaps, the shape of the covariance eigenvalue spectrum per matrix type (median over 12 blocks), and how weighted vs. plain covariance conditioning evolves. Single seed, so small gaps may be noise.

## Files
- [`matched-loss-gaps.png`](matched-loss-gaps.png) — validation loss of the faster-refresh run minus its matched 25-update run: sampled 5 vs. 25, and full-batch 15 vs. 25.
- [`ranked-eigenvalue-distributions.png`](ranked-eigenvalue-distributions.png) — covariance eigenvalues ÷ matrix mean, ranked largest to smallest, at updates 976, 1,601 and 3,250, refresh 5 vs. 25, one panel per matrix type.
- [`top-one-percent-across-training.png`](top-one-percent-across-training.png) — share of the eigenvalue sum held by the largest 1% of directions over training, refresh 5 vs. 25.
- [`plain-vs-weighted-condition.png`](plain-vs-weighted-condition.png) — median damped condition number. Left: plain full-batch MuonH (refresh 1, to 2350) vs. sampled weighted MuonH at refresh 25 and 5. Right: before MuonH, plain vs. weighted covariance both refreshed every update.

More overlays: [../covariance-muon-archive/comparisons/sampled-5-vs-25/](../covariance-muon-archive/comparisons/sampled-5-vs-25/)

## Update rules
- Sampled, refresh 5: [../covariance-muon-archive/weighted-muonh-sample8-refresh5/README.md](../covariance-muon-archive/weighted-muonh-sample8-refresh5/README.md)
- Sampled, refresh 25: [../covariance-muon-archive/weighted-muonh-eighth/README.md](../covariance-muon-archive/weighted-muonh-eighth/README.md)
- Full batch, refresh 15 and 25: [../covariance-muon-archive/weighted-muonh-15/README.md](../covariance-muon-archive/weighted-muonh-15/README.md), [../covariance-muon-archive/weighted-muonh/README.md](../covariance-muon-archive/weighted-muonh/README.md)
- Plain MuonH (left panel, blue): [../covariance-muon-archive/full-muonh-plain/README.md](../covariance-muon-archive/full-muonh-plain/README.md)
- Right panel (no hyperball): weighted every-update [../covariance-muon-archive/covariance-cadence/README.md](../covariance-muon-archive/covariance-cadence/README.md); plain every-update [../covariance-muon-archive/covariance-ablation/README.md](../covariance-muon-archive/covariance-ablation/README.md)
