# Covariance conditioning and activation size (SVG figures)

Vector (SVG) copies of the two "covariance conditioning and activation size" figures from the covariance archive. Each figure has four panels — damped covariance condition number, largest inverse-square-root amplification, RMS length of the output $`Wx`$, and RMS size per output coordinate — with one line per matrix type (median over the 12 blocks), from update 976 to 3250, seed 0. The weighted figure comes from full-batch weighted MuonH refreshed every 25 updates (its PNG is byte-identical to that run's `training-geometry/covariance-and-activations.png`). The "no-denominator" figure uses plain input covariance with no per-token weighting; its data (`no-denominator-curves.csv`, every-25-update samples to 3250, maximum inverse-root multiplier ≈ 3) match the plain arm of the covariance ablation.

## Files
- [`covariance-and-activations.svg`](covariance-and-activations.svg) — weighted covariance, full-batch weighted MuonH, refresh 25.
- [`no-denominator-covariance-and-activations.svg`](no-denominator-covariance-and-activations.svg) — plain (unweighted) covariance, same four panels.

PNG versions and the plotted CSV: [../covariance-muon-archive/comparisons/graph-replica/](../covariance-muon-archive/comparisons/graph-replica/)

## Update rules
- Weighted MuonH, refresh 25: [../covariance-muon-archive/weighted-muonh/README.md](../covariance-muon-archive/weighted-muonh/README.md)
- Plain covariance: [../covariance-muon-archive/covariance-ablation/README.md](../covariance-muon-archive/covariance-ablation/README.md)
