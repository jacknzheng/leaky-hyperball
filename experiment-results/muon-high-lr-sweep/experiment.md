# High-learning-rate Muon comparison

Requested peak learning rates: **0.35 and 0.4** (literal values, not 0.035/0.04). One fixed seed, **1**, with no seed sweep. Six full runs: fixed decay, LR-proportional decay, and radially corrected decay at each peak LR.

Use the previously validated, unchanged trainer: SHA256 4114f6bff01334cc8c7f5233ea477be08fe401547bc4681a57938ef1eddee169. Each run uses 8 H100 GPUs, 3,250 updates, 524,288 tokens per update, the same data order and architecture, and 10,485,760 validation tokens. Learning rate is flat for 30% of training then linearly decays for 70%. Reference LR equals each run's peak; reference decay is 0.05. Auxiliary AdamW settings are unchanged.

For each matrix, b = inner_product(W,Q)/norm(W)^2 and k = LR/peak_LR:

- Fixed decay: λ = 0.05.
- LR-proportional: λ = k × 0.05.
- Radially corrected: λ = k × 0.05 + (k−1)b.

All methods apply the full Q without projection: W_next = (1−LR×λ)W − LR×Q. Negative decay is allowed. Exact reference matching remains a logged diagnostic only.

The relative update of interest is norm(W_next−W)/norm(W), including LR and decay. Reconstruct it from logged pre/post norms and actual turning angles, and cross-check against the update formula. Report combined norms across the 72 Muon matrices; do not confuse this with raw gradient norm or Q/W.

Status: all six runs completed and leases released. Numerical failures must be reported as failures, never completed results. All task-owned GPU leases must be released after artifact collection. Prior seed-0/1 runs at smaller LRs remain separate and unchanged.
