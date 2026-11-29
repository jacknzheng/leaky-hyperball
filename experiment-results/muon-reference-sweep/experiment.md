# Muon reference-equilibrium LR sweep

Status: 73 CPU algebra checks passed. The full-architecture eight-H100 smoke test passed, including exact checkpoint-restart equality during nontrivial cooldown. All 18 full production runs are complete. One interrupted pod was recovered from checkpoint 2000, with exact replay validation. All task-owned GPU leases were released.

This experiment tests the requested rule, not the older near-norm-preserving adaptive rule. Source: the existing instrumented Track 3 trainer in the adjacent adaptive-Muon experiment, derived from modded-nanogpt commit ed11f6ad1d72f695f2e827ab3baeaaaf06dc5f98, records/track_3_optimization/train_gpt_simple.py. Its model, initialization, data loading, auxiliary AdamW settings, and Muon momentum/orthogonalization/shape scaling are retained.

Design: 3 methods × peak learning rates {0.0225, 0.025, 0.0275} × seeds {0, 1} = 18 full runs. Reference LR equals each run's own peak LR; reference decay is 0.05 for every run. Each run starts from the same seeded initialization for its seed and reads the same ordered FineWeb tokens. No older experiment result substitutes for one of these controls.

12 layers, width 768, sequence length 1024, batch 524,288 tokens, 3,250 updates (1,703,936,000 tokens). Validate on 10,485,760 held-out tokens every 125 steps, then every 25 steps after 90% progress, plus initial/final states. Use 8 H100 GPUs and image sl-probe-torch211. Auxiliary AdamW: embedding LR 0.7, head 0.004, scalars/vectors 0.015, betas (0.8, 0.95), decay 0.001, epsilon 1e-10. LR schedule: flat for the first 30%, then linearly decaying for 70%.

For each hidden matrix W, Q is the full original Muon update after EMA momentum, Nesterov interpolation, 12 Newton-Schulz iterations, and rectangular shape scaling. With b = sum(W·Q)/sum(W²), k = current LR / reference LR:

- baseline: λ = 0.05
- scheduled: λ = k × 0.05
- radial: λ = k × 0.05 + (k−1) × b

Apply W_next = (1−LR×λ)W−LR×Q. No projection, fixed radius, clipping, or removal of Q's radial component. Reduce W and Q in float32. Negative λ is permitted. At zero W, the decay term vanishes: define b=0 for the calculation, mark measured b and norm ratios undefined. All three arms coincide during the flat-LR prefix; the rules are enabled from initialization with no delayed switch.

Optional exact diagnostic (logged, not used to train): s0 = λ_ref+b; D = 2s0/γ_ref−s0². Then λ_exact = γD/(1+sqrt(1−γ²D))−b. This rationalized root matches the reference exact equilibrium expression at the CURRENT b. Validity requires nonzero W, nonnegative discriminant, and 1−γ_ref×s0 ≥ 0 for the branch connected to reference decay. Invalid roots are logged as null with a flag; they do not change the update. This matches an equilibrium equation, not an instantaneous fixed radius, and b can still change through training.

Logs: pre-update raw gradient norm (gradient of mean token loss, captured before Muon mutates its gradient buffer), W norms before/after, Q norm, raw-gradient/W and Q/W ratios, dot product, b, alignment, actual turning angle, signed λ, exact diagnostic and validity. Sample initial/final updates and every 25 steps. Track negative-λ count and min/max λ at EVERY step per matrix, including between samples. Validation records include training and wall seconds. Final results include token count and GPU-hours, excluding provisioning/data staging; the coordinator separately records lease lifetime.

Checkpoints include weights, both optimizers, per-rank RNG and statistics, input position, data manifest and source digest. Production checkpoints every 500 updates and at the final step. Resume requires identical configuration and source. GPU smoke uses the full architecture but smaller batches/validation and an eight-step schedule to exercise the correction quickly; it is not a training result.

Interpretation: compare paired losses within each LR and seed and report every arm. Two seeds and a narrow LR grid give preliminary evidence, not statistical certainty or proof of LR-invariant ratios. Plot gradient/W and Q/W through cooldown and report negative decay. Track compute alongside final validation loss.
