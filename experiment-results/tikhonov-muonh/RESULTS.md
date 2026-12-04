# Tikhonov-damped and full-inverse MuonH experiments (refresh-15, seed 0)

Controlled replacements of the spike-capped clipping gain rule (`max(v, 1)^{-1/2}`) in normalized inner-only MuonH (`msign(M B)`) on Track 3 GPT (12 blocks, width 768, 3,250 updates, 524,288 tokens/update, 10,485,760 FineWeb-10B validation tokens, refresh every 15 updates, weighted 1/8-batch covariance, EMA 0.95, peak matrix LR 0.018 with full linear cooldown, hyperball norm projection).

## Completed runs

| Run | Mode | Gain rule on $`v_i = \lambda_i / \bar{\lambda}`$ | Val loss (3,250) | vs Spike-capped r15 | vs Vanilla MuonH | Train seconds |
|---|---|---|---:|---:|---:|---:|
| Reference: Spike-capped r15 | `spike_capped` | $`\max(v_i, 1)^{-1/2}`$ | 3.274692 | +0.000000 | -0.001728 | 1,167.4 (4x H100) |
| `run2_full_inv` | `tikhonov_inv` ($`\gamma=0.2`$) | $`(\max(v_i, 0) + 0.2)^{-1}`$ | **3.275210** | +0.000518 | -0.001210 | 1,711.7 (8x A100) |
| `run1_inv_sqrt` | `tikhonov_inv_sqrt` ($`\gamma=0.2`$) | $`(\max(v_i, 0) + 0.2)^{-1/2}`$ | **3.275835** | +0.001143 | -0.000585 | 1,792.5 (8x A100) |
| Reference: Vanilla tuned MuonH | — | $`1`$ | 3.276420 | +0.001728 | +0.000000 | — |
| `run3_capped_inv` | `spike_capped_inv` | $`\max(v_i, 1)^{-1}`$ | **3.277701** | +0.003009 | +0.001281 | 3,327.8 (4x A100) |

## Key observations

- Replacing spike-capped clipping with Newton-Muon's heavy Tikhonov damping ($`\gamma = 0.2\bar{\lambda}`$) beats vanilla tuned MuonH for both inverse square root (`3.275835`) and full inverse (`3.275210`), with full inverse outperforming inverse square root by `0.000625` nats/token.
- Completing `run3_capped_inv` (`spike_capped_inv`, $`\max(v_i, 1)^{-1}`$, refresh-15, 3,250 updates on 4x A100) yields a final validation loss of `3.277701`, which is `+0.003009` nats/token worse than `spike_capped` (`3.274692`) and `+0.001281` worse than vanilla tuned MuonH (`3.276420`). Although `spike_capped_inv` accelerates early training (peaking at `-0.01192` ahead of `spike_capped` at step 250 and `-0.00626` at step 750) and remains near parity through step 1,625 (`-0.00091`), it falls behind during linear LR cooldown (updates 1,750–3,250).
- Together, the 2×2 comparison shows an interaction between exponent and damping: full inverse ($`p=-1`$) helps under smooth Tikhonov damping (`3.275835` → `3.275210`) but hurts under hard spike-capped clipping (`3.274692` → `3.277701`).
- Both Tikhonov runs accelerate early and mid-training relative to spike-capped r15: full inverse leads at every evaluation from update 125 through update 2,125 (peaking at `-0.01295` nats/token ahead at step 750 and `-0.00518` at step 1,625) before crossing over slightly behind clipping during the final third of linear LR cooldown (updates 2,250–3,250).
- Files: `train_tikhonov.py` (trainer), `test_tikhonov_unit.py` (CPU unit tests), `stage_fineweb.py` (FineWeb-10B shard downloader), `tikhonov_experiment.ipynb` (analysis and plots), `run1_inv_sqrt/`, `run2_full_inv/`, and `run3_capped_inv/` (configs, validation curves, `result.json`, and gzip-compressed per-rank diagnostics).
