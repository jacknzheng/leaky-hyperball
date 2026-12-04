# Radial Muon: supplemental measurements and plots

Extra measurements for the [radial Muon experiments](../radial-muon/README.md) at peak matrix LR 0.0275: how much each matrix turns per unit of learning rate, how the learned and fixed radii differ, and how large each block's outputs are. Turn-per-LR data cover seeds 0 and 1 for the fixed-radius and learned-radius MuonH runs; output-size measurements use the seed-1 checkpoints on real validation text. The update rules are in [../radial-muon/README.md](../radial-muon/README.md#update-rules) (rule 2, fixed radius; rule 3, learned radius).

## Files

- [matrix-turn-per-lr-seeds-0-1.csv](matrix-turn-per-lr-seeds-0-1.csv): per matrix, per sampled update, rotation divided by LR for fixed vs. learned radius, and the learned/fixed radius ratio (seeds 0 and 1).
- [matrix-turn-per-lr-final-seeds-0-1.png](matrix-turn-per-lr-final-seeds-0-1.png): final turn-per-LR for every matrix, both seeds.
- [turn-per-lr-by-block-seed0.png](turn-per-lr-by-block-seed0.png): turn-per-LR by transformer block, seed 0.
- [turn-vs-radius-seed0.png](turn-vs-radius-seed0.png): turn-per-LR against radius, seed 0.
- [block-outputs-real-text-seed1.json](block-outputs-real-text-seed1.json): seed-1 fixed vs. learned model on 523,264 validation tokens (loss, KL divergence, top-1 agreement, per-block output RMS).
- [block-output-scale-seed1.png](block-output-scale-seed1.png), [block-output-absolute-seed1.png](block-output-absolute-seed1.png), [matrix-output-size-seed1.png](matrix-output-size-seed1.png): output sizes by block and by matrix, seed 1.
- `runs/<run>/train.log.gz`: training logs for `s0-lr0.0275-hyperradius-runpod`, `s1-lr0.0275-hyperradius-runpod`, `s1-lr0.0275-postnorm-runpod`.
- `checkpoint-test.log.gz`: 4-update smoke test of checkpoint save/resume (reduced batch, not a result).

Source runs and per-matrix logs: [../radial-muon/outputs/muon-radial/runs/](../radial-muon/outputs/muon-radial/RESULTS.md).
