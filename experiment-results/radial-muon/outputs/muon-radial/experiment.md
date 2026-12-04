# Learning-rate sweep for radial-corrected Muon

Test how the peak Muon learning rate affects final validation loss when the approximate radial correction replaces constant weight decay during cooldown. All five trials use seed 0. The grid has two rates on either side of the reference rate of 0.025, spaced by approximately √2. The endpoints differ by 4×.

| Peak Muon LR | Relative to the Track 3 reference |
| ---: | ---: |
| 0.0125 | 0.5× |
| 0.01768 | 0.7072× |
| 0.025 | 1× |
| 0.03536 | 1.4144× |
| 0.05 | 2× |

Use the 12-layer, width-768 GPT from KellerJordan/modded-nanogpt, records/track_3_optimization/train_gpt_simple.py, commit ed11f6ad1d72f695f2e827ab3baeaaaf06dc5f98. Sequence length is 1,024, each update consumes 524,288 FineWeb tokens, and validation uses the same 10,485,760 held-out tokens. Each trial sees 3,250 updates, or 1,703,936,000 training tokens. The auxiliary AdamW groups keep the reference settings.

During updates 1–975, use the trial's peak learning rate γ_peak and ordinary MuonW with λ = 0.05. Starting with update 976 use the repository's linear cooldown and switch the matrix update to the approximate radial correction. The 0.025 trial resumes its own saved prefix. Each other trial trains its own prefix from the same initialization and in the same data order.

For each matrix before each update, W denotes its weights and Q denotes the original Muon proposal, after momentum, Nesterov interpolation, approximate orthogonalization, and rectangular shape scaling. Define a = sum(W²), b = sum(W·Q), c = sum(Q²), summing over all matrix entries. With current LR γ, apply

    λ = γc/(2a) − b/a
    W_next = (1 − γλ)W − γQ

Compute the three reductions in float32 and retain negative λ. If a nonfinite coefficient arises, record a failed run. This formula approximately cancels the one-step change in squared norm.

Primary outcome is final validation loss at step 3,250. Report every tested LR including failures. These trials measure LR sensitivity with one seed. They change the peak LR for both the prefix and cooldown; per-rate mature weight scales can differ.

Log instantaneous per-matrix raw gradient norm (gradient of mean token loss), weight norms before and after update, Q norm, radial dot product, normalized alignment, signed decay, actual rotation angle in radians, and whole-model weight and gradient norms. Sample the first and last updates, every 25 updates and the first corrected update. A zero norm gives an undefined cosine or angle (JSON null). Measure validation on the standard cadence.

## Checkpoints and continuation

Final checkpoint paths have the form /scratch/checkpoints/jackzheng/muon-radial-20261126/s0-lr{peak}-adaptive/step-3250 on Strange Loop. Each checkpoint contains common.pt (weights, AdamW, step, configuration, input data manifest, source digest), rank0.pt through rank7.pt (rank-local Muon state and RNG), and READY. The trainer derives the next input position from the number of completed updates and the original shard boundary rules.

Resume with the same trainer, seed, --peak-lr, --switch, eight GPUs, --mode adaptive, the same ordered data shards (extra sequential shards may be appended), --resume pointing to the complete checkpoint, and a fresh --output directory. For --stop above 3250 supply --extra-lr-fraction explicitly to set a continued constant LR relative to each parameter group's peak. Choose it based on the continuation question. The original schedule ends at step 3250.

## Verification

Direct tests of the implemented updates matched float64 reference calculations, including signed decay. A four-update smoke run on eight H100s exercised checkpoint save and resume. With deterministic PyTorch operations and fixed NCCL reduction settings, the replayed update from step 3 matched the uninterrupted model and optimizer states bit for bit. This smoke run used a reduced batch and an exact radial update to exercise the checkpoint path. Production trials use the approximate correction and full batch.
