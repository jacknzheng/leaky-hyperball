# Adaptive Hyperball: completed GPU experiment

All three adaptive variants completed 3325 steps on Strange Loop on November 26, 2026 Pacific time (November 27 UTC). No baseline was rerun. The GPUs were released after verifying local result archives and durable final checkpoints.

The scheduled matrix learning rate outperformed the lag-one adaptive learning rate at the tested controller settings. Adding learned radius to learned LR changed final loss by only 0.00252, which is too small to treat as a reliable improvement from this single seed.

## Results

Lower validation loss is better. Each arm trained on exactly 1,743,257,600 tokens, including its original 32-step pilot, with seed 0 and identical initial weights and data. Validation used the same 10,485,760 tokens at each evaluation.

| Arm | Final validation loss | Full-stage elapsed, minutes |
|---|---:|---:|
| Adaptive radius + scheduled LR | 3.27997375 | 15.53 |
| Adaptive LR + fixed radius | 3.37859035 | 15.26 |
| Adaptive radius + adaptive LR | 3.37607503 | 14.67 |

Elapsed time above covers the continuation from step 32, including its validation/checkpoint/logging work; it excludes provisioning, setup, initial pilot and replay. It is not a speedrun comparison or a GPU billing total. Each arm used eight H100 80GB GPUs; the three full runs ran concurrently.

The existing historical baseline ends at **3.27975**. The new radius/scheduled-LR result is numerically close, but the baseline used different initialization and execution settings. It is not a matched fourth arm, so this does **not** show that radius adaptation helps or hurts relative to the baseline. The historical curve is preserved separately in `historical_baseline.json` and was not mixed into the new plots.

![Loss, radius, learning rate, angular steps and alignment](gpu-results/comparison.png)

## What the controllers did

Think of a matrix as an arrow: radius controls its length, and the angular update turns it. All three arms began with the paper's initialization (entry standard deviation 1/√input-width) and each matrix's realized initial norm as its radius. The LR-only arm retained that radius throughout.

| Arm | Final radius / initial radius, range across matrices | Final mean matrix LR | Final mean actual angular step, radians |
|---|---:|---:|---:|
| Adaptive radius + scheduled LR | 0.8374–1.4345 | 0.00000541 | 0.00000541 |
| Adaptive LR + fixed radius | 1.0000–1.0000 | 0.00747743 | 0.00742573 |
| Adaptive radius + adaptive LR | 0.8282–1.3305 | 0.00740034 | 0.00735058 |

Both learned-LR arms reduced their mean LR from 0.018 to about 0.0074. Their final individual LRs ranged from roughly 0.0017 to 0.0156. They did not learn the fixed schedule's near-zero ending. The actual measured rotations tracked this difference; it is not an artifact of treating nominal LR as an angle.

The learned-LR variants led early, but the scheduled-LR variant overtook both by the step-2000 evaluation. Comparing `radius` with `both` holds radius adaptation fixed and changes the matrix LR policy: final loss worsened by **0.09610** when the fixed schedule was replaced with this adaptive controller. This trajectory is consistent with insufficient late LR reduction at the chosen controller rate. It does not establish that all hypergradient methods fail or that a different rate would succeed.

Final radii varied substantially by matrix even though their unweighted mean ratio increased by only about 2.5–2.7%. Per-matrix values are in each arm's `final_matrices.json`; the plots show unweighted means over 72 matrices, while the CSVs also retain minima and maxima.

Alignment is logged as `−cos(g, previous_J)`, where `g` is the next raw gradient and `previous_J` is the prior derivative with respect to log LR. Positive alignment favors increasing LR; negative favors reducing it. The final mean alignment was negative in both adaptive-LR arms, so they were still receiving a signal to decrease LR.

## Implementation and controlled settings

The original model architecture was copied from the user's existing modded-nanogpt MuonH experiment. Its repository was not edited. `provenance.json` identifies the original source and hash. The executed training source hashes match the included files.

All arms share 12 blocks, width 768, sequence length 1024, vocabulary 50304, global batch 524288 tokens, 72 constrained matrices, Muon momentum 0.95, and 12 BF16 Newton–Schulz iterations. The raw summed gradient feeds Muon; controller signals use the mean-token-loss gradient. Embeddings, the output head, biases and normalization parameters retain the original auxiliary Adam schedule, including its final-40% decay.

The radius controller uses gradient descent on log radius with rate 0.1. The LR controller uses the next batch's gradient against the exact stored normalization derivative, with rate 1.0. For `u = W/‖W‖`, unit Muon proposal `d`, `v = u − ηd`, and `q = v/‖v‖`:

```text
W_next = R_new q
J = ∂W_next/∂log η = −R_new η/‖v‖ × [d − q〈q,d〉]
h_LR = 〈next_gradient_of_mean_loss, J〉
log η ← log η − h_LR
```

This includes the exact tangent projection through normalization. It is a local partial derivative: the incoming weights, direction, momentum and radius decision are held fixed. It does not differentiate through the whole training history. Radius adaptation uses `〈gradient_of_mean_loss, W〉` for the current log-radius derivative. All rates, bounds and clipping rules are documented in `README.md` and each run's configuration.

## What was actually tested

- Fourteen local unit tests, small CPU model runs and distributed CPU consistency checks passed before leasing GPUs. Local trainer checkpoint replay was exact.
- Initial 32-step GPU pilots for `lr` and `both` had finite, improving losses but failed strict checkpoint replay: relative parameter errors were approximately 0.0082 and 0.0081. Those attempts and an additional LR replay diagnostic are retained separately. The repeated LR diagnostic used a different compiler-cache path, so it does not isolate a single cause.
- Enabling deterministic CUDA execution and fixed collective settings, with the optimizer rule unchanged, resolved replay differences. Three fresh 32-step pilots passed all declared gates. Restoring each step-16 checkpoint and replaying to step 32 produced **bit-for-bit identical parameters and exactly identical validation loss**.
- The CUDA normalization derivative matched automatic differentiation to maximum absolute error 3.47e-18 and finite differences to 1.65e-11.
- All three original passing pilot checkpoints continued to step 3325; the replay branches were not used as full-run parents. Every arm has 239400 unique matrix-step records, giving **718200 complete, finite records** overall.
- No active controller reached a hard bound. Each enabled controller clipped its proposed log change on just one matrix-step out of 239400 (about 0.00042%). The largest relative radius projection error across all arms was 2.38e-7, and all normalization denominators stayed above 0.9986. The largest measured angular step was about 0.01813 radians.
- All three archives were downloaded and their SHA-256 checksums verified. Final checkpoints contain the model, eight optimizer-rank files and a completion marker. All three leases were released; other chats' leases were left alone.

A small Python-version incompatibility in the archive checksum helper was fixed after training; it did not affect any training code, numerical result or checkpoint. The runtime was Python 3.10 with PyTorch 2.11.0+cu128 and CUDA 12.8, not the source repository's pinned PyTorch 2.10.

## Limits

This is one seed and one choice of controller rates, with no matched fixed-radius/fixed-LR-schedule run. It measures practical finite-value behavior, projection accuracy, loss and controller activity; it does not estimate a theoretical stability boundary or curvature spectrum. Auxiliary learning rates still use their original schedule. Timing includes instrumentation and differs from the tuned baseline path. The results support retaining the scheduled matrix LR for these settings; they do not settle whether a tuned lag-one controller can replace it.

## Saved evidence

`gpu-results/completed-verification.json` and `final-comparison-verification.json` contain machine-readable verification. Each `gpu-results/ARM/` includes a checksum manifest and the complete compressed evidence archive. Its `adaptive-ARM-deterministic/` directory contains raw per-rank matrix logs, training/validation losses, exact command arrays, configuration, hardware/data manifests, derivative/replay checks, final matrix statistics, and analysis curves. The old failed pilot branches remain separate.

Large model/optimizer weights were not downloaded. Their exact durable locations are in `gpu-results/leases.json` and each `final_checkpoint_inventory.json`. Final resumable checkpoints are under `/scratch/checkpoints/jackzheng/adaptive-hyperball-20261126/LEASE_ID/adaptive-ARM-deterministic/full/step_003325`. They remain available after GPU release. The final non-checkpoint weight copies also remain in the corresponding `/persist/data/runs/LEASE_ID/.../full/` directories.

The ZIP packages source, reports, plots, CSVs, local verification and each compressed GPU evidence archive once. It excludes large checkpoint weights and duplicate expanded raw logs.

## Reproduce

Use the included source files on an eight-H100 machine with the recorded environment (PyTorch 2.11.0+cu128, CUDA 12.8, wandb 0.19.11) and the same cached FineWeb shards. `gpu-results/leases.json` maps arms to exact artifact/checkpoint locations. Each exported `environment.json`, `data_manifest.json`, `config.json`, and `*.command.json` records the hardware, data hashes, effective settings and executed arguments.

For each arm, on its own GPU machine, choose a fresh output root and run the pilot, then replay:

```sh
arm=lr # use radius or both for the other machines
run_root=/persist/data/runs/LEASE_ID/reproduce-$arm
python gpu_stage.py --arm "$arm" --stage pilot --root "$run_root"
python gpu_stage.py --arm "$arm" --stage replay --root "$run_root"
python check_pilot.py "$run_root"
```

Inspect all three gates. Then continue each passing original pilot to the full horizon:

```sh
nohup python gpu_stage.py --arm "$arm" --stage full --root "$run_root" \
  > "$run_root/full.driver.log" 2>&1 < /dev/null &
```

The stage driver sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `NCCL_ALGO=Ring`, `NCCL_PROTO=Simple`, a shared per-machine compiler cache, and four compiler threads. It enables deterministic PyTorch algorithms and disables TF32. It stages the already-cached shards from `/scratch/datasets/fineweb10B-gpt2` to `/tmp/adaptive-hyperball-data`; it does not download data. Use a new root to avoid overwriting existing evidence. The command runs 32 pilot steps, verifies restoration from step 16, then resumes the original step-32 checkpoint through step 3325. The pilot belongs to the full training trajectory and is not an extra 32 steps on top.

After completion:

```sh
python analyze_run.py "$run_root"
python export_run.py "$run_root"
```

The export excludes large `.pt` weights, which remain in durable remote storage. It includes raw logs, source, diagnostics, command records and per-step summary curves. Pull `results.tar.gz` and `export_manifest.json` from the parent directory, verify the SHA-256, and unpack each arm under `gpu-results/ARM/`. Then:

```sh
MPLCONFIGDIR=/tmp/adaptive-hyperball-mpl python plot_results.py
python -m unittest discover -p 'test_*.py' -v
```

These commands reproduce the numerical procedure and comparisons; bitwise reproducibility across different GPU types or software versions is not claimed. The actual launch used the CLI's declare/push/exec/pull workflow and registered each pilot, replay and full run separately for its offline metrics.
