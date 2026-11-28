# Radial Muon experiments

These three training entry points are the source snapshots used for the seed-0 comparison on modded-nanogpt Track 3. Run commands from this directory. The trainers check source hashes when loading checkpoints.

| Variant | Trainer in `outputs/muon-radial/` | Mode | Validation loss at 3,250 |
|---|---|---|---|
| MuonC | `train.py` | `adaptive` | 3.27479 |
| Modified MuonH with fixed radius | `train-postnorm.py` | `postnorm` | 3.27473 |
| Modified MuonH with learned radii | `train-hyperradius.py` | `hyperradius` | 3.27475 |

All three use the same seed-0 prefix through update 975, peak Muon learning rate 0.0275 and the original Muon proposal Q after momentum, orthogonalization and matrix-shape scaling. MuonC steps to (1 − γλ)W − γQ, where λ = (γ‖Q‖²/2 − ⟨W,Q⟩)/‖W‖². Modified MuonH rescales W − γQ to the previous matrix norm. The learned variant makes the same update at 976. From 977 it rescales to ‖W‖ exp(−ηᵣ⟨g,W⟩), with the raw mean-per-token training gradient g and ηᵣ = 1.

## Reproduce the comparison

The production configuration used eight H100s on a single node, PyTorch 2.11.0 with CUDA 12.8, and W&B offline. Set `DATA` to the directory containing the 19 original FineWeb GPT-2 training shards and the validation shard. The RunPod script pins the dataset revision. Set `CKPT` to a writable checkpoint root with fresh output paths. The first command trains the shared prefix and MuonC branch. The other two resume the saved prefix.

```bash
export WANDB_MODE=offline
trainers=outputs/muon-radial
runs="$trainers/runs"
torchrun --standalone --nproc-per-node=8 "$trainers/train.py" --mode adaptive --data "$DATA" --seed 0 --peak-lr 0.0275 --output "$runs/s0-lr0.0275-adaptive" --checkpoints "$CKPT/adaptive"
torchrun --standalone --nproc-per-node=8 "$trainers/train-postnorm.py" --mode postnorm --data "$DATA" --seed 0 --peak-lr 0.0275 --resume "$CKPT/adaptive/step-975" --output "$runs/s0-lr0.0275-postnorm" --checkpoints "$CKPT/postnorm"
torchrun --standalone --nproc-per-node=8 "$trainers/train-hyperradius.py" --mode hyperradius --radius-lr 1 --data "$DATA" --seed 0 --peak-lr 0.0275 --resume "$CKPT/adaptive/step-975" --output "$runs/s0-lr0.0275-hyperradius-runpod" --checkpoints "$CKPT/hyperradius"
```

The sweep, provider launchers, CPU checks, plots and comparison scripts are in `work/`. Training writes validation and timing under `train.log` and per-matrix measurements under `norms.jsonl`. For the historical comparison scripts, also capture the trainer's console output to `console.log` in its run directory. With both MuonH logs available, run `python work/compare_runpod_hyperradius.py` and `python work/plot_layer_radii.py`. Plotting uses NumPy and Matplotlib.

For the original RunPod transfer workflow, put the host and port in `work/runpod-ssh-endpoint.json` and set `RUNPOD_SSH_KEY` to your local private-key path. `work/stage_runpod.py` retrieves the original Strange Loop prefix and writes the transfer checksum manifest. The historical Strange Loop runners reference the original storage layout. Training data, model checkpoints and credentials are external to this repository.

## CPU checks

```bash
python work/test_radial.py
python work/test_hyperradius.py
```

The trainers derive from Keller Jordan's modded-nanogpt. The upstream license is in `LICENSE.modded-nanogpt`.

## Seed-1 replication

Both radius variants used [the seed-1 trainer](outputs/muon-radial/train-radius-seed1.py). Use the same dataset and eight-GPU configuration above. Create the seed-1 prefix using the first command above with seed 1 and fresh output and checkpoint paths. Resume its step-975 checkpoint for each branch.

```bash
for mode in postnorm hyperradius; do
    out="$runs/s1-lr0.0275-$mode-runpod"
    mkdir -p "$out"
    torchrun --standalone --nproc-per-node=8 "$trainers/train-radius-seed1.py" --mode "$mode" --radius-lr 1 --data "$DATA" --seed 1 --peak-lr 0.0275 --resume "$CKPT/s1-adaptive/step-975" --output "$out" --checkpoints "$CKPT/s1-$mode" > "$out/console.log" 2>&1 || exit 1
done
```

The seed-1 prefix checkpoint root in this example is `$CKPT/s1-adaptive`. Both branches logged 72 matrices at updates 976, 977, and every 25 updates through 3,250. Each sampled training loss is measured on the batch before that update. Validation losses are measured after the indicated update. To rebuild the replication figures and tables from the published logs, run `python work/replicate-s1/report.py` from this directory.
