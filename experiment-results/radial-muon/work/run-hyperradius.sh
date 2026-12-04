#!/usr/bin/env bash
set -euo pipefail
cd /workspace
export OMP_NUM_THREADS=2 WANDB_MODE=offline
mode=$1
peak=$2
seed=$3
name="s${seed}-lr${peak}-${mode}"
checkpoints="/scratch/checkpoints/jackzheng/muon-radial-20261126/$name"
mkdir -p /tmp/radial-data
echo "Staging the original 19 training shards and validation shard"
pids=()
dataset=/scratch/datasets/fineweb10B-gpt2
for suffix in {000001..000019}; do
    shard=( "$dataset"/*/fineweb_train_"$suffix".bin )
    [[ -f "${shard[0]:?}" ]]
done
for suffix in {000001..000019}; do
    cp "$dataset"/*/fineweb_train_"$suffix".bin /tmp/radial-data/ &
    pids+=( "$!" )
    if (( ${#pids[@]} == 4 )); then
        for pid in "${pids[@]}"; do wait "$pid"; done
        pids=()
    fi
done
for pid in "${pids[@]}"; do wait "$pid"; done
cp "$dataset"/*/fineweb_val_*.bin /tmp/radial-data/
echo "Training from the step-975 checkpoint"
python -m torch.distributed.run --standalone --nproc_per_node=8 train.py --data /tmp/radial-data --resume "/scratch/checkpoints/jackzheng/muon-radial-20261126/s0-lr0.0275-adaptive/step-975" --mode "$mode" --seed "$seed" --peak-lr "$peak" --output "$ARTIFACT_DIR/$name" --checkpoints "$checkpoints"
test -f "$checkpoints/step-3250/READY"
for file in common rank{0..7}; do test -s "$checkpoints/step-3250/$file.pt"; done
sync /scratch
sync /persist
echo "COMPLETE $name"
