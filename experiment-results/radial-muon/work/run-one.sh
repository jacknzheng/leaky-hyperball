#!/usr/bin/env bash
set -euo pipefail
cd /workspace
export OMP_NUM_THREADS=2 WANDB_MODE=offline
mode=$1
peak=$2
seed=$3
name="s${seed}-lr${peak}-${mode}"
ckbase="/scratch/checkpoints/jackzheng/muon-radial-20261126"
opts=()
if [[ "$mode" != baseline ]]; then opts+=(--resume "$ckbase/s${seed}-lr${peak}-baseline/step-975"); fi
python -m torch.distributed.run --standalone --nproc_per_node=8 train.py --data /tmp/radial-data --mode "$mode" --seed "$seed" --peak-lr "$peak" --output "$ARTIFACT_DIR/$name" --checkpoints "$ckbase/$name" "${opts[@]}"
sync /scratch
echo "COMPLETE $name"
