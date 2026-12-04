#!/usr/bin/env bash
set -euo pipefail
cd /workspace
export OMP_NUM_THREADS=2 WANDB_MODE=offline
root=/scratch/checkpoints/jackzheng/muon-radial-20261126
if [[ "${1:-}" == after-center ]]; then
    shift
    until grep -q '^COMPLETE s0-lr0.025-adaptive' "$ARTIFACT_DIR/s0-lr0.025-adaptive/console.log"; do
        if grep -Eq 'ChildFailedError|FloatingPointError|OutOfMemoryError' "$ARTIFACT_DIR/s0-lr0.025-adaptive/console.log"; then exit 1; fi
        sleep 5
    done
fi
for peak in "$@"; do
    name="s0-lr${peak}-adaptive"
    dest="$ARTIFACT_DIR/$name"
    mkdir -p "$dest"
    if python -m torch.distributed.run --standalone --nproc_per_node=8 train.py --data /tmp/radial-data --mode adaptive --seed 0 --peak-lr "$peak" --output "$dest" --checkpoints "$root/$name" > "$dest/console.log" 2>&1; then
        test -f "$root/$name/step-3250/READY"
        sync /scratch
        echo "COMPLETE $name" >> "$dest/console.log"
    else
        echo "FAILED $name" >> "$dest/console.log"
    fi
done
echo RADIAL_QUEUE_COMPLETE
