#!/usr/bin/env bash
set -euo pipefail
ck=/scratch/checkpoints/jackzheng/muon-radial-20261126
base="$ARTIFACT_DIR/s0-lr0.025-baseline/console.log"
while ! grep -q '^COMPLETE s0-lr0.025-baseline' "$base"; do
    if grep -Eq '(ChildFailedError|FloatingPointError|OutOfMemoryError|Traceback)' "$base"; then exit 1; fi
    sleep 10
done
for mode in adaptive scheduled exact; do
    name="s0-lr0.025-$mode"
    mkdir -p "$ARTIFACT_DIR/$name"
    bash /workspace/run-one.sh "$mode" 0.025 0 >"$ARTIFACT_DIR/$name/console.log" 2>&1
    test -f "$ck/$name/step-3250/READY"
done
echo CENTER_COMPLETE
