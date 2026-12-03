#!/usr/bin/env bash
set -u
cd /workspace/lr-ablation-r5
export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1

for LR in 0.016 0.020 0.022; do
  OUT="lr_${LR}"
  echo "=== [$(date -u +%FT%TZ)] STARTING LR=${LR} -> ${OUT} ==="
  torchrun --standalone --nproc_per_node=4 train.py inner 5 "${LR}" "${OUT}" > "${OUT}.stdout.log" 2>&1
  RC=$?
  echo "=== [$(date -u +%FT%TZ)] FINISHED LR=${LR} rc=${RC} ==="
  if [ -f "${OUT}/result.json" ]; then
    cat "${OUT}/result.json"
    echo ""
  fi
done
echo "=== [$(date -u +%FT%TZ)] ALL_DONE ==="
