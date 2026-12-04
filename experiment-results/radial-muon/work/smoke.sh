#!/usr/bin/env bash
set -euo pipefail
cd /workspace
export OMP_NUM_THREADS=2 WANDB_MODE=offline
base=(python -m torch.distributed.run --standalone --nproc_per_node=8 /workspace/train.py --data /tmp/radial-data --smoke --seed 0 --switch 3 --mode exact --stop 4)
root=/tmp/radial-deterministic
"${base[@]}" --checkpoints "$root/full" --output "$ARTIFACT_DIR/det-full"
"${base[@]}" --resume "$root/full/step-3" --checkpoints "$root/resume" --output "$ARTIFACT_DIR/det-resume"
python - <<'PY'
import torch,pathlib,json,os
root=pathlib.Path('/tmp/radial-deterministic')
def compare(a,b):
    if isinstance(a,torch.Tensor):
        assert torch.equal(a,b), (a.shape, (a.float()-b.float()).abs().max().item())
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        for x,y in zip(a,b,strict=True): compare(x,y)
    else: assert a==b
for f in ['common.pt']+[f'rank{k}.pt' for k in range(8)]:
    compare(*[torch.load(root/x/'step-4'/f,weights_only=True,map_location='cpu') for x in ['full','resume']])
print('SMOKE_RESUME_BITWISE_EQUAL',flush=True)
PY
