#!/usr/bin/env bash
set -euo pipefail
cd /workspace/muon-run
export OMP_NUM_THREADS=2 WANDB_MODE=offline PYTHONUNBUFFERED=1
python - <<'PY'
import torch
assert torch.__version__.split('+')[0]=='2.11.0', torch.__version__
assert torch.version.cuda=='12.8'
assert torch.cuda.device_count()==8
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), flush=True)
PY
if ! python -c 'import wandb'; then python -m pip install -q wandb; fi
mkdir -p data logs checkpoints
python - <<'PY'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen, Request
import time, shutil
import torch
manifest = dict(torch.load('step-975/common.pt', weights_only=True, map_location='cpu')['config']['files'])
names = list(manifest) + ['fineweb_val_000000.bin']
def fetch(name):
    path = Path('data')/name
    tmp = path.with_suffix('.part')
    url = 'https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/889765ea1f903759787add96995d81171b632d0c/' + name
    for attempt in range(4):
        try:
            with urlopen(Request(url,headers={'User-Agent':'Muon-training-data/1'}), timeout=80) as src, tmp.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=1024*1024)
            import struct
            with tmp.open('rb') as f:
                magic,version,tokens=struct.unpack('<3i',f.read(12))
            assert (magic,version)==(20240520,1) and tmp.stat().st_size==1024+2*tokens
            assert tmp.stat().st_size==manifest.get(name,tmp.stat().st_size)
            tmp.replace(path)
            return
        except Exception:
            if attempt==3: raise
            time.sleep(2**attempt)
with ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(fetch,names))
print('Verified data headers and manifest', len(names), flush=True)
PY
python -m torch.distributed.run --standalone --nproc_per_node=8 train-hyperradius.py --data data --mode hyperradius --radius-lr 1.0 --seed 0 --peak-lr 0.0275 --resume step-975 --output logs --checkpoints checkpoints > logs/console.log 2>&1
test -f checkpoints/step-3250/READY
for file in common rank{0..7}; do test -s "checkpoints/step-3250/$file.pt"; done
echo 'Verified complete step-3250 checkpoint'
