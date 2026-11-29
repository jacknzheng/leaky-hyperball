from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
import json, shutil, struct, time

root=Path(__file__).resolve().parent
data=root/'data'
data.mkdir(exist_ok=True)
manifest=dict(json.loads((root/'parent-config.json').read_text())['config']['files'])
names=list(manifest)+['fineweb_val_000000.bin']
revision='889765ea1f903759787add96995d81171b632d0c'
def fetch(name):
    path=data/name
    for attempt in range(4):
        try:
            if not path.exists():
                url=f'https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/{revision}/{name}'
                temp=path.with_suffix('.part')
                with urlopen(Request(url,headers={'User-Agent':'Soft-angular-experiment/1'}),timeout=90) as src,temp.open('wb') as dst:
                    shutil.copyfileobj(src,dst,length=1024*1024)
                temp.replace(path)
            with path.open('rb') as f:
                magic,version,tokens=struct.unpack('<3i',f.read(12))
            assert (magic,version)==(20240520,1)
            assert path.stat().st_size==1024+2*tokens
            assert path.stat().st_size==manifest.get(name,path.stat().st_size)
            print('Verified',name,path.stat().st_size,flush=True)
            return
        except Exception:
            if path.exists(): path.unlink()
            if attempt==3: raise
            time.sleep(2**attempt)
with ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(fetch,names))
(root/'dataset.json').write_text(json.dumps(dict(revision=revision,files={n:(data/n).stat().st_size for n in names}),indent=2))
