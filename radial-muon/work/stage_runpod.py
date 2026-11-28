from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import hashlib
base=Path("work/runpod-input")
ck="/scratch/checkpoints/jackzheng/muon-radial-20261126/s0-lr0.0275-adaptive/step-975"
files=[(ck+"/"+name,base/"step-975"/name,size) for name,size in [("common.pt",1037127297)]+[(f"rank{i}.pt",42476320) for i in range(8)]+[("READY",0)]]
def fetch(item):
    remote,out,size=item
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file() and out.stat().st_size==size: return
    result=subprocess.run(["strangeloop","scratch","get",remote,str(out)],capture_output=True,text=True)
    if result.returncode:
        raise RuntimeError(out.name+" transfer failed: "+result.stderr.split("https:")[0][-400:])
    if out.stat().st_size!=size: raise ValueError(out.name+" length mismatch")
    print("Verified",out.name,size,flush=True)
with ThreadPoolExecutor(max_workers=3) as pool:
    list(pool.map(fetch,files))

with (base / "SHA256SUMS").open("w") as manifest:
    for _, path, _ in files:
        with path.open("rb") as f:
            checksum = hashlib.file_digest(f, "sha256").hexdigest()
        print(checksum, path.relative_to(base), sep="  ", file=manifest)
