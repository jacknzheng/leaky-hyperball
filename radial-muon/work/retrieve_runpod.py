import hashlib
import re
import subprocess
import sys
from pathlib import Path
sys.argv[1:]=['unused']
from runpod_ssh import ssh,host,copy,out
base='/workspace/muon-run'
remote=['cd '+base, 'while [ ! -f exit-code ]; do sleep 8; done', 'test "$(cat exit-code)" = 0', 'test -f checkpoints/step-3250/READY', 'cd checkpoints/step-3250', 'sha256sum common.pt rank{0..7}.pt READY']
result=subprocess.run(ssh+[host,' && '.join(remote)], text=True, capture_output=True)
if result.returncode:
    print('Remote run failed. Verify logs.',flush=True)
    sys.exit(result.returncode)
out.mkdir(parents=True,exist_ok=True)
checks={}
for l in result.stdout.splitlines():
    m=re.fullmatch(r'([a-f0-9]{64})  (common\.pt|rank[0-7]\.pt|READY)',l)
    if m: checks[m.group(2)]=m.group(1)
assert len(checks)==10
print('Final checkpoint ready. Retrieving results.',flush=True)
copy([host+':'+base+'/logs/console.log',host+':'+base+'/logs/norms.jsonl',host+':'+base+'/logs/train.log'],str(out)+'/')
copy([host+':'+base+'/checkpoints/step-3250'],str(out)+'/')
for name,digest in checks.items():
    with (out/'step-3250'/name).open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
    assert actual==digest,name
(out/'checkpoint-sha256.txt').write_text(result.stdout)
print('Verified every file in the retrieved final checkpoint against pod SHA-256.',flush=True)
