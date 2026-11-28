import json, os, shlex, subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parent
cfg=json.loads((root/'runpod-ssh-endpoint.json').read_text())
ssh=['ssh','-i',str(Path(os.environ['RUNPOD_SSH_KEY']).expanduser()),'-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=accept-new','-o','UserKnownHostsFile='+str(root/'runpod-known-hosts'),'-o','ConnectTimeout=12','-o','ServerAliveInterval=15','-p',str(cfg['port'])]
host='root@'+cfg['host']
repo=root.parent
out=repo/'outputs/muon-radial/runs/s0-lr0.0275-hyperradius-runpod'
def remote(cmd):
    subprocess.run(ssh+[host, cmd],check=True)
def copy(srcs,dest):
    subprocess.run(['rsync','-rt','--partial','--timeout=100','-e',shlex.join(ssh),*map(str,srcs),str(dest)],check=True)
action=sys.argv[1]
if action=='probe':
    remote("command -v python; test -d /workspace; df -h /dev/shm; nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c")
elif action=='start':
    remote('mkdir -p /workspace/muon-run')
    srcdir=repo/'outputs/muon-radial'
    copy([srcdir/'train-hyperradius.py',root/'runpod-seed0.sh',root/'runpod-input/SHA256SUMS',root/'runpod-input/step-975'],host+':/workspace/muon-run/')
    remote("cd /workspace/muon-run && sha256sum --check --quiet SHA256SUMS && { nohup bash -c 'bash runpod-seed0.sh; echo $? > exit-code' > boot.log 2>&1 < /dev/null & }")
elif action=='manifest':
    copy([root/'runpod-input/SHA256SUMS'],host+':/workspace/muon-run/')
elif action=='logs':
    out.mkdir(parents=True, exist_ok=True)
    copy([host+':/workspace/muon-run/logs/console.log',host+':/workspace/muon-run/logs/norms.jsonl'],str(out)+'/')
elif action=='checkpoint':
    out.mkdir(parents=True, exist_ok=True)
    copy([host+':/workspace/muon-run/checkpoints/step-3250'],str(out)+'/')
elif action=='cmd':
    remote(sys.argv[2])
