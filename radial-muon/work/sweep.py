"""Coordinate the authorized Track 3 runs. Run with python -u from this workspace."""
import argparse, concurrent.futures as cf, json, pathlib, subprocess, time, re, threading, shlex
root=pathlib.Path.cwd()
out=root/'outputs/muon-radial'
logdir=out/'runs'
logdir.mkdir(exist_ok=True)
lock=threading.Lock()
pilot='ec112dd0-df95-4df3-b919-f14bf41753d9'
def cli(*args, capture=True):
    p=subprocess.run(['strangeloop', *args],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode: raise RuntimeError(f'{args[:4]}: {p.stderr[-1000:]} {p.stdout[-1000:]}')
    return p.stdout.strip()
def remote(id,cmd):
    return cli('gpu','exec',id,'--','bash','-c',cmd)
def log(msg):
    with lock: print(time.strftime('%H:%M:%S'),msg,flush=True)
def run(id,art,mode,lr,seed):
    name=f's{seed}-lr{lr}-{mode}'
    completed=logdir/name/'result.json'
    if completed.exists(): return json.loads(completed.read_text())
    q=shlex.quote
    path=logdir/name
    path.mkdir(exist_ok=True)
    # Only this process starts the in-scope run names on these leases.
    cli('gpu','declare',id,'--name',name,'--description',f'Track 3 {mode} peak LR {lr} seed {seed}, 3250 updates')
    base=art+'/'+name
    cmd=f'mkdir -p {q(base)}; (bash /workspace/run-one.sh {q(mode)} {q(lr)} {seed}; echo $? > {q(base+"/exit")}) > {q(base+"/console.log")} 2>&1'
    remote(id,'nohup bash -c '+q(cmd)+' </dev/null >/dev/null 2>&1 &')
    declared=False
    while True:
        time.sleep(45)
        state=remote(id,f'tail -1 {q(base+"/console.log")} | cut -c1-200; find {q(base)} -name "*.wandb" | head -1; cat {q(base+"/exit")} 2>/dev/null || true')
        log(name+' '+state.splitlines()[0] if state else name+' initializing')
        if not declared:
            match=re.search(r'^(/[^\n]+\.wandb)$',state,re.M)
            if match:
                cli('gpu','declare',id,'--name',name,'--wandb-path',match[1].rsplit('/',1)[0])
                declared=True
        if re.search(r'^\d+$',state,re.M): break
        status=json.loads(cli('gpu','status',id,'--json'))
        if status['status'] not in ('ready','running'): raise RuntimeError(f'{name}: {status["status"]}')
        if status['expires_in_seconds']<900:
            cli('gpu','extend',id,'--hours','1')
    for file in ['norms.jsonl','console.log']:
        try: cli('gpu','pull',id,base+'/'+file,str(path/file))
        except RuntimeError as exc: log(str(exc))
    console=(path/'console.log').read_text() if (path/'console.log').exists() else remote(id,'tail -100 '+q(base+'/console.log'))
    vals=re.findall(r'^step:3250/3250 val_loss:([\d.]+)',console,re.M)
    ck=f'/scratch/checkpoints/jackzheng/muon-radial-20261126/{name}/step-3250'
    ok=state.splitlines()[-1:] == ['0'] and bool(vals)
    if ok: remote(id,'test -f '+q(ck+'/READY'))
    result=dict(name=name,lease=id,artifact=base,checkpoint=ck if ok else None,val_loss=float(vals[-1]) if ok else None,ok=ok)
    completed.write_text(json.dumps(result,indent=2))
    if not ok and 'FloatingPointError' not in console: raise RuntimeError(name+' failed: '+console[-1200:])
    return result
def worker(lr,seed,modes,existing=None):
    name=f'muon-radial-track3-s{seed}-lr{lr}'
    id=existing
    if not id:
        usage=json.loads(cli('usage','--json'))
        if usage['blocked'] or usage['compute_locked']: raise RuntimeError('Compute allowance blocked')
        id=json.loads(cli('gpu','up','--gpu','H100','--count','8','--hours','1','--image','sl-probe-torch211','--label',name,'--json'))['id']
    try:
        status=json.loads(cli('gpu','status',id,'--json'))
        assert status['gpu_count']==8 and status['gpu_type']=='H100'
        art=status['artifact_dir']
        if not existing:
            cli('gpu','push',id,str(out/'train.py'),'/workspace/train.py')
            cli('gpu','push',id,str(out/'run-one.sh'),'/workspace/run-one.sh')
            remote(id,'mkdir -p /tmp/radial-data && cp /scratch/datasets/fineweb10B-gpt2/*/*.bin /tmp/radial-data/')
        log(f'{lr} seed {seed} {id}')
        for mode in modes:
            result=run(id,art,mode,lr,seed)
            log(str(result))
            if mode=='baseline' and not result['ok']:
                if remote(id,'test -f '+shlex.quote(f'/scratch/checkpoints/jackzheng/muon-radial-20261126/s{seed}-lr{lr}-baseline/step-975/READY')+' && echo yes || echo no') != 'yes': break
    finally:
        cli('gpu','down',id)
def main():
    import sys
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--modes',nargs='+')
    parser.add_argument('--lr',nargs='+',default=['0.025','0.0125','0.05','0.00625','0.1'])
    parser.add_argument('--reuse-pilot',action='store_true')
    args=parser.parse_args()
    errors=[]
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        tasks=[]
        for lr in args.lr:
            modes=['baseline','scheduled','adaptive','exact'] + ([] if lr=='0.025' else ['fixed_k'])
            tasks.append(pool.submit(worker,lr,args.seed,args.modes or modes,pilot if lr=='0.025' and args.reuse_pilot else None))
        for t in cf.as_completed(tasks):
            try: t.result()
            except Exception as exc: log(repr(exc)); errors.append(str(exc))
    if errors: raise SystemExit(1)
if __name__=='__main__': main()
