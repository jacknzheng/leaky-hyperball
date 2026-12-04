import concurrent.futures as cf,json,pathlib,re,time,subprocess,threading
from sweep import cli,remote,log,logdir,pilot
second='c916c40b-3b13-4850-ba81-babed19e0307'
def watch(id,rates):
    art='/persist/data/runs/'+id
    names={f's0-lr{x}-adaptive' for x in rates}
    seen=set()
    done=set()
    while len(done)<len(names):
        snap=remote(id,'for d in "$ARTIFACT_DIR"/s0-lr*-adaptive; do test -d "$d" || continue; echo NAME=$(basename "$d"); tail -1 "$d/console.log" | cut -c1-200; find "$d" -name "*.wandb" | head -1; grep -E "^step:[0-9]+/3250 val_loss:" "$d/console.log" | tail -1; done')
        for block in snap.split('NAME=')[1:]:
            name,_,body=block.partition('\n')
            if name not in names or name in done: continue
            log(name+' '+body.splitlines()[0] if body else name+' starting')
            mat=re.search(r'^(/[^\n]+\.wandb)$',body,re.M)
            if name not in seen and mat:
                cli('gpu','declare',id,'--name',name,'--description','Seed 0 radial correction at cooldown through 3250 updates','--wandb-path',mat[1].rsplit('/',1)[0])
                seen.add(name)
            if body.startswith('COMPLETE ') or body.startswith('FAILED '):
                folder=logdir/name;folder.mkdir(exist_ok=True)
                for file in ('norms.jsonl','console.log'):
                    cli('gpu','pull',id,art+'/'+name+'/'+file,str(folder/file))
                final=re.search(r'^step:3250/3250 val_loss:(\S+)',(folder/'console.log').read_text(),re.M)
                ok=body.startswith('COMPLETE ') and bool(final)
                ck=f'/scratch/checkpoints/jackzheng/muon-radial-20261126/{name}/step-3250'
                files={}
                if ok:
                    sizes=remote(id,f'cd {ck} && test -f READY && stat -c "%n %s" *.pt')
                    files=dict((k,int(v)) for k,v in [ln.split() for ln in sizes.splitlines()])
                    assert len(files)==9 and min(files.values())>1000
                    # Pull from live machine's committed contents if the volume client's last snapshot was stale.
                    try:
                        rows=[json.loads(ln) for ln in (folder/'norms.jsonl').read_text().splitlines()]
                        assert rows[-1]['step']==3250
                    except (ValueError,AssertionError):
                        remote(id,'sync /persist')
                        cli('gpu','pull',id,art+'/'+name+'/norms.jsonl',str(folder/'norms.jsonl'))
                        assert json.loads((folder/'norms.jsonl').read_text().splitlines()[-1])['step']==3250
                (folder/'result.json').write_text(json.dumps(dict(run=name,lease=id,step=3250 if ok else None,val_loss=float(final[1]) if ok else None,checkpoint=ck if ok else None,files=files),indent=2))
                done.add(name);log('SAVED '+name)
        if done!=names: time.sleep(50)
    cli('gpu','down',id)
    log('RELEASED '+id)
with cf.ThreadPoolExecutor(2) as pool:
    futures=[pool.submit(watch,pilot,['0.025','0.01768','0.03536']),pool.submit(watch,second,['0.0125','0.05'])]
    for fut in cf.as_completed(futures): fut.result()
