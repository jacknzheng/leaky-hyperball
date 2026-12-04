import time, pathlib, subprocess, re, json
from sweep import cli,remote,log,pilot,logdir
art='/persist/data/runs/'+pilot
names=['s0-lr0.025-'+m for m in ['baseline','adaptive','scheduled','exact']]
seen={names[0]}
done=set()
while True:
    state=remote(pilot,'for d in "$ARTIFACT_DIR"/s0-lr0.025-*; do echo NAME=$(basename "$d"); tail -1 "$d/console.log" | cut -c1-160; find "$d" -name "*.wandb" | head -1; grep -E "^step:[0-9]+/3250 val_loss:" "$d/console.log" | tail -1; done')
    for block in state.split('NAME=')[1:]:
        name,_,body=block.partition('\n')
        if name not in names or name in done: continue
        log(name+' '+body.splitlines()[0] if body else name)
        match=re.search(r'^(/[^\n]+\.wandb)$',body,re.M)
        if name not in seen and match:
            cli('gpu','declare',pilot,'--name',name,'--wandb-path',match[1].rsplit('/',1)[0])
            seen.add(name)
        if body.startswith('COMPLETE '):
            folder=logdir/name
            folder.mkdir(exist_ok=True)
            for f in ('norms.jsonl','console.log'): cli('gpu','pull',pilot,art+'/'+name+'/'+f,str(folder/f))
            ck=f'/scratch/checkpoints/jackzheng/muon-radial-20261126/{name}/step-3250'
            sizes=remote(pilot,f'cd {ck} && test -f READY && stat -c "%n %s" *.pt')
            files=dict((k,int(v)) for k,v in [line.split() for line in sizes.splitlines()])
            assert len(files)==9 and min(files.values())>1000
            val=float(re.search(r'^step:3250/3250 val_loss:(\S+)',(folder/'console.log').read_text(),re.M)[1])
            (folder/'result.json').write_text(json.dumps(dict(run=name,lease=pilot,step=3250,val_loss=val,checkpoint=ck,files=files),indent=2))
            done.add(name)
            log(f'VERIFIED {name} final_val={val}')
        elif ('Error' in body.splitlines()[0] or 'traceback' in body.splitlines()[0].lower()):
            raise RuntimeError(body)
    if len(done)==len(names):
        subprocess.run(['python3','work/summarize.py'],check=True)
        cli('gpu','down',pilot)
        log('CENTER_RELEASED')
        break
    time.sleep(45)
