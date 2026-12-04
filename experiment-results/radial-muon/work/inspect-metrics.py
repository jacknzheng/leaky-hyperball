import json,os,statistics
from pathlib import Path
for p in sorted(Path(os.environ['ARTIFACT_DIR']).glob('s0-lr*/norms.jsonl')):
    records=[]
    for line in p.open():
        try: records.append(json.loads(line))
        except ValueError: pass
    if not records: continue
    for r in [records[0],records[-1]]:
        m=list(r['matrices'].values())
        weight=lambda key:sum(v[key]**2 for v in m)**.5
        print(p.parent.name,r['step'],r['mode'],'grad',round(r['grad_norm'],5),'muon_W',round(weight('weight_post'),3),'negative',sum(v['decay']<0 for v in m),'max_rel_change',max(abs(v['weight_post']/v['weight_pre']-1) for v in m if v['weight_pre']))
