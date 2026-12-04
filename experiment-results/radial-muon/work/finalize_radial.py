from pathlib import Path
import json,csv,statistics,subprocess
base=Path('outputs/muon-radial')
summary=[]
for lr in (0.0125,0.01768,0.025,0.03536,0.05):
    folder=base/'runs'/f's0-lr{lr}-adaptive'
    if not (folder/'result.json').exists(): continue
    result=json.loads((folder/'result.json').read_text())
    rows=[json.loads(l) for l in (folder/'norms.jsonl').read_text().splitlines() if l.strip()]
    rows=[row for row in rows if row['mode']=='adaptive']
    if not rows: continue
    first,last=rows[0],rows[-1]
    def norm(r,key): return sum(x[key]**2 for x in r['matrices'].values())**.5
    start=norm(first,'weight_pre')
    end=norm(last,'weight_post')
    summary.append(dict(peak_lr=lr,seed=0,updates=last['step'],validation_loss=result['val_loss'],
        muon_weight_at_switch=start,muon_weight_at_end=end,muon_weight_change_pct=100*(end/start-1),
        model_grad_at_switch=first['grad_norm'],model_grad_at_end=last['grad_norm'],
        muon_grad_at_switch=norm(first,'grad_norm'),muon_grad_at_end=norm(last,'grad_norm'),
        median_angle_first_rad=statistics.median(v['angle_radians'] for v in first['matrices'].values()),
        median_angle_last_rad=statistics.median(v['angle_radians'] for v in last['matrices'].values()),
        negative_decay_samples=sum(v['decay']<0 for r in rows for v in r['matrices'].values()),
        matrix_samples=sum(len(r['matrices']) for r in rows),checkpoint=result['checkpoint']))
with (base/'sweep-results.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(summary[0]))
    writer.writeheader();writer.writerows(summary)
for row in summary:
    print(row['peak_lr'],row['validation_loss'],round(row['muon_weight_change_pct'],4),row['model_grad_at_end'])
