from pathlib import Path
import json,csv,re,statistics
base=Path('outputs/muon-radial')
rows=[]
for folder in sorted((base/'runs').glob('s*-lr*')):
    if not (folder/'console.log').exists() or not (folder/'norms.jsonl').exists(): continue
    console=(folder/'console.log').read_text()
    validations=dict((int(k), float(v)) for k,v in re.findall(r'^step:(\d+)/3250 val_loss:([\d.]+)',console,re.M))
    lines=(folder/'norms.jsonl').read_text().splitlines()
    if folder.name == 's0-lr0.025-adaptive':
        prefix=base/'reference-prefix'
        prefix_vals={int(k):float(v) for k,v in re.findall(r'^step:(\d+)/3250 val_loss:([\d.]+)',(prefix/'console.log').read_text(),re.M) if int(k)<=975}
        validations={**prefix_vals,**validations}
        lines=[line for line in (prefix/'norms.jsonl').read_text().splitlines() if line.strip() and json.loads(line)['step']<=975]+lines
    for line in lines:
        r=json.loads(line)
        m=list(r['matrices'].values())
        angles=[v['angle_radians'] for v in m if v['angle_radians'] is not None]
        row=dict(run=folder.name,step=r['step'], mode=r['mode'],lr=r['lr'],raw_grad_norm=r['grad_norm'],
                 total_weight_pre=r['weight_pre'],muon_weight_pre=sum(v['weight_pre']**2 for v in m)**.5,
                 muon_weight_post=sum(v['weight_post']**2 for v in m)**.5,
                 muon_raw_grad_norm=sum(v['grad_norm']**2 for v in m)**.5,
                 median_angle_rad=statistics.median(angles) if angles else '',negative_decay_matrices=sum(v['decay']<0 for v in m),val_loss=validations.get(r['step'],''))
        rows.append(row)
if rows:
    with (base/'measurements.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    for row in rows:
        if row['step'] in (975,1000,2000,3250): print(row)
