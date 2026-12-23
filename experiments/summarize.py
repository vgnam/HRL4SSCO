"""Aggregate at the state level, averaging over training seeds. Run after both inverse jobs."""
from pathlib import Path
import csv,statistics as stats,json
here=Path(__file__).parent
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (here/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if 'eps' not in r or r['mask']=='ban':print(*r.values())
aim=[]
for p in sorted((here/'runs'/'aim_42').glob('*.json')):
    info=json.loads(p.read_text())
    rows=read(p.with_suffix('.csv'))
    assert len(rows)==100 and len(set(r['graph_seed'] for r in rows))==100
    assert all(sum(len(a) for a in json.loads(r['actions']))==10 for r in rows)
    assert abs(stats.mean(float(r['spread']) for r in rows)-info['spread'])<1e-6
    aim.append(info)
assert len(aim)==7
save('aim_summary.csv',aim)
inv=here/'runs'/'inverse'
data=read(inv/'predictions.csv')+read(inv/'extra.csv')
summary=[]
for k in ['oracle','score','BC','transition','repair','multi','goal','critic','separate','shared']:
    ns=1 if k in ('oracle','score') else 3
    for mask in ['ban','full']:
        for eps in ['0.5','1.0']:
            rows=[r for r in data if r['model']==k and r['mask']==mask and r['eps']==eps]
            assert len(rows)==99*ns==len(set((r['graph'],r['day'],r['seed']) for r in rows))
            assert all(int(r['success'])<=int(r['feasible']) for r in rows)
            summary.append(dict(model=k,mask=mask,eps=eps,states=99,seeds=ns,
                feasible=sum(int(r['feasible']) for r in rows)//ns,
                mean_successes=round(sum(int(r['success']) for r in rows)/ns,3),
                mean_shortfall=round(stats.mean(float(r['shortfall']) for r in rows),4),
                excess_over_oracle=round(stats.mean(float(r['excess']) for r in rows),4)))
save('inverse_summary.csv',summary)
