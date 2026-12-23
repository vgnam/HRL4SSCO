"""Aggregate paired intent interventions, clustering by graph across days and seeds."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

out=Path(__file__).resolve().parent/'runs'/'section37'
def read(fname):
    with (out/fname).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))
def write(fname,rs):
    with (out/fname).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)
metrics=['changed','hit_a','hit_b','both','matched','swapped','delta','shortfall','witness_both']
queries=read('queries.csv')
pred=read('predictions.csv')
groups=defaultdict(list)
for r in pred:groups[r['mode'],r['mask'],r['model']].append(r)
stats=[];details=[]
for (mode,mask,k),rows in groups.items():
    allowed={(q['graph'],q['day']) for q in queries if q['mask']==mask and q['mode']==mode and q['eligible']=='1'}
    seeds=sorted(set(r['seed'] for r in rows))
    assert len(seeds)==(1 if k in ('oracle','score') else 3)
    assert len(rows)==len(allowed)*len(seeds)
    for seed in seeds:
        ss=[r for r in rows if r['seed']==seed]
        assert {(r['graph'],r['day']) for r in ss}==allowed
        details.append(dict(mode=mode,mask=mask,model=k,seed=seed,states=len(ss),
            **{m:round(np.mean([float(r[m]) for r in ss]),7) for m in metrics}))
    values=np.array([[float(r[m]) for m in metrics] for r in rows])
    margins=np.array([[float(r[m]) for m in ('margin_a','margin_b')] for r in rows])
    changes=np.abs(margins[:,0]-margins[:,1])
    graphs,labels=np.unique([r['graph'] for r in rows],return_inverse=True)
    counts=np.bincount(labels)
    # Resample graphs. Keep days and repeated seed predictions together.
    rng=np.random.default_rng(3701)
    draw=rng.integers(0,len(graphs),(5000,len(graphs)))
    den=counts[draw].sum(1)
    conf={}
    for name in ('delta','changed','both','witness_both'):
        sums=np.bincount(labels,weights=values[:,metrics.index(name)])
        distr=sums[draw].sum(1)/den
        lo,hi=np.quantile(distr,[.025,.975])
        conf[name+'_lo']=round(lo,6)
        conf[name+'_hi']=round(hi,6)
    stats.append(dict(mode=mode,mask=mask,model=k,states=len(allowed),graphs=len(graphs),trials=len(rows),
        n_changed=int(values[:,0].sum()),n_both=int(values[:,3].sum()),n_witness=int(values[:,-1].sum()),
        margin_change_median=float(np.median(changes)),margin_abs_a_median=float(np.median(np.abs(margins[:,0]))),
        changes_above_1e5neg=int((changes>1e-5).sum()),
        **dict(zip(metrics,values.mean(0).round(7))),**conf))
write('summary.csv',stats)
write('seeds.csv',details)
for s in stats:
    if s['mode']=='priority' or s['model'] in ('shared','critic'):
        print(*[s[m] for m in ['mode','mask','model','states','graphs','trials','n_changed','n_both','n_witness','matched','swapped','delta','delta_lo','delta_hi','shortfall']])
