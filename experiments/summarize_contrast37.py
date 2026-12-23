"""Paired comparison on matched (graph, day, seed) observations."""
import csv
from pathlib import Path
import numpy as np

p=Path(__file__).resolve().parent/'runs'/'contrast37'
def read(f):
    with (p/f).open(encoding='utf8',newline='') as src:return list(csv.DictReader(src))
def write(f,rs):
    with (p/f).open('w',encoding='utf8',newline='') as dst:
        w=csv.DictWriter(dst,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def key(r):return tuple(int(r[k]) for k in ('graph','day','seed'))
models=['shared','conflict','contrast','critic','critic_pool']
groups=['priority','anchor05','anchor10']
stats=[];seeds=[];diff=[]
data=read('predictions.csv')
metrics=['changed','both','matched','swapped','delta','shortfall','witness_both','hit_a','hit_b']
for mode in groups:
    for mask in ['ban','full']:
        values={}
        for k in models:
            rows=sorted([r for r in data if r['mode']==mode and r['mask']==mask and r['model']==k],key=key)
            ids=[key(r) for r in rows]
            if k=='shared':order=ids
            assert ids==order and len(set(ids))==len(ids)
            assert len(rows)=={('priority','ban'):297,('priority','full'):267,
                              ('anchor05','ban'):198,('anchor05','full'):183,
                              ('anchor10','ban'):75,('anchor10','full'):54}[mode,mask]
            a=np.array([[float(r[m]) for m in metrics] for r in rows])
            assert np.all(a[:,0]>=a[:,1]) and np.all(a[:,2]+a[:,3]<=1)
            values[k]=a
            for seed in [0,41,42,43]:
                sel=a if not seed else a[np.array([i[2] for i in ids])==seed]
                rs=dict(mode=mode,mask=mask,model=k,seed=seed if seed else 'all',trials=len(sel),
                    n_change=int(sel[:,0].sum()),n_both=int(sel[:,1].sum()),n_witness=int(sel[:,6].sum()),
                    **dict(zip(metrics,sel.mean(0).round(7))))
                if seed:seeds.append(rs)
                else:
                    stats.append(rs)
                    if mode=='priority' or k in ('contrast','critic_pool'):
                        print(mode,mask,k,len(sel),rs['n_change'],rs['n_both'],rs['n_witness'],
                              *(rs[x] for x in ('matched','delta','shortfall')))
        graphs,ix=np.unique([i[0] for i in ids],return_inverse=True)
        boot=np.random.default_rng(3701).integers(0,len(graphs),(5000,len(graphs)))
        den=np.bincount(ix)[boot].sum(1)
        for k in ('shared','conflict','critic','critic_pool'):
            d=values['contrast']-values[k]
            for n,m in enumerate(metrics):
                means=np.bincount(ix,weights=d[:,n])[boot].sum(1)/den
                lo,hi=np.quantile(means,[.025,.975])
                diff.append(dict(mode=mode,mask=mask,comparison='contrast - '+k,metric=m,
                                 graphs=len(graphs),gap=d[:,n].mean(),lo=lo,hi=hi))
                if mode=='priority' and mask=='ban' and m=='both':
                    print('Paired both -',k,round(d[:,n].mean(),4),round(lo,4),round(hi,4))
write('summary.csv',stats);write('by_seed.csv',seeds);write('paired.csv',diff)
ret=read('retention.csv')
rs=[]
for eps in ['0.5','1.0']:
    for mask in ['ban','full']:
        for k in models:
            sub=[r for r in ret if r['eps']==eps and r['mask']==mask and r['model']==k]
            assert len(sub)==297
            rs.append(dict(eps=eps,mask=mask,model=k,n_success=sum(int(r['success']) for r in sub),
                trials=297,mean_shortfall=round(np.mean([float(r['shortfall']) for r in sub]),6)))
write('retention_summary.csv',rs)
