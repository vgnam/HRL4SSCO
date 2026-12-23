"""State-level paired metrics and graph bootstrap. Test results do not select a checkpoint."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent/'runs'/'intact37'
def read(name):
    with (out/name).open(encoding='utf8',newline='') as f: return list(csv.DictReader(f))
def save(name,rows):
    with (out/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def key(r):
    return tuple(int(r[k]) for k in ['graph','day','seed'])
def summarize():
    data=read('predictions.csv')+read('direct_predictions.csv')
    controls=(out/'film_controls_queries.csv').is_file() and (out/'film_controls_queries.csv').read_bytes()==(out/'queries.csv').read_bytes()
    if controls:data+=read('film_controls_predictions.csv')
    metrics=['both','changed','matched','delta','shortfall','witness_both','hit_a','hit_b','swapped']
    grouped=defaultdict(lambda:defaultdict(list))
    for r in data:grouped[r['group'],r['mode'],r['mask']][r['model']].append(r)
    queries=read('queries.csv')
    stats=[];details=[];diff=[]
    for (group,mode,mask),methods in grouped.items():
        expected=sorted((int(q['graph']),int(q['day']),s) for q in queries if
            (q['group'],q['mode'],q['mask'])==(group,mode,mask) for s in (41,42,43))
        assert len(expected)==len(set(expected)) and len(methods)==(13 if controls else 11)
        values={}
        for k,rows in methods.items():
            rows.sort(key=key)
            assert [key(r) for r in rows]==expected
            a=values[k]=np.array([[float(r[m]) for m in metrics] for r in rows])
            assert (a[:,0]<=a[:,1]).all() and (a[:,2]+a[:,-1]<=1).all()
            for seed in [0,41,42,43]:
                sel=a if not seed else a[np.array([i[2] for i in expected])==seed]
                rs=dict(group=group,mode=mode,mask=mask,model=k,seed=seed if seed else 'all',
                    states=len(expected)//3,graphs=len({i[0] for i in expected}),trials=len(sel),
                    n_both=int(sel[:,0].sum()),n_changed=int(sel[:,1].sum()),n_witness=int(sel[:,5].sum()),
                    **dict(zip(metrics,sel.mean(0).round(7))))
                if seed:details.append(rs)
                else:
                    stats.append(rs)
                    if mask=='ban' and mode in ('priority','cross'):
                        print(group,mode,k,len(sel),rs['n_both'],rs['n_changed'],rs['matched'],rs['shortfall'])
        graphs,ix=np.unique([i[0] for i in expected],return_inverse=True)
        boot=np.random.default_rng(3701).integers(0,len(graphs),(5000,len(graphs)))
        den=np.bincount(ix)[boot].sum(1)
        for left,right in ([(m,'critic_pool') for m in methods if m!='critic_pool']+
              [('bilinear',m) for m in ['bilinear_nolocal','bilinear_separate','bilinear_nomargin','contrast','film']]+
              [('bilinear_z','bilinear'),('film_z','film'),('concat_z','contrast'),('direct','bilinear_z')]+
              ([('film_z','film_nolocal_z'),('film_z','film_separate_z')] if controls else [])):
            d=values[left]-values[right]
            for n,m in enumerate(metrics[:5]):
                means=np.bincount(ix,weights=d[:,n])[boot].sum(1)/den
                lo,hi=np.quantile(means,[.025,.975])
                diff.append(dict(group=group,mode=mode,mask=mask,left=left,right=right,metric=m,
                                 graphs=len(graphs),gap=d[:,n].mean(),lo=lo,hi=hi))
    save('summary.csv',stats);save('by_seed.csv',details);save('paired.csv',diff)
    ret=read('retention.csv')+read('direct_retention.csv')
    if controls:ret+=read('film_controls_retention.csv')
    rs=[]
    for eps in ['0.5','1.0']:
        for mask in ['ban','full']:
            for k in methods:
                sub=[r for r in ret if r['eps']==eps and r['mask']==mask and r['model']==k]
                assert len(sub)==297
                rs.append(dict(eps=eps,mask=mask,model=k,n_success=sum(int(r['success']) for r in sub),
                    trials=297,mean_shortfall=round(np.mean([float(r['shortfall']) for r in sub]),6)))
    save('retention_summary.csv',rs)
if __name__=='__main__':summarize()
