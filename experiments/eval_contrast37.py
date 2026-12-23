"""Frozen 3.7 protocol: validate identical goals, masks, anchors and old predictions."""
import csv,json,time
import section37 as s
from section37 import base,np,torch
from train_contrast37 import out,save,seeds

def read(f):
    with f.open(encoding='utf8',newline='') as fp:return list(csv.DictReader(fp))
def id37(r):
    return int(r['graph']),int(r['day']),r['mask'],r['mode']
def k37(r):
    return (*id37(r),r['model'],int(r['seed']))
def make_tests():
    train=read(out/'train_queries.csv')
    tg={int(r['graph']) for r in train}
    ref={id37(r):r for r in read(s.out/'queries.csv')}
    assert len(ref)==594 and len(tg)==115 and not tg.intersection({i[0] for i in ref})
    tests=[];seen=set()
    for key,pairs,d,ban,y,x in s.test_states():
        tasks=[]
        for name,mask in [('ban',ban),('full',np.ones_like(ban))]:
            for mode,g,v,l,r,gap in s.build_queries(y,mask):
                uid=(*key,name,mode)
                old=ref[uid];seen.add(uid)
                assert np.array_equal(g,np.array([json.loads(old['g_a']),json.loads(old['g_b'])]))
                assert [s.decode(pairs,i) for i in [d,l,r]]==[old['teacher'],old['anchor_a'],old['anchor_b']]
                assert [mask.sum(),v[0].sum(),v[1].sum(),(v[0]&v[1]).sum()]==[int(old[f]) for f in ['candidates','size_a','size_b','intersection']]
                if int(old['eligible']):
                    assert v[0,l] and v[1,r] and not (v[0]&v[1]).any()
                    tasks.append((name,mode,g,v,l,r,mask))
        tests.append((key,pairs,d,ban,y,x,tasks))
    assert seen==set(ref) and len(tests)==99
    print('Verified all 594 goal pairs, eligibility, masks and anchors; no overlapping train graphs',flush=True)
    return tests

@torch.inference_mode()
def run():
    tests=make_tests()
    old={k37(r):r for r in read(s.out/'predictions.csv') if r['model'] in ['critic','shared']}
    results=[];retention=[];checked=0
    for seed in seeds:
        for kind in ('shared','critic','contrast','conflict','critic_pool'):
            critic=kind.startswith('critic')
            original=kind in ('shared','critic')
            path=(base.out if original else out)/f'{kind}_{seed}.pt'
            if not path.exists():raise FileNotFoundError(path)
            model=base.Net('critic' if critic else 'shared')
            model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            model.eval()
            rows=[]
            for (graph,day),pairs,d,ban,y,x,tasks in tests:
                h=model.trunk(x)
                def direct(goal):
                    z=torch.as_tensor(goal,dtype=torch.float32)[None,None,:].expand(1,x.shape[1],4)/10
                    return model.head(torch.cat([h,z],2))[0].squeeze(-1).numpy()
                pred=direct(np.zeros(4)) if critic else None
                def score(goal):
                    return (pred-goal).min(1) if critic else direct(goal)
                for name,mode,g,v,l,r,mask in tasks:
                    z=np.stack([score(a) for a in g])
                    assert np.isfinite(z).all()
                    best=np.where(mask,z,-np.inf).argmax(1)
                    p,q=best
                    assert mask[p] and mask[q]
                    ma=z[0,l]-z[0,r];mb=z[1,l]-z[1,r]
                    match=(int(v[0,p])+int(v[1,q]))/2
                    swap=(int(v[1,p])+int(v[0,q]))/2
                    row=dict(graph=graph,day=day,mask=name,mode=mode,model=kind,seed=seed,
                        chosen_a=s.decode(pairs,p),chosen_b=s.decode(pairs,q),changed=int(p!=q),
                        hit_a=int(v[0,p]),hit_b=int(v[1,q]),both=int(v[0,p] and v[1,q]),
                        matched=match,swapped=swap,delta=match-swap,
                        shortfall=float(np.maximum(0,(g-y[best]).max(1)).mean()),
                        witness_both=int(ma>0 and mb<0),margin_a=float(ma),margin_b=float(mb))
                    if original:
                        ref=old[k37(row)]
                        assert all(str(row[k])==ref[k] for k in ['chosen_a','chosen_b','both','witness_both'])
                        checked+=1
                    rows.append(row)
                for eps in (.5,1.):
                    g=y[d]-eps
                    gap=(g-y).max(1)
                    z=score(g)
                    for name,m in [('ban',ban),('full',np.ones_like(ban))]:
                        chosen=np.where(m,z,-np.inf).argmax()
                        retention.append(dict(graph=graph,day=day,model=kind,seed=seed,mask=name,eps=eps,
                            success=int(gap[chosen]<=1e-9),shortfall=max(0.,gap[chosen])))
            results.extend(rows)
            sub=[r for r in rows if r['mode']=='priority' and r['mask']=='ban']
            print(kind,seed,len(sub),*[sum(r[k] for r in sub) for k in ['changed','both','witness_both']],flush=True)
            save('predictions.csv',results);save('retention.csv',retention)
    assert checked==len(old)
    print('Verified',checked,'old paired predictions. DONE',flush=True)
if __name__=='__main__':run()
