"""Section 3.7: held-out paired interventions on goals. Never fits a model."""
from pathlib import Path
import csv, json
import run_inverse as base
from run_inverse import np, torch
out=Path(__file__).resolve().parent/'runs'/'section37'
out.mkdir(exist_ok=True,parents=True)
tol=1e-9
seeds=(41,42,43)
methods=['BC','multi','goal','shared','separate','critic','repair','transition']
def write(name,rows):
    with (out/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def build_queries(y,mask):
    # Lexicographic tie break maximizes the other objective, then keeps the first pair.
    a,b=y[:,0],y[:,3]
    ids=np.flatnonzero(mask)
    def anchor(i,j):
        tied=ids[i[ids]>=i[ids].max()-1e-10]
        return tied[j[tied].argmax()]
    left=anchor(a,b)
    right=anchor(b,a)
    floor=np.minimum(y[left],y[right])-.5
    common=mask & (y>=floor-tol).all(1)
    regret=np.maximum(a[ids].max()-a,b[ids].max()-b)
    gap=regret[common].min()
    # At 90% of the first simultaneous feasibility radius, each goal alone is
    # feasible but their intersection is empty. Confirm explicitly, even for ties.
    goals=np.stack([floor,floor])
    goals[0,0]=a[ids].max()-.9*gap
    goals[1,3]=b[ids].max()-.9*gap
    anchors=y[[left,right]]
    for mode,g in [('priority',goals),('anchor05',anchors-.5),('anchor10',anchors-1.)]:
        valid=np.array([mask & (y>=v-tol).all(1) for v in g])
        assert valid[0,left] and valid[1,right]
        yield mode,g,valid,left,right,gap

def decode(pairs,i):return '-'.join(map(str,pairs[i]))
def test_states():
    for j in np.flatnonzero((base.part=='teacher') & (base.ids%3==0)):
        adj=np.zeros((200,200),bool)
        adj[base.src[j,:base.ns[j]],base.dst[j,:base.ns[j]]]=True
        for t in range(9):
            A=np.flatnonzero(base.actions[j,t])
            if len(A)!=2:continue
            st=base.X[j,t]
            u=np.flatnonzero(st==0)
            pairs=u[np.array(np.triu_indices(len(u),1)).T]
            d=np.flatnonzero((pairs==A).all(1)).item()
            mask=~np.isin(pairs,A).any(1)
            y=base.exact(adj,st,pairs)
            key=(int(base.ids[j]),t+1)
            for eps in (.5,1.):
                assert int((((y[d]-y).max(1)<=eps+tol)&mask).sum())==base.lookup[(*key,eps)]
            yield key,pairs,d,mask,y,torch.from_numpy(base.features(adj,st,pairs))[None]

@torch.inference_mode()
def run():
    previous={}
    for file in ['predictions.csv','extra.csv']:
        with (base.out/file).open(newline='') as f:
            for r in csv.DictReader(f):
                if r['mask']=='ban' and r['eps']=='0.5':
                    previous[r['model'],int(r['seed']),int(r['graph']),int(r['day'])]=(int(r['a']),int(r['b']))
    models={}
    for k in methods:
        for seed in seeds:
            model=base.Net(k)
            model.load_state_dict(torch.load(base.out/f'{k}_{seed}.pt',weights_only=True,map_location='cpu'))
            models[k,seed]=model.eval()
    rows=[]; queries=[]; checked=0; seen=set()
    for key,pairs,d,ban,y,x in test_states():
        graph,day=key
        seen.add(key)
        tasks=[]
        for label,mask in [('ban',ban),('full',np.ones_like(ban))]:
            for mode,g,v,l,r,gap in build_queries(y,mask):
                inter=int((v[0]&v[1]).sum())
                elig=int(inter==0)
                meta=dict(graph=graph,day=day,mask=label,mode=mode)
                queries.append(dict(**meta,eligible=elig,teacher=decode(pairs,d),candidates=int(mask.sum()),
                    anchor_a=decode(pairs,l),anchor_b=decode(pairs,r),radius=gap,
                    g_a=json.dumps(g[0].tolist()),g_b=json.dumps(g[1].tolist()),
                    size_a=int(v[0].sum()),size_b=int(v[1].sum()),intersection=inter))
                if not elig:continue
                assert not (v[0]&v[1]).any() and l!=r
                tasks.append((meta,g,v,l,r,mask))
        def metrics(k,seed,task,z):
            meta,g,v,l,r,mask=task
            best=np.argmax(np.where(mask,z,-np.inf),axis=1)
            p,q=best
            assert mask[p] and mask[q]
            # Same scores evaluated on a two-action menu consisting of the two witnesses.
            ma=z[0,l]-z[0,r]
            mb=z[1,l]-z[1,r]
            match=(int(v[0,p])+int(v[1,q]))/2
            swap=(int(v[1,p])+int(v[0,q]))/2
            rows.append(dict(**meta,model=k,seed=seed,chosen_a=decode(pairs,p),chosen_b=decode(pairs,q),
                changed=int(p!=q),hit_a=int(v[0,p]),hit_b=int(v[1,q]),both=int(v[0,p] and v[1,q]),
                matched=match,swapped=swap,delta=match-swap,
                shortfall=float(np.maximum(0,(g-y[best]).max(1)).mean()),
                witness_both=int(ma>0 and mb<0),margin_a=float(ma),margin_b=float(mb)))
        for task in tasks:
            g=task[1]
            metrics('oracle',0,task,np.array([(y-a).min(1) for a in g]))
            assert rows[-1]['both']==1
            metrics('score',0,task,np.stack([x[0,:,3].numpy()]*2))
        for (k,seed),model in models.items():
            def score(g):
                return model(x,torch.as_tensor(g,dtype=torch.float32)[None])[0].numpy()
            original=y[d]-.5
            z0=score(original)
            old=(z0-original).min(1) if k=='critic' else z0
            assert tuple(pairs[np.where(ban,old,-np.inf).argmax()])==previous[k,seed,graph,day],(k,seed,graph,day)
            checked+=1
            for task in tasks:
                g=task[1]
                if k=='critic':
                    z=np.array([(z0-a).min(1) for a in g])
                elif k in ('BC','multi'):
                    z=np.stack([z0,z0])
                else:
                    z=np.stack([score(a) for a in g])
                metrics(k,seed,task,z)
        if len(seen)%10==0:print('states',len(seen),'predictions',len(rows),flush=True)
    assert len(seen)==99 and len(queries)==594 and checked==2376
    assert all(not r['changed'] and not r['both'] for r in rows if r['model'] in ('multi','BC','score'))
    write('queries.csv',queries)
    write('predictions.csv',rows)
    print('Original test predictions verified:',checked)
    for mode in ['priority','anchor05','anchor10']:
        for mask in ['ban','full']:
            print(mode,mask)
            for k in ['oracle','shared','goal','separate','multi','critic']:
                sub=[r for r in rows if r['mode']==mode and r['mask']==mask and r['model']==k]
                print(k,len(sub),*[sum(r[name] for r in sub) for name in ['changed','both','witness_both','delta']])
    print('DONE')
if __name__=='__main__':run()
