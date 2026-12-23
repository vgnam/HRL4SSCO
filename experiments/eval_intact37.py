"""Compare goal-conditioning mechanisms. No test feedback into optimization."""
from train_intact37 import out,save,exp,base,Inverse,kinds,ablations,seeds,np,torch
from eval_contrast37 import make_tests,read,k37
from section37 import build_queries,decode
import json
models=('contrast','critic_pool')+kinds+ablations

def load_model(kind,seed):
    old=kind in ('contrast','critic_pool')
    model=base.Net('critic' if kind=='critic_pool' else 'shared') if old else Inverse(kind)
    ckpt=(exp.out if old else out)/f'{kind}_{seed}.pt'
    model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True))
    return model.eval()

def priority_tasks(y,ban,include_main=False):
    # Transfer: swap which horizon gets the weighted objective.
    for label,order in [('priority',[0,1,2,3]),('cross',[2,3,0,1])]:
        if label=='priority' and not include_main:continue
        _,g,v,l,r,_=next(build_queries(y[:,order],ban))
        g=g[:,np.argsort(order)]
        assert np.array_equal(v,np.array([ban & (y>=a-1e-9).all(1) for a in g]))
        if not (v[0]&v[1]).any():yield ('ban',label,g,v,l,r,ban)

def new_states(observe=None):
    # 100 fresh ER graphs, one snapshot each, day 1..5. Score-based history, no teacher.
    for i in range(100):
        seed=417300+i
        rng=np.random.default_rng(seed)
        adj=rng.random((200,200))<.01;np.fill_diagonal(adj,False)
        p=1./adj.sum(0).clip(min=1)
        st=np.zeros(200,dtype='uint8')
        for t in range(i%5+1):
            rank=np.where(st==0,adj@(p*(st==0)),-np.inf)
            top=np.argsort(-rank,kind='stable')[:2]
            if t<i%5:
                st[top[0]]=1
                q=1-(1-p)**adj[st==1].sum(0)
                st[st==1]=2
                st[(st==0)&(rng.random(200)<q)]=1
        u=np.flatnonzero(st==0)
        pairs=u[np.array(np.triu_indices(len(u),1)).T]
        ban=~np.isin(pairs,top).any(1)
        if observe is not None:observe(seed,t+1,adj,st,top)
        y=base.exact(adj,st,pairs)
        tasks=list(priority_tasks(y,ban,True))
        yield (seed,t+1),pairs,None,ban,y,torch.from_numpy(base.features(adj,st,pairs))[None],tasks

def scorer(kind,model,x):
    h=model.trunk(x)
    def direct(goal):
        z=torch.as_tensor(goal,dtype=torch.float32)[None,None,:].expand(1,x.shape[1],4)/10
        return model.head(torch.cat([h,z],2))[0].squeeze(-1).numpy()
    if kind=='critic_pool':
        pred=direct(np.zeros(4))
        return lambda g:(pred-g).min(1)
    return direct

@torch.inference_mode()
def evaluate(controls=False):
    # Check exact states and previous logits' choices against the previous CSVs.
    old={k37(r):r for r in read(exp.out/'predictions.csv') if r['model'] in ('critic_pool','contrast')}
    from train_intact37 import film_controls
    selected=film_controls if controls else models
    prefix='film_controls_' if controls else ''
    store={(kind,seed):load_model(kind,seed) for kind in selected for seed in seeds}
    rows=[];ret=[];qs=[];checked=0
    for group,samples in [('pilot',make_tests()),('fresh',new_states())]:
        start=len(rows)
        for n,((graph,day),pairs,d,ban,y,x,tasks) in enumerate(samples,1):
            if group=='pilot':tasks.extend(priority_tasks(y,ban))
            for name,mode,g,v,l,r,m in tasks:
                assert v[0,l] and v[1,r] and not np.any(v[0]&v[1])
                qs.append(dict(group=group,graph=graph,day=day,mask=name,mode=mode,
                    g_a=json.dumps(g[0].tolist()),g_b=json.dumps(g[1].tolist()),
                    anchor_a=decode(pairs,l),anchor_b=decode(pairs,r),candidates=int(m.sum()),
                    n_a=int(v[0].sum()),n_b=int(v[1].sum())))
            for (kind,seed),model in store.items():
                score=scorer(kind,model,x)
                for name,mode,g,v,l,r,mask in tasks:
                    z=np.stack([score(a) for a in g])
                    assert np.isfinite(z).all()
                    best=np.where(mask,z,-np.inf).argmax(1)
                    p,q=best
                    assert mask[p] and mask[q]
                    ma=z[0,l]-z[0,r];mb=z[1,l]-z[1,r]
                    match=(int(v[0,p])+int(v[1,q]))/2
                    swap=(int(v[1,p])+int(v[0,q]))/2
                    row=dict(group=group,graph=graph,day=day,mask=name,mode=mode,model=kind,seed=seed,
                        chosen_a=decode(pairs,p),chosen_b=decode(pairs,q),changed=int(p!=q),
                        hit_a=int(v[0,p]),hit_b=int(v[1,q]),both=int(v[0,p] and v[1,q]),
                        matched=match,swapped=swap,delta=match-swap,
                        shortfall=float(np.maximum(0,(g-y[best]).max(1)).mean()),
                        witness_both=int(ma>0 and mb<0),margin_a=float(ma),margin_b=float(mb))
                    if group=='pilot' and mode!='cross' and kind in ('critic_pool','contrast'):
                        ref=old[k37(row)]
                        assert all(str(row[k])==ref[k] for k in ['chosen_a','chosen_b','both','witness_both'])
                        checked+=1
                    rows.append(row)
                if group=='pilot':
                    for eps in (.5,1.):
                        g=y[d]-eps;gap=(g-y).max(1);z=score(g)
                        for name,m in [('ban',ban),('full',np.ones_like(ban))]:
                            chosen=np.where(m,z,-np.inf).argmax()
                            ret.append(dict(graph=graph,day=day,model=kind,seed=seed,mask=name,eps=eps,
                                success=int(gap[chosen]<=1e-9),shortfall=max(0.,gap[chosen])))
            if n%10==0: print(group,n,flush=True)
        assert n==(99 if group=='pilot' else 100)
        if group=='pilot' and not controls:assert checked==len(old)==2148
        save(prefix+'predictions.csv',rows);save(prefix+'retention.csv',ret);save(prefix+'queries.csv',qs)
        for mode in ('priority','cross'):
            for kind in selected:
                sub=[r for r in rows[start:] if r['mode']==mode and r['mask']=='ban' and r['model']==kind]
                print(group,mode,kind,len(sub),*[sum(r[k] for r in sub) for k in ['changed','both','witness_both']],flush=True)
    if controls:
        assert (out/(prefix+'queries.csv')).read_bytes()==(out/'queries.csv').read_bytes()
        print('Verified identical pilot and fresh queries. DONE',flush=True)
    else:print('Verified',checked,'previous paired decisions. DONE',flush=True)

if __name__=='__main__':evaluate()
