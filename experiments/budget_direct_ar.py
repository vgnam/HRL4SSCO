"""Out-of-training-budget evaluation. Ground truth enumerated offline only."""
from eval_direct_ar import models
from train_direct_ar import out,base,np,torch,seeds,write,Graph,State,proto
from direct_intact37 import Direct,nodes
import itertools

def exact_sets(adj,st,sets):
    # All combinations for a *small* graph. Different implementation from State.effect.
    n=len(st)
    p=1./adj.sum(0).clip(min=1)
    w=1.+(adj.sum(1)>=2)
    def calc(chosen):
        free=(st==0)[None,:] & ~chosen
        miss=(1.-p)**((chosen | (st==1)).astype('float64') @ adj)
        q1=(1-miss)*free
        no=miss.copy()
        for u,v in zip(*np.nonzero(adj)):no[:,v]*=1.-q1[:,u]*p[v]
        q2=(1-no)*free
        a,b=q1+chosen,q2+chosen
        return np.column_stack((a.sum(1),b.sum(1),a@w,b@w))
    null=calc(np.zeros((1,n),bool))
    ans=[]
    for i in range(0,len(sets),4096):
        c=sets[i:i+4096]
        m=np.zeros((len(c),n),bool);m[np.arange(len(c))[:,None],c]=True
        ans.append(calc(m)-null)
    return np.vstack(ans)

@torch.inference_mode()
def run():
    nets=models()
    top={}
    for seed in seeds:
        model=Direct()
        model.load_state_dict(torch.load(out.parent/'intact37'/f'direct_{seed}.pt',map_location='cpu',weights_only=True))
        top[seed]=model.eval()
    rows=[];coverage=[]
    for i in range(60):
        n=32
        graph=638000+i
        rng=np.random.default_rng(graph)
        adj=rng.random((n,n)) < 2/(n-1);np.fill_diagonal(adj,False)
        gr=Graph.from_adj(adj)
        st=np.zeros(n,dtype=np.uint8)
        # One preceding day on half the graphs.
        if i%2:
            j=int(adj.sum(1).argmax());st[j]=2
            st[(rng.random(n)<gr.p)&adj[j]]=1
        ctx=State(gr,st)
        eligible=np.flatnonzero(st==0)
        x=torch.from_numpy(nodes(adj,st))
        for k in (3,4):
            blocked=eligible[np.argsort(-x[eligible,3].numpy(),kind='stable')[:k]]
            ids=np.setdiff1d(eligible,blocked)
            sets=np.array(list(itertools.combinations(ids,k)))
            y=exact_sets(adj,st,sets)
            for j in (0,len(sets)//2,-1):
                assert np.allclose(ctx.effect(sets[j]),y[j],atol=1e-8,rtol=0)
            for mode,order in [('priority',[0,1,2,3]),('cross',[2,3,0,1])]:
                _,gs,v,l,r,_=next(proto.build_queries(y[:,order],np.ones(len(sets),bool)))
                gs=gs[:,np.argsort(order)]
                ok=not (v[0]&v[1]).any()
                coverage.append(dict(graph=graph,k=k,mode=mode,eligible=int(ok),count=len(sets)))
                if not ok:continue
                assert (y[l]>=gs[0]-1e-9).all() and (y[r]>=gs[1]-1e-9).all()
                for kind in ['ar','static','rule','direct','no_residual','nolocal']:
                    for seed in (seeds if kind!='rule' else (0,)):
                        chosen=[]
                        for g in gs:
                            if kind=='direct':
                                model=top[seed]
                                vec=model.head.project((torch.tensor(g,dtype=torch.float32)/10-model.head.mu)/model.head.sd)
                                scores=(model.trunk.node(x[ids])*vec).sum(1).numpy()
                                c=tuple(ids[np.argsort(-scores,kind='stable')[:k]])
                            else:
                                net=nets['nolocal' if kind=='nolocal' else 'ar'][seed or 41]
                                c=net.select(gr,st,g,k,blocked,mode='ar' if kind=='nolocal' else kind)
                            assert len(set(c))==k and set(c)<=set(ids)
                            chosen.append(c)
                        gap=(gs-np.stack([ctx.effect(c) for c in chosen])).max(1)
                        rows.append(dict(graph=graph,k=k,mode=mode,model=kind,seed=seed,
                                         both=int((gap<=1e-9).all()),shortfall=np.maximum(gap,0).mean(),
                                         a='-'.join(map(str,chosen[0])),b='-'.join(map(str,chosen[1]))))
        if (i+1)%15==0:print('graphs',i+1,flush=True)
    write('larger_coverage.csv',coverage);write('larger.csv',rows)
    for k in (3,4):
        for mode in ['priority','cross']:
            for kind in ['ar','static','rule','direct','no_residual','nolocal']:
                sub=[r for r in rows if (r['k'],r['mode'],r['model'])==(k,mode,kind)]
                print(k,mode,kind,len(sub),sum(r['both'] for r in sub),round(np.mean([r['shortfall'] for r in sub]),4))
    print('DONE')
if __name__=='__main__':run()
