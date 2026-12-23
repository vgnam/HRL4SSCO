"""Larger budgets on the held-out 200-node teacher histories: separate from 3.7."""
from eval_direct_ar import models
from train_direct_ar import out,base,np,torch,seeds,write,Graph,State
from direct_intact37 import Direct,nodes

@torch.inference_mode()
def run():
    nets=models()
    top={}
    for seed in seeds:
        m=Direct();m.load_state_dict(torch.load(out.parent/'intact37'/f'direct_{seed}.pt',map_location='cpu',weights_only=True))
        top[seed]=m.eval()
    rows=[]
    for j in np.flatnonzero((base.part=='teacher') & (base.ids%3==0)):
        graph=int(base.ids[j])
        adj=np.zeros((200,200),bool)
        adj[base.src[j,:base.ns[j]],base.dst[j,:base.ns[j]]]=True
        gr=Graph.from_adj(adj)
        for t in range(9):
            A=np.flatnonzero(base.actions[j,t]);k=len(A)
            if k<3:continue
            st=base.X[j,t]
            ctx=State(gr,st)
            x=torch.from_numpy(nodes(adj,st))
            for eps in [.5,1.]:
                g=ctx.effect(A)-eps
                for mask in ['full','ban']:
                    blocked=[] if mask=='full' else A
                    free=ctx.free.copy();free[blocked]=False
                    ids=np.flatnonzero(free)
                    for kind in ['ar','direct','static','rule','nolocal','no_residual']:
                        for seed in (seeds if kind!='rule' else (0,)):
                            if kind=='direct':
                                model=top[seed]
                                vec=model.head.project((torch.tensor(g,dtype=torch.float32)/10-model.head.mu)/model.head.sd)
                                score=(model.trunk.node(x[ids])*vec).sum(1).numpy()
                                c=tuple(ids[np.argsort(-score,kind='stable')[:k]])
                            else:
                                net=nets['nolocal' if kind=='nolocal' else 'ar'][seed or 41]
                                c=net.select(gr,st,g,k,blocked,mode='ar' if kind=='nolocal' else kind)
                            assert len(set(c))==k and set(c)<=set(ids)
                            gap=float((g-ctx.effect(c)).max())
                            rows.append(dict(graph=graph,day=t+1,k=k,eps=eps,mask=mask,model=kind,seed=seed,
                                success=int(gap<=1.e-9),shortfall=max(0.,gap),chosen='-'.join(map(str,c))))
    write('teacher_large.csv',rows)
    for eps in (.5,1.):
        for mask in ('full','ban'):
            for kind in ('ar','direct','static','rule','nolocal','no_residual'):
                v=[r for r in rows if r['model']==kind and r['eps']==eps and r['mask']==mask]
                print(eps,mask,kind,len(v),sum(r['success'] for r in v),round(np.mean([r['shortfall'] for r in v]),4))
    print('DONE')
if __name__=='__main__':run()
