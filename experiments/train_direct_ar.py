"""Train the prefix decoder on the original 115 graphs. No cross queries in training."""
import csv,time
import section37 as proto
from section37 import base,torch,np
from direct_ar import Graph,State,DirectAR,inputs
from pathlib import Path
out=Path(__file__).parent/'runs'/'direct_ar'
out.mkdir(exist_ok=True,parents=True)
seeds=(41,42,43)
def write(name,rows):
    with (out/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(path):
    with path.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))

def build():
    data=[];audit=[]
    ref=read(out.parent/'contrast37'/'train_queries.csv')
    for j in np.flatnonzero((base.part=='teacher') & (base.ids%3!=0)):
        graph=int(base.ids[j])
        adj=np.zeros((200,200),bool)
        adj[base.src[j,:base.ns[j]],base.dst[j,:base.ns[j]]]=True
        gr=Graph.from_adj(adj)
        for t in range(9):
            A=np.flatnonzero(base.actions[j,t])
            if len(A)!=2:continue
            st=base.X[j,t]
            ctx=State(gr,st)
            u=np.flatnonzero(ctx.free)
            pairs=u[np.array(np.triu_indices(len(u),1)).T]
            y=base.exact(adj,st,pairs)
            d=np.flatnonzero((pairs==A).all(1)).item()
            # Independent consistency check for the deployed prefix model.
            for ix in [0,d,len(y)//2,-1]:
                assert np.allclose(ctx.effect(pairs[ix]),y[ix],rtol=0,atol=1.e-9)
            cached={():ctx.context(())}
            def add(goal,valid,anchor,permit,is_local):
                assert valid[anchor]
                for prefix in [(),(pairs[anchor,0],),(pairs[anchor,1],)]:
                    if prefix not in cached:cached[prefix]=ctx.context(prefix)
                    effect,feat=cached[prefix]
                    available=permit.copy()
                    good=pairs[valid]
                    if prefix:
                        good=good[(good==prefix[0]).any(1)]
                        available[prefix[0]]=False
                    valid_nodes=np.zeros(gr.n,bool)
                    valid_nodes[good.ravel()]=True
                    valid_nodes &= available
                    anchor_nodes=np.zeros(gr.n,bool)
                    anchor_nodes[pairs[anchor]]=True
                    anchor_nodes &= available
                    assert valid_nodes.any() and (anchor_nodes<=valid_nodes).all()
                    dist,slack=inputs(feat,goal-effect,available,2-len(prefix))
                    data.append((dist,slack,available,valid_nodes,anchor_nodes,is_local))
            for name in ('ban','full'):
                allowed=ctx.free.copy()
                if name=='ban':allowed[A]=False
                mask=allowed[pairs].all(1)
                _,goals,valid,l,r,_=next(proto.build_queries(y,mask))
                ok=not (valid[0]&valid[1]).any()
                item=ref[len(audit)]
                assert (graph,t+1,name,int(ok))==(int(item['graph']),int(item['day']),item['mask'],int(item['eligible']))
                audit.append(dict(graph=graph,day=t+1,mask=name,eligible=int(ok)))
                if ok:
                    for g,v,i in zip(goals,valid,(l,r)):add(g,v,i,allowed,False)
            # Additional local supervision: request a known action effect, including
            # alternatives, without specifying which of its satisfying sets to choose.
            rank=np.argsort((y[d]-y).max(1))
            for i in (d,rank[8]):
                add(y[i],(y>=y[i]-1e-9).all(1),i,ctx.free,True)
    assert len(audit)==362 and len({a['graph'] for a in audit})==115
    write('training_masks.csv',audit)
    tensors=[torch.from_numpy(np.stack(x)) for x in zip(*data)]
    print('Training contexts',len(data),'local',int(tensors[-1].sum()),flush=True)
    return tensors

def fit(data,kind,seed):
    torch.manual_seed(seed)
    net=DirectAR()
    opt=torch.optim.AdamW(net.parameters(),lr=.006)
    logs=[]
    for epoch in range(20):
        stats=[]
        for idx in torch.randperm(len(data[0])).split(64):
            d,s,allowed,good,anchor,local=[x[idx] for x in data]
            z=net(d,s)
            def mass(mask):return z.masked_fill(~mask,-torch.inf).logsumexp(1)
            # A soft preference for a witnessed prefix while rewarding all valid completions.
            loss=mass(allowed)-.8*mass(good)-.2*mass(anchor)
            weight=torch.where(local,.5 if kind=='ar' else 0.,1.)
            loss=(loss*weight).sum()/weight.sum().clamp_min(1.)
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();opt.step()
            stats.append(loss.item())
        logs.append(dict(kind=kind,seed=seed,epoch=epoch+1,loss=np.mean(stats)))
    print('Trained',logs[-1],flush=True)
    torch.save(net.state_dict(),out/f'{kind}_{seed}.pt')
    return logs
if __name__=='__main__':
    start=time.time()
    data=build()
    logs=[]
    for kind in ['ar','nolocal']:
        for seed in seeds:
            logs.extend(fit(data,kind,seed));write('losses.csv',logs)
            print('elapsed',round(time.time()-start,2),flush=True)
    print('DONE')
