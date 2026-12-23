"""Train section 3.7 conflict and margin ablation. Contains no test-state evaluation."""
import csv, json, time
from pathlib import Path
import section37 as protocol
from section37 import base, torch, np
from run_inverse import family_loss
out=protocol.out.parent/'contrast37'
out.mkdir(exist_ok=True,parents=True)
seeds=(41,42,43)
def save(name,rs,destination=out):
    with (destination/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)

def make_train(destination=out,feature_fn=base.features):
    rng=np.random.default_rng(872)
    rows=[];audit=[]
    for j in np.flatnonzero((base.part=='teacher') & (base.ids%3!=0)):
        adj=np.zeros((200,200),bool)
        adj[base.src[j,:base.ns[j]],base.dst[j,:base.ns[j]]]=True
        for t in range(9):
            A=np.flatnonzero(base.actions[j,t])
            if len(A)!=2: continue
            graph=int(base.ids[j])
            st=base.X[j,t]
            u=np.flatnonzero(st==0)
            pairs=u[np.array(np.triu_indices(len(u),1)).T]
            d=np.flatnonzero((pairs==A).all(1)).item()
            ban=~np.isin(pairs,A).any(1)
            y=base.exact(adj,st,pairs)
            loss=(y[d]-y).max(1)
            other=np.flatnonzero(np.arange(len(pairs))!=d)
            rank=other[np.argsort(loss[other])]
            idx=np.r_[d,rank[:127],rng.choice(rank[127:],384,replace=False)]
            # Establish disjointness on the full action space, before subsampling.
            queries=[]; keep=[]
            for name,m in [('ban',ban),('full',np.ones_like(ban))]:
                mode,g,v,l,r,gap=next(protocol.build_queries(y,m))
                assert mode=='priority'
                eligible=not (v[0]&v[1]).any()
                if eligible:
                    keep.extend([l,r])
                    assert l!=r and v[0,l] and v[1,r] and not v[1,l] and not v[0,r]
                queries.append((eligible,g,v,l,r,m))
                audit.append(dict(graph=graph,day=t+1,mask=name,eligible=int(eligible),
                    left=protocol.decode(pairs,l),right=protocol.decode(pairs,r),
                    size_a=int(v[0].sum()),size_b=int(v[1].sum()),gap=gap))
            # Preserve all 128 strong/reference candidates. Swap in missing witnesses
            # at the tail of the random pool, identically for all three variants.
            cursor=511; added=0
            for anchor in dict.fromkeys(keep):
                if anchor in idx:continue
                while idx[cursor] in keep:cursor-=1
                assert cursor>=128
                idx[cursor]=anchor;added+=1;cursor-=1
            assert len(set(idx))==512 and idx[0]==d
            for a in audit[-2:]:a['pool_replacements']=added
            def pack(query):
                eligible,g,v,l,r,m=query
                w=[np.flatnonzero(idx==p).item() for p in (l,r)] if eligible else [0,0]
                return (eligible,g.astype('float32'),v[:,idx],w,m[idx])
            q=[pack(z) for z in queries]
            rows.append((feature_fn(adj,st,pairs[idx]),y[idx].astype('float32'),ban[idx],
                         *[np.stack(z) for z in zip(*q)]))
            if len(rows)%30==0:print('train label generation',len(rows),flush=True)
    assert len(rows)==181 and len({a['graph'] for a in audit})==115
    assert all(a['graph']%3!=0 for a in audit)
    save('train_queries.csv',audit, destination)
    print('train states',len(rows),'eligible ban/full',
        [sum(a['eligible'] for a in audit if a['mask']==m) for m in ('ban','full')],
        'pool replacements',sum(a['pool_replacements'] for a in audit[::2]),flush=True)
    return tuple(torch.from_numpy(np.stack(z)) for z in zip(*rows))

def losses(model,data,idx,epoch,local_weight=.5):
    a,b,m,eligible,goals,pos,witness,masks=[z[idx] for z in data]
    # Exact original shared loss, including one local effect sampled per state.
    g=b[:,0]-(.5 if epoch%2==0 else 1.)
    z=model(a,g)
    valid=(b>=g[:,None,:]-1e-5).all(2)
    full=torch.ones_like(m)
    orig=family_loss(z,valid,full)+.5*family_loss(z,valid,m)
    r=torch.randint(1,128,(len(idx),))
    local=b[torch.arange(len(idx)),r]
    if local_weight:
        orig=orig+local_weight*family_loss(model(a,local,local=True),(b>=local[:,None,:]-1e-5).all(2),full)
    i,j=torch.where(eligible)
    if len(i)==0:return orig,orig*0,orig*0
    # Each row is one eligible state/mask. Its two goals share features and mask.
    gc=goals[i,j].flatten(0,1)
    h=model.trunk(a)[i].repeat_interleave(2,0)
    zh=model.head(torch.cat([h,gc[:,None,:].expand(-1,h.shape[1],-1)/10],2)).squeeze(-1)
    families=pos[i,j].flatten(0,1)
    cmask=masks[i,j].repeat_interleave(2,0)
    assert (families & cmask).any(1).all()
    pairloss=family_loss(zh,families,cmask)
    z2=zh.reshape(-1,2,h.shape[1])
    w=witness[i,j]
    scores=z2.gather(2,w[:,None,:].expand(-1,2,-1))
    margin=(torch.relu(1.-scores[:,0,0]+scores[:,0,1])+
            torch.relu(1.-scores[:,1,1]+scores[:,1,0])).mean()
    return orig,pairloss,margin

def fit(kind,seed,data):
    torch.manual_seed(seed)
    model=base.Net('shared')
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    history=[]
    for epoch in range(20):
        metrics=[]
        for idx in torch.randperm(len(data[0])).split(16):
            orig,paired,margin=losses(model,data,idx,epoch)
            loss=orig+paired+(1. if kind=='contrast' else 0.)*margin
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();opt.step()
            metrics.append([float(x.detach()) for x in (orig,paired,margin,loss)])
        history.append(dict(model=kind,seed=seed,epoch=epoch+1,
            **dict(zip(('base','paired','hinge','objective'),np.mean(metrics,axis=0)))))
        if (epoch+1)%5==0: print(history[-1],flush=True)
    return model.eval(),history

if __name__=='__main__':
    start=time.time()
    data=make_train()
    logs=[]
    for seed in seeds:
        for kind in ('contrast','conflict','critic_pool'):
            if kind=='critic_pool':
                # Retrain the critic on the identical modified 512-pair training pools.
                items=[(x.numpy(),y.numpy(),m.numpy(),np.zeros(1,dtype='float32')) for x,y,m in zip(*data[:3])]
                model=base.fit('critic',seed,items)
            else:
                model,history=fit(kind,seed,data)
                logs.extend(history)
                save('losses.csv',logs)
            torch.save(model.state_dict(),out/f'{kind}_{seed}.pt')
            print('saved',kind,seed,round(time.time()-start,1),flush=True)
    print('DONE',flush=True)
