"""Exploratory two-seed inverse-learning benchmark on the supplied AIM archive."""
import os, sys, io, zipfile, json, csv
from pathlib import Path
os.environ['OMP_NUM_THREADS']=os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1)
out=Path(__file__).parent/'runs'/'inverse'
out.mkdir(parents=True,exist_ok=True)
extra='--extra' in sys.argv
args=[arg for arg in sys.argv[1:] if arg!='--extra']
archive=Path(args[0]) if args else Path.home()/'Downloads'/'INTACT_SSCO_Novelty.zip'
with zipfile.ZipFile(archive) as z:
    raw=z.read('INTACT_SSCO_Novelty/data.npz')
    source=z.read('INTACT_SSCO_Novelty/screen.csv').decode()
with np.load(io.BytesIO(raw),allow_pickle=False) as f:
    ids,src,dst,ns,part,X,actions=(f[k] for k in ['ids','src','dst','nedges','split','state','actions'])
lookup={(int(r['graph']),int(r['day']),float(r['eps'])):int(r['valid_disjoint'])
        for r in csv.DictReader(io.StringIO(source)) if r['k']=='2' and r['obj']=='both'}
def exact(adj,st,pairs):
    # Add one null action to compute the frontier-only reference.
    free=st==0
    u=np.flatnonzero(free)
    p=1/np.maximum(1,adj.sum(0))
    w=1.+(adj.sum(1)>=2)
    miss0=(1-p)**adj[st==1].sum(0)
    first=np.zeros((len(st),len(pairs)+1))
    result=np.zeros((len(pairs)+1,4))
    left,right=pairs.T
    for v in u:
        q=first[v]
        q[:-1]=1-miss0[v]*(1-p[v])**(adj[left,v].astype(int)+adj[right,v])
        q[-1]=1-miss0[v]
        direct=(left==v)|(right==v)
        q[:-1][direct]=1.
        result[:,0]+=q
        result[:,2]+=w[v]*q
        q[:-1][direct]=0.
    for v in u:
        miss=1.-first[v]
        for parent in u[adj[u,v]]:
            miss*=1-first[parent]*p[v]
        miss[:-1][(left==v)|(right==v)]=0.
        result[:,1]+=1-miss
        result[:,3]+=w[v]*(1-miss)
    return result[:-1]-result[-1]

def features(adj,st,pairs):
    # Symmetric pair features, independent of the reference action and future outcomes.
    deg=adj.sum(1)
    w=1.+(deg>=2)
    p=1./adj.sum(0).clip(min=1)
    stay=(1-p)**adj[st==1].sum(0)
    edges=adj*(p*(st==0)*stay)
    score=edges.sum(1)
    node=np.column_stack([deg/4,w,stay,score,edges@w,edges@score,edges@(edges@w),
                          (adj@(st==0).astype(float))/4])
    a,b=pairs.T
    common=(edges@edges.T)[a,b]
    direct=edges[a,b]+edges[b,a]
    x=np.column_stack([node[a]+node[b],np.abs(node[a]-node[b]),common,direct])
    return x.astype('float32')

def samples():
    gen=np.random.default_rng(872)
    train,test=[],[]
    for j in np.flatnonzero(part=='teacher'):
        adj=np.zeros((200,200),bool)
        adj[src[j,:ns[j]],dst[j,:ns[j]]]=True
        for t in range(9):
            A=np.flatnonzero(actions[j,t])
            if len(A)!=2:continue
            graph=int(ids[j])
            st=X[j,t]
            u=np.flatnonzero(st==0)
            pairs=u[np.array(np.triu_indices(len(u),1)).T]
            d=np.flatnonzero((pairs==A).all(1)).item()
            ok=~np.isin(pairs,A).any(1)
            y=exact(adj,st,pairs)
            losses=(y[d]-y).max(1)
            for eps in (.5,1.):
                assert ((losses<=eps+1e-9)&ok).sum()==lookup[graph,t+1,eps]
            if graph%3==0:
                test.append((graph,t+1,pairs,d,ok,features(adj,st,pairs),y))
            else:
                # Common training pool: teacher, 127 strongest alternatives by margins, 384 random negatives.
                other=np.flatnonzero(np.arange(len(pairs))!=d)
                rank=other[np.argsort(losses[other])]
                idx=np.r_[d,rank[:127],gen.choice(rank[127:],384,replace=False)]
                nxt=X[j,t+1,pairs[idx]]
                raw_transition=np.stack([(nxt==code).sum(1) for code in [1,2]],axis=1)
                assert (raw_transition[:,1]==2).sum()==1 and raw_transition[0,1]==2
                train.append((features(adj,st,pairs[idx]),y[idx].astype('float32'),ok[idx],raw_transition.astype('float32')))
            if (len(train)+len(test))%40==0:print('screen validated',len(train)+len(test),flush=True)
    assert len(train)+len(test)==280
    return train,test

def mlp(dim,last):
    return nn.Sequential(nn.Linear(dim,32),nn.SiLU(),nn.Linear(32,last))
class Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.trunk=mlp(18,24)
        self.head=mlp(28,4 if kind=='critic' else 1)
        if kind=='separate':self.local=mlp(28,1)
        if kind=='transition':self.delta=nn.Linear(2,4,bias=False)
    def forward(self,x,g,local=False,transition=None):
        h=self.trunk(x)
        if self.kind in ('BC','multi','critic'):g=torch.zeros_like(g)
        head=self.local if local and self.kind=='separate' else self.head
        intent=g[:,None,:].expand(-1,x.shape[1],-1)/10
        if transition is not None: intent=self.delta(transition)
        return head(torch.cat([h,intent],2)).squeeze(-1)

def family_loss(logits,valid,mask):
    good=valid & mask
    use=good.any(1)
    if not use.any():return logits.sum()*0
    def norm(m):return logits[use].masked_fill(~m[use],-torch.inf).logsumexp(1)
    return (norm(mask)-norm(good)).mean()

def fit(kind,seed,train):
    torch.manual_seed(seed)
    x,y,mask,trans=[torch.from_numpy(np.stack(a)) for a in zip(*train)]
    model=Net(kind)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for epoch in range(20):
        for idx in torch.randperm(len(x)).split(16):
            a,b,m=x[idx],y[idx],mask[idx]
            g=b[:,0]-(.5 if epoch%2==0 else 1.)
            z=model(a,g)
            if kind=='critic':
                loss=nn.functional.smooth_l1_loss(z,b)
            elif kind in ('BC','transition','repair'):
                loss=-z.log_softmax(1)[:,0].mean()
                if kind=='transition':
                    inv=model(a,g,transition=trans[idx])
                    loss=loss-.5*inv.log_softmax(1)[:,0].mean()
                if kind=='repair':
                    gap=(g[:,None,:]-b).amax(2).masked_fill(~m,torch.inf)
                    # Same mask supervision as goal, retain one best admissible label only.
                    single=torch.zeros_like(m).scatter_(1,gap.argmin(1,keepdim=True),True)
                    loss=loss+.5*family_loss(z,single & (gap<=1e-5),m)
            else:
                valid=(b>=g[:,None,:]-1e-5).all(2)
                loss=family_loss(z,valid,torch.ones_like(m))+.5*family_loss(z,valid,m)
                if kind in ('shared','separate'):
                    # Local supervision from an alternative action effect, no future state IDs.
                    r=torch.randint(1,128,(len(idx),))
                    local=b[torch.arange(len(idx)),r]
                    pos=(b>=local[:,None,:]-1e-5).all(2)
                    loss=loss+.5*family_loss(model(a,local,True),pos,torch.ones_like(m))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()

@torch.no_grad()
def evaluate(model,kind,seed,test):
    rows=[]
    for graph,day,pairs,d,ok,x,y in test:
        for eps in (.5,1.):
            g=y[d]-eps
            loss=(g-y).max(1)
            if kind=='oracle':z=-loss
            elif kind=='score':z=x[:,3]
            else:
                z=model(torch.from_numpy(x)[None],torch.tensor(g,dtype=torch.float32)[None])[0].numpy()
                if kind=='critic':z=(z-g).min(1)
            for name,mask in [('full',np.ones_like(ok)),('ban',ok)]:
                best=np.argmax(np.where(mask,z,-np.inf))
                assert mask[best]
                rows.append(dict(graph=graph,day=day,model=kind,seed=seed,eps=eps,mask=name,
                    feasible=int(loss[mask].min()<=1e-9),success=int(loss[best]<=1e-9),
                    shortfall=max(0.,loss[best]),excess=max(0.,loss[best]-max(0.,loss[mask].min())),
                    a=int(pairs[best,0]),b=int(pairs[best,1])))
    return rows

if __name__ == '__main__':
    train,test=samples()
    print('train / test states:',len(train),len(test),'test graphs',len(set(s[0] for s in test)),flush=True)
    rows=[]
    for kind in (['repair','transition'] if extra else ['oracle','score','BC','multi','goal','critic','separate','shared']):
        for seed in ([0] if kind in ['oracle','score'] else [41,42,43]):
            model=fit(kind,seed,train) if seed else None
            if model is not None: torch.save(model.state_dict(),out/f'{kind}_{seed}.pt')
            values=evaluate(model,kind,seed,test)
            rows.extend(values)
            subset=[r for r in values if r['mask']=='ban' and r['eps']==.5]
            print(kind,seed,'success / feasible',sum(r['success'] for r in subset),sum(r['feasible'] for r in subset),
                  'mean shortfall',round(np.mean([r['shortfall'] for r in subset]),4),flush=True)
        with (out/('extra.csv' if extra else 'predictions.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('DONE')
