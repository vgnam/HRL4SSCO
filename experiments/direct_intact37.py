"""A shared, additive inverse decoder. Serving scores nodes, not candidate pairs."""
from train_intact37 import Interaction,exp,base,torch,np,seeds,nn,out,save,diagnostics
folder=out/'direct'
folder.mkdir(exist_ok=True,parents=True)

def nodes(adj,st):
    deg=adj.sum(1)
    w=1.+(deg>=2)
    p=1./adj.sum(0).clip(min=1)
    stay=(1-p)**adj[st==1].sum(0)
    edges=adj*(p*(st==0)*stay)
    score=edges.sum(1)
    return np.column_stack([deg/4,w,stay,score,edges@w,edges@score,edges@(edges@w),
                            (adj@(st==0).astype(float))/4]).astype('float32')

def pair_input(adj,st,pairs):
    return nodes(adj,st)[pairs].reshape(len(pairs),16)

class AdditiveEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.node=base.mlp(8,24)
    def forward(self,x):
        return self.node(x.reshape(*x.shape[:-1],2,8)).sum(-2)

class Direct(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk=AdditiveEncoder()
        self.head=Interaction('bilinear')
    def forward(self,x,g,local=False):
        h=self.trunk(x)
        return self.head(torch.cat((h,g[:,None,:].expand(-1,h.shape[1],4)/10),2)).squeeze(-1)
    @torch.inference_mode()
    def select(self,adj,st,goal,forbidden=()):
        """Single decision. No teacher, exact simulator, pair list or search."""
        feasible=(st==0).copy()
        feasible[list(forbidden)]=False
        allowed=np.flatnonzero(feasible)
        if len(allowed)<2:raise ValueError('Fewer than two available nodes')
        h=self.trunk.node(torch.from_numpy(nodes(adj,st)[allowed]))
        g=torch.as_tensor(goal,dtype=torch.float32)
        weights=self.head.project((g/10-self.head.mu)/self.head.sd)
        scores=(h*weights).sum(1)
        # Deterministic first occurrence on ties, two linear passes.
        first=int(scores.argmax())
        scores[first]=-torch.inf
        second=int(scores.argmax())
        return tuple(sorted((int(allowed[first]),int(allowed[second]))))

if __name__=='__main__':
    data=exp.make_train(folder,pair_input)
    assert (folder/'train_queries.csv').read_bytes()==(exp.out/'train_queries.csv').read_bytes()
    g=data[4][data[3]].reshape(-1,4)/10
    diag=[];hist=[]
    for seed in seeds:
        torch.manual_seed(seed)
        with torch.random.fork_rng(devices=[]):model=Direct()
        base.Net('shared') # reproduce the data order of the other fits
        model.head.mu.copy_(g.mean(0));model.head.sd.copy_(g.std(0).clamp_min(.0001))
        opt=torch.optim.AdamW(model.parameters(),lr=.003)
        for epoch in range(20):
            losses=[]
            for idx in torch.randperm(len(data[0])).split(16):
                terms=exp.losses(model,data,idx,epoch)
                loss=sum(terms)
                assert torch.isfinite(loss)
                opt.zero_grad();loss.backward();opt.step()
                losses.append(loss.item())
            hist.append(dict(seed=seed,epoch=epoch+1,loss=np.mean(losses)))
        diag.extend(diagnostics(model.eval(),data,'direct',seed))
        print(diag[-2],flush=True)
        save('direct_train.csv',diag);save('direct_loss.csv',hist)
        torch.save(model.state_dict(),out/f'direct_{seed}.pt')
    print('DONE')
