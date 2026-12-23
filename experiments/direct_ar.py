"""Direct INTACT for AIM. Inference requires NumPy + PyTorch only, no user archive.

The input goal is the four expected incremental spreads relative to waiting:
unweighted day 1/2, weighted day 1/2. No more seeds on the second day.
"""
from pathlib import Path
import numpy as np
import torch
from torch import nn

class Graph:
    """Convert a dense directed adjacency once, or supply an edge list directly."""
    def __init__(self,n,src,dst):
        self.n=n
        self.src=np.asarray(src,dtype=np.int64)
        self.dst=np.asarray(dst,dtype=np.int64)
        u,v=self.src,self.dst
        if n<1 or u.ndim!=1 or u.shape!=v.shape or ((u<0)|(u>=n)|(v<0)|(v>=n)|(u==v)).any():
            raise ValueError('Need a directed graph without loops, nodes 0..n-1')
        if np.unique(u*n+v).size!=len(u):raise ValueError('Duplicate edge')
        self.p=1./np.bincount(v,minlength=n).clip(min=1)
        self.w=np.stack([np.ones(n),1.+(np.bincount(u,minlength=n)>=2)],1)
    @classmethod
    def from_adj(cls,adj):
        a=np.asarray(adj)
        if a.ndim!=2 or a.shape[0]!=a.shape[1]:raise ValueError('Need square adjacency')
        return cls(len(a),*np.nonzero(a))
    def back(self,x):
        return np.stack([np.bincount(self.src,weights=col[self.dst],minlength=self.n)
                         for col in x.T],1)

class State:
    def __init__(self,graph,state):
        self.graph=graph
        st=np.asarray(state)
        if st.shape!=(graph.n,) or not np.isin(st,[0,1,2]).all():
            raise ValueError('Expected n node codes 0,1,2')
        self.free=st==0
        self.active=st==1
        self.base=self._spread(())[0]
    def _spread(self,prefix):
        """Exact expected spread of one *already committed* prefix, O(n+m)."""
        gr=self.graph
        u,v,p=gr.src,gr.dst,gr.p
        active=self.active.copy()
        free=self.free.copy()
        if len(prefix):
            ids=list(prefix)
            active[ids]=True
            free[ids]=False
        count=np.bincount(v[active[u]],minlength=gr.n)
        m1=(1.-p)**count
        q1=free*(1.-m1)
        m2=m1.copy()
        np.multiply.at(m2,v,1.-p[v]*q1[u])
        one=(self.free-free*m1)@gr.w
        two=(self.free-free*m2)@gr.w
        return np.stack((one,two),axis=1).reshape(-1),free,m1,m2,q1
    def effect(self,prefix):
        return self._spread(prefix)[0]-self.base
    def context(self,prefix):
        """Cheap simultaneous proxy features, not exact action lookahead.
        Day 1 is exact. Day 2 uses an additive two-hop approximation and can
        overcount overlapping paths or miss interactions with existing spread.
        """
        gr=self.graph
        y,free,m1,m2,q1=self._spread(prefix)
        z1=m1*free
        z2=m2*free
        b1=gr.back((gr.p*z1)[:,None]*gr.w)
        b2=gr.back((gr.p*z2)[:,None]*gr.w)
        one=z1[:,None]*gr.w+b1
        two=z2[:,None]*gr.w+(1-q1)[:,None]*b2+gr.back((gr.p*z1)[:,None]*b2)
        features=np.stack((one,two),axis=2).reshape(gr.n,4)
        return y-self.base,features

def inputs(feat,remaining,allowed,r):
    best=feat[allowed]
    upper=np.partition(best,len(best)-r,axis=0)[-r:].sum(0)
    deficit=best.max(0)-feat
    slack=upper-remaining
    return deficit.astype('float32'),slack.astype('float32')

class DirectAR(nn.Module):
    """One shared inverse score across objectives, masks and prefix lengths."""
    def __init__(self):
        super().__init__()
        self.gate=nn.Sequential(nn.Linear(4,24),nn.SiLU(),nn.Linear(24,1),nn.Softplus())
    def forward(self,d,s):
        # d: [batch,nodes,4]; s: [batch,4]. No per-objective ID or future label.
        slack=s[:,None].expand_as(d)
        cost=torch.stack([d,slack,torch.relu(d-slack),slack.amin(-1,keepdim=True).expand_as(d)],-1)
        weights=self.gate(cost).squeeze(-1)
        return -(weights*d).sum(-1)
    @classmethod
    def load(cls,path=None):
        if path is None:path=Path(__file__).parent/'runs'/'direct_ar'/'ar_41.pt'
        model=cls()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        return model.eval()
    @torch.inference_mode()
    def select(self,graph,state,goal,budget=2,forbidden=(),*,trace=False,mode='ar'):
        """Return nodes in selection order. Forbidden nodes still transmit.
        Use graph=Graph.from_adj(adj) once per graph for repeated decisions.
        """
        if not isinstance(graph,Graph):graph=Graph.from_adj(graph)
        if mode not in ('ar','static','no_overlap','no_residual','rule'):
            raise ValueError('Unknown ablation')
        if not isinstance(budget,(int,np.integer)) or budget<0:raise ValueError('Invalid budget')
        goal=np.asarray(goal,dtype=float)
        if goal.shape!=(4,) or not np.isfinite(goal).all():raise ValueError('Expected 4 finite thresholds')
        ctx=State(graph,state)
        allowed=ctx.free.copy()
        blocked=list(forbidden)
        if any(not isinstance(i,(int,np.integer)) or i<0 or i>=graph.n for i in blocked):
            raise ValueError('Invalid forbidden node')
        allowed[blocked]=False
        if allowed.sum()<budget:raise ValueError('Insufficient available nodes')
        chosen=[];log=[]
        if not budget:return ((),log) if trace else ()
        initial=ctx.context(())
        for k in range(budget):
            effect,feat=initial if k==0 else ctx.context(chosen)
            if mode=='no_overlap':feat=initial[1]
            remaining=goal-effect if mode!='no_residual' else goal*(budget-k)/budget
            d,s=inputs(feat,remaining,allowed,budget-k)
            if mode=='rule':
                scores=(s[None]-d).min(1)
            else:
                scores=self(torch.from_numpy(d)[None],torch.from_numpy(s)[None])[0].numpy()
            scores[~allowed]=-np.inf
            if mode=='static':
                for _ in range(budget):
                    node=int(scores.argmax());chosen.append(node);scores[node]=-np.inf
                if trace:log.append(dict(chosen=list(chosen),remaining=goal.tolist()))
                break
            node=int(scores.argmax())
            chosen.append(node);allowed[node]=False
            if trace:
                log.append(dict(node=node,remaining_before=remaining.tolist(),effect_after=ctx.effect(chosen).tolist()))
        return (tuple(chosen),log) if trace else tuple(chosen)
