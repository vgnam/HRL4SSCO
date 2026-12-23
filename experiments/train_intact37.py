"""Goal/action interactions for the section 3.7 shared inverse decoder."""
import time
import train_contrast37 as exp
from train_contrast37 import torch, np, base, seeds
from torch import nn
out=exp.out.parent/'intact37'
out.mkdir(exist_ok=True,parents=True)
kinds=('bilinear','film','concat_z','bilinear_z','film_z')
ablations=('bilinear_nolocal','bilinear_separate','bilinear_nomargin')
film_controls=('film_nolocal_z','film_separate_z')

def save(name,rows):
    exp.save(name,rows,out)

class Interaction(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind.split('_')[0]
        self.register_buffer('mu',torch.zeros(4))
        self.register_buffer('sd',torch.ones(4))
        if self.kind=='bilinear':
            self.project=nn.Linear(4,24)
        if self.kind=='film':
            self.modulate=nn.Linear(4,48)
            self.readout=base.mlp(24,1)
        if self.kind=='concat':
            self.readout=base.mlp(28,1)

    def forward(self,input):
        h=input[...,:24]
        # One goal per state, broadcast to its candidates.
        g=(input[:,:1,24:]-self.mu)/self.sd
        if self.kind=='bilinear':
            return (h*self.project(g)).sum(-1,keepdim=True)
        if self.kind=='film':
            a,b=self.modulate(g).chunk(2,dim=-1)
            return self.readout(h*(1+a)+b)
        return self.readout(torch.cat([h,g.expand(-1,h.shape[1],-1)],2))

class Inverse(base.Net):
    def __init__(self,kind):
        super().__init__('shared')
        # Preserve the pilot RNG stream for data order and local target sampling.
        with torch.random.fork_rng(devices=[]):
            if kind=='concat_z':
                orig=self.head
                self.head=Interaction(kind)
                self.head.readout=orig
            else:
                self.head=Interaction(kind)
                if 'separate' in kind:
                    self.kind='separate'
                    self.local=Interaction(kind)

def train(kind,seed,data):
    torch.manual_seed(seed)
    model=Inverse(kind)
    if kind.endswith('_z'):
        g=data[4][data[3]].reshape(-1,4)/10
        model.head.mu.copy_(g.mean(0))
        model.head.sd.copy_(g.std(0).clamp_min(.0001))
        if model.kind=='separate':
            model.local.mu.copy_(model.head.mu)
            model.local.sd.copy_(model.head.sd)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    log=[]
    for epoch in range(20):
        metrics=[]
        for idx in torch.randperm(len(data[0])).split(16):
            orig,paired,margin=exp.losses(model,data,idx,epoch,
                local_weight=0. if 'nolocal' in kind else .5)
            loss=orig+paired+(0. if kind=='bilinear_nomargin' else 1.)*margin
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();opt.step()
            metrics.append([float(x.detach()) for x in (orig,paired,margin,loss)])
        log.append(dict(model=kind,seed=seed,epoch=epoch+1,
            **dict(zip(('base','paired','hinge','objective'),np.mean(metrics,axis=0)))))
    return model.eval(),log

@torch.inference_mode()
def diagnostics(model,data,kind,seed):
    x,y,ban,eligible,goals,pos,witness,masks=data
    rows=[]
    for j,name in enumerate(('ban','full')):
        i=torch.where(eligible[:,j])[0]
        z=torch.stack([model(x[i],goals[i,j,k]) for k in (0,1)],1)
        best=z.masked_fill(~masks[i,j,None,:],-torch.inf).argmax(2)
        both=pos[i,j].gather(2,best[:,:,None]).squeeze(2).all(1)
        zw=z.gather(2,witness[i,j,None,:].expand(-1,2,-1))
        ma=zw[:,0,0]-zw[:,0,1];mb=zw[:,1,1]-zw[:,1,0]
        rows.append(dict(model=kind,seed=seed,mask=name,n=len(i),
            changed=int((best[:,0]!=best[:,1]).sum()),both=int(both.sum()),
            witness=int(((ma>0)&(mb>0)).sum()),margin1=int(((ma>=1)&(mb>=1)).sum()),
            hinge=float((torch.relu(1-ma)+torch.relu(1-mb)).mean())))
    return rows

def load_train(destination=out):
    data=exp.make_train(destination)
    assert (destination/'train_queries.csv').read_bytes()==(exp.out/'train_queries.csv').read_bytes()
    return data
if __name__=='__main__':
    start=time.time()
    data=load_train()
    logs=[];diag=[]
    for kind in kinds:
        for seed in seeds:
            model,history=train(kind,seed,data)
            logs.extend(history)
            diag.extend(diagnostics(model,data,kind,seed))
            save('losses.csv',logs);save('train_diagnostics.csv',diag)
            torch.save(model.state_dict(),out/f'{kind}_{seed}.pt')
            print('train',diag[-2],'elapsed',round(time.time()-start,1),flush=True)
    print('DONE')
