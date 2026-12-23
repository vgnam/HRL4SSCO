"""Does the final network reverse its preferences even on the training witnesses?"""
from train_contrast37 import torch,base,make_train,seeds,out,save

@torch.inference_mode()
def audit():
    data=make_train()
    rows=[]
    x,y,ban,eligible,goals,pos,witness,masks=data
    for kind in ('conflict','contrast','critic_pool'):
        critic=kind=='critic_pool'
        for seed in seeds:
            net=base.Net('critic' if critic else 'shared')
            net.load_state_dict(torch.load(out/f'{kind}_{seed}.pt',map_location='cpu',weights_only=True))
            net.eval()
            for j,name in enumerate(('ban','full')):
                i=torch.where(eligible[:,j])[0]
                g=goals[i,j]
                v=pos[i,j]
                keep=masks[i,j]
                w=witness[i,j]
                z=[]
                for k in range(2):
                    terms=net(x[i],g[:,k])
                    if critic:terms=(terms-g[:,k,None,:]).amin(2)
                    z.append(terms)
                z=torch.stack(z,1)
                best=z.masked_fill(~keep[:,None,:],-torch.inf).argmax(2)
                both=v.gather(2,best[:,:,None]).squeeze(2).all(1)
                zw=z.gather(2,w[:,None,:].expand(-1,2,-1))
                ma=zw[:,0,0]-zw[:,0,1];mb=zw[:,1,1]-zw[:,1,0]
                rows.append(dict(model=kind,seed=seed,mask=name,n=len(i),
                    changed=int((best[:,0]!=best[:,1]).sum()),both=int(both.sum()),
                    witness=int(((ma>0)&(mb>0)).sum()),
                    margin1=int(((ma>=1)&(mb>=1)).sum()),
                    hinge=float((torch.relu(1-ma)+torch.relu(1-mb)).mean())))
                print(rows[-1],flush=True)
    save('train_diagnostics.csv',rows)
if __name__=='__main__':audit()
