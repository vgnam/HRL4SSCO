"""Use the Direct.select deployment function, then check the two outputs against offline labels."""
from direct_intact37 import Direct,nodes,torch,np,out,base,seeds,save
from eval_intact37 import new_states,make_tests,priority_tasks,decode,read

@torch.inference_mode()
def run():
    inputs={}
    def record(id,day,adj,st,top):
        inputs[id,day]=(adj,st,top)
    for j in np.flatnonzero((base.part=='teacher') & (base.ids%3==0)):
        adj=np.zeros((200,200),bool)
        adj[base.src[j,:base.ns[j]],base.dst[j,:base.ns[j]]]=True
        for t in range(9):
            top=np.flatnonzero(base.actions[j,t])
            if len(top)==2:record(int(base.ids[j]),t+1,adj,base.X[j,t],top)
    models={}
    for seed in seeds:
        net=Direct()
        net.load_state_dict(torch.load(out/f'direct_{seed}.pt',weights_only=True,map_location='cpu'))
        models[seed]=net.eval()
    rows=[];ret=[]
    for group,samples in [('pilot',make_tests()),('fresh',new_states(record))]:
        for key,pairs,d,ban,y,x,tasks in samples:
            graph,day=key
            adj,st,blocked=inputs[key]
            if group=='pilot':tasks.extend(priority_tasks(y,ban))
            assert np.array_equal(~np.isin(pairs,blocked).any(1),ban)
            index=np.full((len(st),len(st)),-1,int)
            index[pairs[:,0],pairs[:,1]]=np.arange(len(pairs))
            for seed,net in models.items():
                h=net.trunk.node(torch.from_numpy(nodes(adj,st)))
                def select(g,name):
                    i,j=net.select(adj,st,g,blocked if name=='ban' else ())
                    best=index[i,j]
                    assert best>=0 and (name=='full' or ban[best])
                    return best
                def scores(g):
                    w=net.head.project((torch.tensor(g,dtype=torch.float32)/10-net.head.mu)/net.head.sd)
                    return (h*w).sum(1).numpy()
                for name,mode,g,v,l,r,mask in tasks:
                    best=np.array([select(a,name) for a in g])
                    p,q=best
                    # Offline check only: verify the pair optimum and score the two witnesses.
                    z=np.stack([scores(a)[pairs].sum(1) for a in g])
                    assert np.allclose(z[np.arange(2),best],z[:,mask].max(1),rtol=1e-5,atol=1e-4)
                    ma=z[0,l]-z[0,r];mb=z[1,l]-z[1,r]
                    match=(int(v[0,p])+int(v[1,q]))/2
                    swap=(int(v[1,p])+int(v[0,q]))/2
                    rows.append(dict(group=group,graph=graph,day=day,mask=name,mode=mode,model='direct',seed=seed,
                        chosen_a=decode(pairs,p),chosen_b=decode(pairs,q),changed=int(p!=q),
                        hit_a=int(v[0,p]),hit_b=int(v[1,q]),both=int(v[0,p] and v[1,q]),
                        matched=match,swapped=swap,delta=match-swap,
                        shortfall=float(np.maximum(0,(g-y[best]).max(1)).mean()),
                        witness_both=int(ma>0 and mb<0),margin_a=float(ma),margin_b=float(mb)))
                if group=='pilot':
                    for eps in (.5,1.):
                        g=y[d]-eps;gap=(g-y).max(1)
                        for name in ('ban','full'):
                            chosen=select(g,name)
                            ret.append(dict(graph=graph,day=day,model='direct',seed=seed,mask=name,eps=eps,
                                success=int(gap[chosen]<=1e-9),shortfall=max(0.,gap[chosen])))
        for mode in ('priority','cross'):
            sub=[r for r in rows if r['group']==group and r['mode']==mode and r['mask']=='ban']
            print(group,mode,len(sub),*[sum(r[k] for r in sub) for k in ['changed','both','witness_both']],flush=True)
    save('direct_predictions.csv',rows)
    save('direct_retention.csv',ret)
    print('DONE')
if __name__=='__main__':run()
