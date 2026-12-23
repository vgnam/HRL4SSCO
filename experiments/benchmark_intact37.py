"""Single-thread decision latency, including graph features and mask, excluding graph/goal creation."""
from time import perf_counter_ns
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from direct_intact37 import Direct,torch,base,np,save,out
from eval_intact37 import load_model,scorer

@torch.inference_mode()
def benchmark():
    state=Direct()
    state.load_state_dict(torch.load(out/'direct_41.pt',map_location='cpu',weights_only=True))
    state.eval()
    models={k:load_model(k,41) for k in ['critic_pool','film_z']}
    def decision(kind,adj,st,g,blocked):
        if kind=='direct':return state.select(adj,st,g,blocked)
        ok=st==0
        ok[blocked]=False
        u=np.flatnonzero(ok)
        pairs=u[np.array(np.triu_indices(len(u),1)).T]
        x=torch.from_numpy(base.features(adj,st,pairs))[None]
        return tuple(pairs[scorer(kind,models[kind],x)(g).argmax()])
    rows=[]
    for n in (200,500):
        for trial in range(-2,15):
            rng=np.random.default_rng(89314+trial)
            adj=rng.random((n,n))<2/n
            np.fill_diagonal(adj,False)
            st=np.zeros(n,dtype=np.uint8)
            blocked=rng.choice(n,2,replace=False)
            g=np.array([6.,8.,9.,16.])
            for kind in rng.permutation(['critic_pool','film_z','direct']):
                t=perf_counter_ns()
                pair=decision(kind,adj,st,g,blocked)
                ms=(perf_counter_ns()-t)/1e6
                assert pair[0]<pair[1] and not set(pair).intersection(blocked)
                if trial>=0:rows.append(dict(n=n,model=kind,trial=trial,ms=ms))
        for k in ['critic_pool','film_z','direct']:
            vals=[r['ms'] for r in rows if r['n']==n and r['model']==k]
            print(n,k,'p25,median,p75',np.percentile(vals,[25,50,75]),flush=True)
    save('latency.csv',rows)
if __name__=='__main__':benchmark()
