"""CPU inference, including feature computation. Report graph preparation separately."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from time import perf_counter_ns
from direct_intact37 import Direct,nodes,out as prior
from train_direct_ar import out,base,np,torch,write,DirectAR,Graph

@torch.inference_mode()
def main():
    old=Direct()
    old.load_state_dict(torch.load(prior/'direct_41.pt',map_location='cpu',weights_only=True));old.eval()
    net=DirectAR.load()
    rows=[]
    for n in (200,500,1000):
        for t in range(-3,25):
            rng=np.random.default_rng(89314+t)
            adj=rng.random((n,n))<2/n;np.fill_diagonal(adj,False)
            st=np.zeros(n,dtype='uint8')
            block=rng.choice(n,2,replace=False)
            g=np.array([6.,8.,9.,16.])
            for name in rng.permutation(['topk','ar','prebuilt','rule','ar_k5']):
                k=5 if name=='ar_k5' else 2
                graph=Graph.from_adj(adj) if name=='prebuilt' else adj
                goal=g*k/2
                start=perf_counter_ns()
                if name=='topk':choice=old.select(adj,st,goal,block)
                else:choice=net.select(graph,st,goal,k,block,mode='rule' if name=='rule' else 'ar')
                elapsed=(perf_counter_ns()-start)/1.e6
                assert len(set(choice))==k and not set(choice).intersection(block)
                if t>=0:rows.append(dict(n=n,k=k,model=name,trial=t,ms=elapsed))
        for name in ('topk','ar','prebuilt','rule','ar_k5'):
            v=[r['ms'] for r in rows if r['n']==n and r['model']==name]
            print(n,name,'quartiles',np.round(np.percentile(v,[25,50,75]),4))
    write('latency.csv',rows)
if __name__=='__main__':main()
