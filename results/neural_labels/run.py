"""Next-day accuracy when the model gets the true labels, no labels (one group) or useless labels."""
import sys,time;sys.path.insert(0,'.')
from JointEnvs.neural import *
from JointEnvs.aim_learn import seeds
from JointEnvs.problems import TASKS
torch.set_num_threads(1); t,steps,how=sys.argv[1],int(sys.argv[2]),sys.argv[3]; cfg=TASKS[t]; G=cfg.groups; t0=time.time()
def data(root,split,n):
    out=[]
    for s in seeds(root,split,n):
        a=explorer(np.random.default_rng([root,s]))
        out.append(record(t,s,a if split=="train" else (lambda p:(a(p)[0],[]))))
    return out
def label(d):
    r=np.random.default_rng(5)
    return [(g if how=="true" else np.zeros_like(g) if how=="none" else r.permutation(g),e,x) for g,e,x in d]
k=1 if how=="none" else G
tr,te=label(data(1,"train",300)),label(data(99,"dev",40))
b=Batch(te,k); c=sum(int((y>=0).sum()) for y in b.y)
net=fit(t,tr,k,1,steps=steps); torch.manual_seed(0)
print(t,how,round(-net.evidence(b,256)/c,4),round(time.time()-t0),flush=True)
