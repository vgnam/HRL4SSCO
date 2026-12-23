#!/usr/bin/env python
"""ML-CO with its prizes or its solver replaced (seed 42):  python mlco/breakdown.py <20|50> [variant 0-5]   (from experiments/)"""
import sys; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); import copy,zipfile,glob,io,json,numpy as np,torch,mlco as M
n=int(sys.argv[1]); F={}
for z in glob.glob('runs_long/kaggle/*__ssco-long-mc*/results.zip'):
    f=zipfile.ZipFile(z)
    for x in f.namelist():
        if x.startswith(f'mlco/history_n{n}_s42/') and x.endswith('model.pt'): F[int(x.split('/')[2])]=torch.load(io.BytesIO(f.read(x)))
def greedy(theta,load,cap,dist):                 # add the customer with the best prize - detour (nearest stop already chosen) while it pays
    n=len(theta); go=np.zeros(n,bool); room=cap
    while True:
        stops=[0]+[int(i)+1 for i in np.flatnonzero(go)]
        det=np.min(dist[stops][:,1:]+dist[0,1:][None]-dist[stops,0][:,None],axis=0)
        net=np.where(~go&(load<=room+1e-9),theta-det,-np.inf); i=int(net.argmax())
        if net[i]<=0: return go
        go[i]=True; room-=load[i]
def blind(theta,load,cap,k):                     # the k most valuable customers, wherever they are
    go=np.zeros(len(theta),bool); room=cap
    for i in np.argsort(-theta):
        if k and load[i]<=room+1e-9: go[i]=True; room-=load[i]; k-=1
    return go
def prizes(kind,inst,model,env):
    if kind.startswith('net'):
        h=env.hist; w=int(kind[3]); s=sum(np.roll(h,-j,1) for j in range(w))[:,:h.shape[1]-w+1]
        return np.maximum(s-env.inv[:,None],0).mean(1)*inst.pen-(inst.top-env.inv)*inst.hold
    with torch.no_grad(): return model(torch.tensor(env.inv.astype(float))[None],torch.tensor(M.quantiles(env.hist))[None],torch.tensor(M.features(inst,ctx(env,inst)),dtype=torch.float64)[None]).numpy()[0]
def ctx(env,inst):
    if inst.context is None: return None
    c=np.zeros((inst.n,6,8)); c[:,0]=env.ctx[:,env.t]*5.0; return c
V=[('ML-CO','ml','solver'),('ML-CO prizes, greedy instead of solver','ml','greedy'),('ML-CO prizes, same number of customers, ignoring where they are','ml','blind'),
   ('no learning: shortage of 1 period - holding, solver','net1','solver'),('no learning: shortage of 2 periods - holding, solver','net2','solver'),('no learning: shortage of 1 period - holding, greedy','net1','greedy')]
if len(sys.argv)>2: V=[V[int(sys.argv[2])]]
envs=M.environments(n)
for name,kind,dec in V:
    C=[];K=[];T=[]
    for i,env in enumerate(envs):
        inst=M.Instance(env.d); model=M.Model(inst); model.load_state_dict(F[i]); e=copy.deepcopy(envs[i])
        days=[]
        for t in range(e.horizon):
            e.observe(); th=prizes(kind,inst,model,e); load=inst.top-e.inv
            go=inst.cpctsp(th[None],e.inv[None].astype(float),200,1+t)[0] if dec!='greedy' else greedy(th,load,inst.cap,inst.dist)
            if dec=='blind': go=blind(th,load,inst.cap,int(go.sum()))
            K.append(go.sum()); days.append(e.step(go))
        r=e.report(days); C.append(r['cost']); T.append((r['travel'],r['holding'],r['shortage']))
    C=np.array(C); T=np.mean(T,0); k=np.sum(K)/30
    print(f'{n} | {name}: {C.mean():.0f} (bim/ctx/nor {C.reshape(3,10).mean(1).round(0)}), travel/hold/short {T.round(0)}, visits {k:.1f}, travel per visit {T[0]/k:.1f}',flush=True)
