"""AIM Table 1 controls plus WS-option on a fixed bank of independent test graphs."""
from pathlib import Path
import os, sys, types, random, json, csv, time
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '1'
import torch
import networkx as nx
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'IM'))
if not hasattr(nx, 'to_numpy_matrix'):
    nx.to_numpy_matrix = nx.to_numpy_array

class LocalWriter:
    def __init__(self, **kw):
        self.log = (out / 'train.jsonl').open('w')
    def add_scalar(self, key, value, epoch):
        self.log.write(json.dumps(dict(epoch=epoch, metric=key, value=float(value)))+'\n')
        self.log.flush()
    def close(self):
        self.log.close()

sys.modules['torch.utils.tensorboard'] = types.ModuleType('torch.utils.tensorboard')
sys.modules['torch.utils.tensorboard'].SummaryWriter = LocalWriter
from Agent import Agent
from Env import Env

seed = int(sys.argv[1]) if len(sys.argv)>1 else 42
out = root / 'experiments' / 'runs' / f'aim_{seed}'
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)

def reset(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

class FixedEdges(Env):
    """Sample each directed edge once. A node attempts transmission just once."""
    def step(self, state, action):
        assert len(set(action))==len(action) and all(state[a,0] for a in action)
        active = self.get_nodes_type(state,'active') + list(action)
        self.hits = {v for u in active for v in self.live[u]}
        return super().step(state,action)
    def activate_nodes(self, nodes):
        return sorted(set(nodes) & self.hits)

def make_agent():
    reset(seed)
    return Agent(Env(nx.erdos_renyi_graph(200,.01,directed=True),budget=10,T=10))

def evaluate(model, budget, action):
    model.eval()
    label = budget+'-'+action if budget!='agent' else 'WS-option'
    rows=[]
    with (out / (label+'.csv')).open('w', newline='') as f, torch.no_grad():
        writer=csv.writer(f)
        writer.writerow(['graph_seed','edge_seed','spread','discounted','seconds','actions'])
        for i in range(100):
            g=nx.erdos_renyi_graph(200,.01,directed=True,seed=700000+i)
            model.set_graph(g)
            env=FixedEdges(g, budget=10,T=10)
            model.env=env
            rng=random.Random(800000+i)
            env.live=[[v for v in g[u] if rng.random()<1/g.in_degree(v)] for u in range(200)]
            start=time.perf_counter()
            _,_,acts,rews,_,disc=model.run_episode(budget_policy=budget,seeding_policy=action,
                beam_search=action=='agent',epsilon=0)
            elapsed=time.perf_counter()-start
            assert sum(map(len,acts))==10 and sum(rews)==200-int(env.state[:,0].sum())
            writer.writerow([700000+i,800000+i,sum(rews),disc,elapsed,json.dumps(acts,default=int)])
            rows.append([sum(rews),disc,elapsed])
            if (i+1)%10==0: f.flush()
    summary=dict(policy=label,n=len(rows),spread=np.mean(rows,0)[0],sd=np.std(rows,0,ddof=1)[0],
                 discounted=np.mean(rows,0)[1],seconds=np.mean(rows,0)[2])
    print(summary,flush=True)
    (out/(label+'.json')).write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    print('AIM n=200 T=10 K=10 train seed',seed,'CPU',torch.__version__,nx.__version__,np.__version__,flush=True)
    if seed==42:
        agent=make_agent()
        for budget in ['average','static','normal']:
            for action in ['degree','score']:
                evaluate(agent,budget,action)
    agent=make_agent()
    ckpt=out/'ws.pt'
    if ckpt.exists():
        agent.load_state_dict(torch.load(ckpt,weights_only=True,map_location='cpu'))
    else:
        agent.train_model(num_epochs=20,num_iterations=10)
        torch.save(agent.state_dict(),out/'pending.pt')
        (out/'pending.pt').replace(ckpt)
    evaluate(agent,'agent','agent')
    print('DONE',flush=True)
