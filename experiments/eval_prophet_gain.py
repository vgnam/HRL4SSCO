"""Exploratory end-to-end check using the same bank, threshold and day-level coins."""
import csv
import json
from multiprocessing import Pool
from audit_prophet import OUT, p, np, N, K, T, M, Coins, write
from prophet_gain import gain_consensus_action
from summarize_prophet import ci


def task(index):
    inst = p.instance(N, 750000+index, 850000+index)
    sim = p.Sim(inst,T,K)
    acts, spread = [], 0
    for t in range(T):
        proposal = gain_consensus_action(sim,t,M,Coins(inst,sim.status,index,t,True))
        if t==0:
            first = proposal
        action = []
        if proposal:
            bank, offsets = p.sample_scenarios(inst,sim.status,T-t,M,Coins(inst,sim.status,index,t,False))
            avail = [v for v,s in enumerate(sim.status) if s==0]
            action = p.saa_greedy(avail,bank,offsets,len(proposal))
        sim.budget_r -= len(action)
        assert sim.budget_r >= 0
        spread += sim.step(action)
        acts.append(action)
    assert sim.budget_r==0 and spread==sum(s!=0 for s in sim.status)
    return dict(graph=750000+index,edge=850000+index,spread=spread,first_proposal=first,
                schedule=[len(a) for a in acts],actions=acts)


if __name__=='__main__':
    with Pool(4) as pool:
        rows = pool.map(task,range(100))
    with (OUT/'order.csv').open(encoding='utf-8',newline='') as f:
        old = {int(r['graph']):json.loads(r['fixed']) for r in csv.DictReader(f)}
    assert all(r['first_proposal']==old[r['graph']] for r in rows)
    write('gain_episodes.csv',rows)
    with (OUT/'episodes.csv').open(encoding='utf-8',newline='') as f:
        ref = {(int(r['graph']),r['model']):int(r['spread']) for r in csv.DictReader(f)}
    print('gain',np.mean([r['spread'] for r in rows]),np.mean([r['schedule'] for r in rows],axis=0))
    diff = []
    for name in ['adaptive','equal64','equal128','fixed64','swapped']:
        d = np.array([r['spread']-ref[r['graph'],name] for r in rows])
        lo,hi = ci(d.reshape(-1,2).mean(1))
        print('gain -',name,d.mean(),lo,hi)
        diff.append(dict(left='gain',right=name,delta=d.mean(),lo95=lo,hi95=hi))
    write('gain_paired.csv',diff)

