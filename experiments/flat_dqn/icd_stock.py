"""ICD of the DDWP paper (authors' code, unchanged on disk) on the stock PyVRP 0.6.3 of tmp/ws_deps.

    python icd_stock.py <out.jsonl> TW2,TW8,DL2,TW2u <env seeds 1..n> <seconds per wave,...> <workers>

The stock PyVRP has no dispatch windows: a request marked "dispatch" may not share a route with one released later.  Here
such pairs get a huge travel time, and a route that still mixes them (not neighbours) is split in two, which stays feasible.
So this approximates the authors' solver.  60% of the time per wave goes to the scenarios, 40% to the final routes (split of
the authors' README); setting up the scenarios is not counted by the limits, the real seconds are in "waves".
Episodes already in <out.jsonl> are skipped.  Test episodes: those of ddwp_pyvrp.py (6 maps x env seeds 1-10).
"""
import sys, os, json, time, inspect, tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import numpy as np
HERE=Path(__file__).resolve().parent; MAIN=next(p.parent for p in HERE.parents if p.name=='.claude'); STAT=dict(scen=0,split=0,infeasible=0)
from functools import lru_cache
@lru_cache(None)
def setup():
    sys.path[:0]=[str(HERE)]
    import ddwp_pyvrp as D, pyvrp
    D.low_priority()
    import wave_task                                   # noqa: puts the authors' package on the path
    import ddwp.static_solvers.instance2data, ddwp.static_solvers.scenario_solver, ddwp.static_solvers.default_solver
    import ddwp.agents; I=sys.modules['ddwp.agents.IterativeConditionalDispatch']
    ss=sys.modules['ddwp.static_solvers.scenario_solver']; ds=sys.modules['ddwp.static_solvers.default_solver']
    def convert(x):
        assert x.dispatch_times[0]==x.time_windows[0,1]
        r,d=np.asarray(x.release_times),np.asarray(x.dispatch_times)
        bad=np.greater.outer(r,d); bad|=bad.T; bad[0]=False; bad[:,0]=False
        dur=np.where(bad,100000,x.duration_matrix)
        c=[pyvrp.Client(*map(int,(x.coords[i][0],x.coords[i][1],x.demands[i],x.service_times[i],x.time_windows[i][0],x.time_windows[i][1],x.release_times[i],x.prizes[i])),bool(np.isclose(x.prizes[i],0))) for i in range(x.dimension)]
        return pyvrp.ProblemData(c,x.vehicle_types,x.duration_matrix,dur)
    ss.instance2data=ds.instance2data=convert
    src=inspect.getsource(ss._compute_proximity)
    a='    dispatch = np.asarray([client.dispatch_time for client in clients])\n'
    b='    min_time_warp += np.maximum(np.subtract.outer(release, dispatch), 0)\n'
    assert a in src and b in src
    exec('from __future__ import annotations\n'+src.replace(a,'').replace(b,''),ss.__dict__)
    def solve(self,x):
        res=I.scenario_solver(x,self.seed,self.scenario_time_limit); STAT['scen']+=1
        if not res.best.is_feasible(): STAT['infeasible']+=1; raise AssertionError('Infeasible scenario solution')
        out=[]
        for q in (r.visits() for r in res.best.get_routes()):
            now=x.dispatch_times[q].min()
            late=[u for u in q if x.release_times[u]>now]
            if late: STAT['split']+=1; out+=[[u for u in q if x.release_times[u]<=now],late]
            else: out.append(q)
        return out
    I.IterativeConditionalDispatch._solve_scenario=solve
    return D,I
def one(a):
    c,m,s,limit,agent,share=a
    D,I=setup(); import wave_task
    from ddwp.sampling import SAMPLING_METHODS
    env=D.episode(c,m,s)
    p=tomllib.load(open(D.MAIN/f'dynamic-dispatch-waves/configs/{agent}.toml','rb'))['agent_params']
    n=p['num_iterations']*p['num_scenarios']
    ag=I.IterativeConditionalDispatch(1,**p,scenario_time_limit=limit*share/n,dispatch_time_limit=limit*(1-share),sampling_method=SAMPLING_METHODS[D.CONFIGS[c][0]])
    t=time.time(); STAT.update(scen=0,split=0,infeasible=0)
    before=env.req_customer_idx.copy(),env.req_tw.copy(); obs,info=env.reset(); done=False; w=[]; env.epoch_tlim=1e9
    assert all(np.array_equal(x,y) for x,y in zip(before,(env.req_customer_idx,env.req_tw)))
    try:
        while not done:
            t0=time.time(); act=ag.act(info,obs); w.append(round(time.time()-t0,1)); obs,_,done=env.step(act); assert obs is not None or done
        cost=int(sum(env.final_costs.values()))
    except Exception as e: cost=None; w.append(type(e).__name__+' '+str(e)[:150])
    return dict(config=c,map=m,seed=s,limit=limit,agent=agent,cost=cost,sec=round(time.time()-t),waves=w,**STAT)
if __name__=='__main__':
    out,cfgs,seeds,limits,workers=Path(sys.argv[1]),sys.argv[2].split(','),range(1,int(sys.argv[3])+1),[float(x) for x in sys.argv[4].split(',')],int(sys.argv[5])
    maps=[p.stem for p in sorted((MAIN/'dynamic-dispatch-waves/instances/hg').glob('*.txt'))]
    jobs=[(c,m,s,l,'icd-double-threshold',.6) for l in limits for s in seeds for m in maps for c in cfgs]
    old={(r['config'],r['map'],r['seed'],r['limit']) for r in map(json.loads,open(out))} if out.exists() else set(); jobs=[j for j in jobs if j[:4] not in old]
    with ProcessPoolExecutor(workers) as p, open(out,'a') as f:
        for r in p.map(one,jobs): f.write(json.dumps(r)+'\n'); f.flush(); print(r,flush=True)
