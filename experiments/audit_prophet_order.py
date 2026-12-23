"""Check the node-ID sensitivity on random permutations and a gain-based tie break.
Frozen samples are indexed by physical edges. A permutation changes only the IDs
used for breaking greedy ties. The returned IDs are always original node IDs.
"""
from multiprocessing import Pool
import csv
import json
from audit_prophet import OUT, p, np, N, K, T, M, Coins, write
from audit_prophet_ties import medoid, sim, cover


def ordered(vote, bases, permutation, profiles=None):
    order = list(permutation)
    if profiles is not None:
        # Stable fallback to the given ID order only for identical gain profiles.
        order.sort(key=profiles.__getitem__, reverse=True)
    ids, _ = medoid([[row[v] for v in order] for row in vote], bases)
    return [order[v] for v in ids]


def gain_profiles(vote, bases):
    prof = [[(r[v] & ~base).bit_count() for r,base in zip(vote,bases)] for v in range(N)]
    return [(sum(values), *values) for values in prof]


def task(index):
    inst = p.instance(N, 750000+index, 850000+index)
    state = [0]*N
    vote, bases = p.sample_scenarios(inst,state,T,M,Coins(inst,state,index,0,True))
    prof = gain_profiles(vote,bases)
    rng = np.random.default_rng([331412,index])
    perm = rng.permutation(N).tolist()
    raw = ordered(vote,bases,range(N))
    assert raw == p.consensus_action(p.Sim(inst,T,K),0,M,Coins(inst,state,index,0,True),.3,.2,True)
    rand = ordered(vote,bases,perm)
    fixed = ordered(vote,bases,range(N),prof)
    other = ordered(vote,bases,perm,prof)
    holdout,_ = p.sample_scenarios(inst,state,T,128,np.random.default_rng([561301,index]))
    # Match the new count, since changes to the tie break also change the schedule.
    saa, offsets = p.sample_scenarios(inst,state,T,M,Coins(inst,state,index,0,False))
    chosen = p.saa_greedy(range(N),saa,offsets,len(fixed))
    return dict(graph=750000+index,raw_b=len(raw),rand_b=len(rand),
                raw_changed=int(len(raw)!=len(rand)),raw_diff=abs(len(raw)-len(rand)),
                raw_jaccard=sim(raw,rand),raw_set_change=int(set(raw)!=set(rand)),
                fixed_b=len(fixed),other_b=len(other),gain_changed=int(len(fixed)!=len(other)),
                gain_jaccard=sim(fixed,other),gain_set_change=int(set(fixed)!=set(other)),
                gain_coverage=cover(fixed,holdout),matched_saa=cover(chosen,holdout),
                raw=raw,rand=rand,fixed=fixed,other=other)


if __name__ == '__main__':
    with Pool(4) as pool:
        rows = pool.map(task,range(100))
    with (OUT/'ties.csv').open(encoding='utf-8',newline='') as f:
        old = {int(r['graph']):json.loads(r['vote_nodes']) for r in csv.DictReader(f)}
    assert all(r['raw']==old[r['graph']] for r in rows)
    write('order.csv',rows)
    for k in list(rows[0])[1:-4]:
        print(k,round(np.mean([r[k] for r in rows]),4))

