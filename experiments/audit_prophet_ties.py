"""Day-one diagnostics. Hold the posterior draws fixed while reversing node IDs.
Reverse only the candidate indices. Bit coordinates of the outputs are arbitrary
because coverage uses only set operations and popcounts.
"""
from multiprocessing import Pool
import csv
import json
from audit_prophet import OUT, p, np, N, K, T, M, Coins, write


def medoid(reaches, bases):
    votes = np.zeros(N, dtype=int)
    sums = np.zeros(N, dtype=int)
    sets = []
    for reach, base in zip(reaches, bases):
        chosen, gain = p.greedy_cover(range(N), reach, base, K)
        votes[chosen] += 1
        sums += np.array(list(gain.values()))
        sets.append(chosen)
    dist = [sum(1-2*votes[v]/M for v in s) for s in sets]
    keep = set(sets[np.argmin(dist)])
    order = p.ranked(range(N), votes, sums)
    return [v for v in order if v in keep and votes[v] >= .3*M-1e-9][:K], votes


def cover(nodes, bank):
    values = []
    for reach in bank:
        covered = 0
        for v in nodes:
            covered |= reach[v]
        values.append(covered.bit_count())
    return np.mean(values)


def sim(a,b):
    a,b = set(a),set(b)
    return len(a & b)/len(a | b) if a or b else 1.


def run(args):
    index, reference = args
    inst = p.instance(N, 750000+index, 850000+index)
    state = [0]*N
    vote, bases = p.sample_scenarios(inst,state,T,M,Coins(inst,state,index,0,True))
    original, counts = medoid(vote,bases)
    back, reverse_counts = medoid([row[::-1] for row in vote],bases)
    reverse = [N-1-v for v in back]
    b = len(original)
    assert b == len(reference)
    saa, offsets = p.sample_scenarios(inst,state,T,M,Coins(inst,state,index,0,False))
    chosen = p.saa_greedy(range(N),saa,offsets,b)
    assert chosen == reference
    saa_rev = [N-1-v for v in p.saa_greedy(range(N),[row[::-1] for row in saa],offsets,b)]
    # Symmetric cross-check using an independent third bank for evaluation.
    holdout,_ = p.sample_scenarios(inst,state,T,128,np.random.default_rng([561301,index]))
    return dict(graph=750000+index, b=b, b_reverse=len(reverse),
                changed_budget=int(len(reverse)!=b),
                abs_budget_change=abs(len(reverse)-b),changed_set=int(set(original)!=set(reverse)),
                vote_jaccard=sim(original,reverse),saa_jaccard=sim(chosen,saa_rev),
                changed_counts=int(np.count_nonzero(counts!=reverse_counts[::-1])),
                vote_coverage=cover(original,holdout),saa_coverage=cover(chosen,holdout),
                vote_nodes=original,reversed_nodes=reverse,saa_nodes=chosen)


if __name__=='__main__':
    with (OUT/'episodes.csv').open(encoding='utf-8',newline='') as f:
        tasks = [(int(r['graph'])-750000,json.loads(r['actions'])[0])
                 for r in csv.DictReader(f) if r['model']=='adaptive']
    assert len(tasks)==100
    with Pool(4) as pool:
        rows=pool.map(run,tasks)
    write('ties.csv',rows)
    for k in list(rows[0])[1:-3]:
        print(k,round(np.mean([r[k] for r in rows]),4))
    from summarize_prophet import ci
    print('SAA - medoid day-one coverage CI',ci([r['saa_coverage']-r['vote_coverage'] for r in rows]))

