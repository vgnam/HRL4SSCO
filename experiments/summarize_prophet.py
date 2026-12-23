"""Paired analysis for saved pilot runs and the independent timing experiment."""
import csv
import json
from collections import defaultdict
from audit_prophet import HERE, OUT, SOURCE, write, np

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def ci(v, seed=73018):
    rng = np.random.default_rng(seed)
    x = np.asarray(v, float)
    return np.percentile(x[rng.integers(0, len(x), (10000, len(x)))].mean(1), [2.5, 97.5])

def analyse(tag, rows, tests, paired=False):
    seen = defaultdict(dict)
    for r in rows:
        name = r['model'] if paired else r['policy']
        g = int(r['graph'] if paired else r['graph_seed'])
        e = int(r['edge'] if paired else r['edge_seed'])
        assert g not in seen[name] and e-g == 100000
        acts = json.loads(r['actions'])
        assert len(acts) == 10
        nodes = sum(acts, [])
        assert len(nodes) == len(set(nodes))
        if paired:
            assert int(r['pair']) == (g-750000)//2
            assert len(nodes) == 50 and list(map(len, acts)) == json.loads(r['schedule'])
        seen[name][g] = float(r['spread'])
    means, deltas = [], []
    for name, values in seen.items():
        assert len(values) == 100
        v = np.array(list(values.values()))
        item = dict(bank=tag, model=name, n=len(v), mean=v.mean(), sd=v.std(ddof=1))
        if paired:
            sub = [r for r in rows if r['model']==name]
            item['samples'] = np.mean([int(r['scenarios']) for r in sub])
            item['seconds'] = np.mean([float(r['seconds']) for r in sub])
        else:
            item.update(samples='', seconds='')
        means.append(item)
    for a,b in tests:
        assert seen[a].keys() == seen[b].keys()
        d = np.array([seen[a][g]-seen[b][g] for g in sorted(seen[a])])
        # Two graphs that trade schedules are resampled as one unit.
        units = d.reshape(-1,2).mean(1) if paired else d
        lo,hi = ci(units)
        deltas.append(dict(bank=tag, left=a, right=b, delta=d.mean(), lo95=lo, hi95=hi,
                           wins=int((d>0).sum()), ties=int((d==0).sum()), units=len(units)))
        print(tag, a, '-', b, '%.2f [%.2f, %.2f]' % (d.mean(),lo,hi))
    return means, deltas

def main():
    all_means, all_deltas = [], []
    def include(*args):
        means,deltas = analyse(*args)
        all_means.extend(means)
        all_deltas.extend(deltas)
    root = SOURCE / 'runs_prophet'
    hyb = 'conssaa(tau0=0.3,rho=0.2,medoid)'
    cons = 'cons(tau0=0.3,rho=0.2,medoid)'
    all_vote = 'cons(tau0=0.3,rho=0.2,all)'
    def bank(tag):
        return read(root / tag / 'episodes.csv')
    small = bank('n200_K10_T10_M16')
    # Reconcile the six baselines with the original AIM rollouts, including all seed choices.
    for name in ['normal','average','static']:
        for score in ['score','degree']:
            policy = name+'-'+score
            def rec(rs):
                return {(int(r['graph_seed']), int(r['edge_seed'])):
                        (int(r['spread']), json.loads(r['actions'])) for r in rs}
            refs = rec(read(HERE / 'runs' / 'aim_42' / (policy+'.csv')))
            assert len(refs)==100 and refs == rec([r for r in small if r['policy']==policy])
    small += [dict(r,policy='WS-option') for r in read(HERE/'runs'/'aim_42'/'WS-option.csv')]
    include('pilot200_M16',small,[(hyb,'static-saa'),('cons(tau0=0.4,rho=0.2,all)','static-saa'),
                                    ('static-saa','WS-option'),('static-vote','static-saa')])
    pilot = bank('n500_K50_T10_M64')
    include('pilot500_M64',pilot,[(hyb, 'average-saa'),(hyb,cons),(cons,'average-saa'),
                                  (all_vote,'average-score'),('average-vote','average-saa')])
    ctrl = bank('n500_K50_T10_controls')
    include('pilot500_M256',ctrl,[('average-saa','average-hop'),('average-saa','average-saatop')])
    include('pilot500_cross_M', [r for r in pilot if r['policy']==hyb] +
            [r for r in ctrl if r['policy'] in ['average-saa','average-hop']],
            [(hyb,'average-saa'),(hyb,'average-hop')])
    fresh = read(OUT / 'episodes.csv')
    plans = {(int(r['graph']),r['model']):json.loads(r['schedule']) for r in fresh}
    assert len(fresh) == len(plans) == 500
    for g in range(750000,750100):
        assert plans[g,'adaptive'] == plans[g^1,'swapped']
    include('fresh500',fresh,[('adaptive',m) for m in ('swapped','fixed64','equal64','equal128')]
            +[('equal128','equal64'),('fixed64','equal64')],True)
    write('means.csv',all_means)
    write('paired.csv',all_deltas)

if __name__ == '__main__':
    main()

