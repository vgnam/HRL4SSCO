"""Aggregate the saved Direct INTACT trials without treating training seeds as new graphs."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / 'runs' / 'direct_ar'


def write(file, rows):
    with (ROOT / file).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    rng = np.random.default_rng(30941)
    means, paired = [], []
    for file, keys, metric in [('predictions', ('group','mask','mode'), 'both'),
                               ('larger', ('k','mode'), 'both'),
                               ('teacher_large', ('eps','mask'), 'success')]:
        data = defaultdict(lambda: defaultdict(dict))
        with (ROOT / (file+'.csv')).open(encoding='utf8',newline='') as f:
            for r in csv.DictReader(f):
                table = data['/'.join(r[k] for k in keys)][r['model']]
                unit = (int(r['graph']),int(r.get('day',0)))
                tag = (unit, int(r['seed']))
                assert tag not in table
                table[tag] = (int(r[metric]),float(r['shortfall']))
        for group, methods in data.items():
            by_state = {}
            for model, table in methods.items():
                x = np.asarray(list(table.values()))
                states = defaultdict(list)
                for (key,seed), val in table.items():
                    states[key].append(val[0])
                assert all(len(v)==(1 if model=='rule' else 3) for v in states.values())
                by_state[model] = {k:np.mean(v) for k,v in states.items()}
                means.append(dict(file=file,group=group,model=model,
                    graphs=len({g for g,d in states}),states=len(states),trials=len(x),
                    successes=int(x[:,0].sum()),rate=x[:,0].mean(),shortfall=x[:,1].mean()))
            ours = by_state['ar']
            for model, comp in by_state.items():
                if model=='ar':
                    continue
                assert ours.keys()==comp.keys()
                clusters = defaultdict(list)
                for key in ours:
                    clusters[key[0]].append(ours[key]-comp[key])
                sums = np.array([sum(v) for v in clusters.values()])
                ns = np.array([len(v) for v in clusters.values()])
                draws = rng.integers(len(ns),size=(5000,len(ns)))
                ci = np.percentile(sums[draws].sum(1)/ns[draws].sum(1), [2.5,97.5])
                paired.append(dict(file=file,group=group,left='ar',right=model,
                                   delta=sums.sum()/ns.sum(),lo95=ci[0],hi95=ci[1]))
    write('summary.csv',means)
    write('paired.csv',paired)
    print('Summary rows',len(means),'comparisons',len(paired))


if __name__=='__main__':
    main()

