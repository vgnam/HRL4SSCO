"""Table of the ISI round: learned methods (mean over training seeds) against the rules without learning.

    python isi/results_isi.py            (cwd: experiments)

Infected person-rounds, lower is better, 200 test outbreaks shared by all methods.
"""
import csv, glob, io, json, zipfile
from collections import defaultdict
import numpy as np

runs, eps, fails = {}, {}, []
for f in glob.glob('runs_isi/kaggle/*/results.zip'):
    z = zipfile.ZipFile(f)
    for n in z.namelist():
        if n.endswith('result.json') and n.split('/')[0] in ('rl', 'flat', 'ws'):
            r = json.loads(z.read(n))
            key = r['method'], f"{r['net']}_T{r['T']}_K{r['K']}", r['seed']
            assert key not in runs, key
            runs[key] = r
            rows = list(csv.DictReader(io.StringIO(z.read(n.replace('result.json', 'episodes.csv')).decode())))
            eps[key] = rows
want = [i for k in json.load(open('runs_isi/kaggle/state.json')) for i in k['ids']]
have = {f'{m}_{c}_s{s}' for m, c, s in runs}
print('pushed', len(want), 'have', len(have), 'missing', sorted(set(want) - have))
if __name__ == '__main__':
    k = next(iter(eps)); print(k, eps[k][0], len(eps[k]))
    cells = sorted({c for _, c, _ in runs})
    for c in cells:
        rule = json.load(open(f'runs_isi/rules/{c}/result.json'))
        line = f'{c:18s}'
        for m in ('rl', 'flat', 'ws'):
            v = np.array([r['score'] for (mm, cc, s), r in runs.items() if mm == m and cc == c])
            line += f' | {m} {v.mean():7.1f} sd {v.std(ddof=1):5.1f} [{v.min():.1f}-{v.max():.1f}] n={len(v)}'
        print(line)
    print('\nrules on the same outbreaks; difference learned - chosen rule, paired by outbreak (mean over seeds first)')
    for c in cells:
        rule = json.load(open(f'runs_isi/rules/{c}/result.json'))
        rr = defaultdict(dict)
        for r in csv.DictReader(open(f'runs_isi/rules/{c}/episodes.csv')):
            rr[r['rule']][r['seed']] = float(r['cases'])
        ch, base = rule['chosen'], rule['rules']['none']
        line = f"{c:18s} none {base:6.1f} | even {rule['rules']['belief even']:6.1f} | rule {rule['rules'][ch]:6.1f} ({ch})"
        for m in ('rl', 'flat', 'ws'):
            ks = [k for k in eps if k[0] == m and k[1] == c]
            ids = [r['seed'] for r in eps[ks[0]]]
            assert all([r['seed'] for r in eps[k]] == ids for k in ks) and set(ids) == set(rr[ch])
            avg = np.mean([[float(r['cases']) for r in eps[k]] for k in ks], 0)
            d = avg - np.array([rr[ch][i] for i in ids])
            wins = sum(runs[k]['score'] < rule['rules'][ch] for k in ks)
            line += f' | {m} {avg.mean():6.1f} {d.mean():+6.1f}+-{d.std(ddof=1) / len(d) ** .5:.1f} beats {wins}/{len(ks)}'
        print(line)
