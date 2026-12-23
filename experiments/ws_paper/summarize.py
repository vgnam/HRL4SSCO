#!/usr/bin/env python
"""Turn ws_paper.py outputs into the paper's tables, next to the paper's numbers.

usage: summarize.py DIR_OR_ZIP [...] --out REPORT.md

For a trained policy a cell is "mean over training seeds +- sd across seeds" of the
per-seed mean over the test bank.  "vs X" is the paired difference on the same test
instances between the seed-averaged policy and X, +- its standard error over instances.
"""
import argparse
import csv
import json
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

TK = [(10, 10), (10, 20), (10, 30), (20, 10)]
GEN_N = [200, 400, 700, 1000]
HEUR = ['average-degree', 'average-score', 'normal-degree', 'normal-score', 'static-degree', 'static-score']
PAPER = {
    't1': {'WS-option': [76.00, 118.56, 129.06, 80.95], 'average-degree': [67.92, 104.54, 122.50, 72.18],
           'average-score': [74.36, 116.10, 128.29, 80.31], 'normal-degree': [69.28, 101.50, 109.39, 63.47],
           'normal-score': [75.05, 111.89, 118.78, 70.68], 'static-degree': [70.02, 105.25, 122.37, 70.57],
           'static-score': [74.81, 118.13, 128.01, 71.68]},
    't2': {'WS-option': [7.46, 12.86, 18.57, 7.52], 'greedy': [6.29, 12.02, 15.68, 6.73],
           'GA': [6.79, 11.65, 15.70, 6.93]},
    't3a': {'WS-option': [76.79, 127.51], 'average-agent': [71.45, 126.35], 'normal-agent': [75.27, 120.26],
            'static-agent': [74.85, 125.46]},
    't3b': {'average-agent': [71.45, 126.35], 'average-degree': [62.55, 118.75], 'average-score': [69.15, 125.02]},
    't4': {'WS-option': [120.88, 176.13, 204.87, 221.16], 'average-degree': [110.18, 144.93, 155.85, 167.58],
           'average-score': [119.80, 158.98, 165.24, 176.31], 'normal-degree': [103.22, 152.46, 186.01, 210.57],
           'normal-score': [106.47, 166.45, 199.41, 220.81], 'static-degree': [109.62, 155.08, 178.66, 198.44],
           'static-score': [118.86, 171.91, 188.44, 204.16]},
    't7': {'WS-option': [14.45, 13.48, 14.49, 14.23], 'greedy': [12.41, 10.74, 11.37, 12.04],
           'GA': [12.62, 10.96, 11.37, 11.77]},
    't9': {'1/3': 104.84, '1/2': 118.56, '2/3': 118.59},
}


def load(paths):
    """-> data[(variant, T, K, n_nodes, policy)] = {seed_or_None: (reward[], discounted[])}, meta"""
    data, meta = defaultdict(dict), dict(jobs=0, versions=set(), train_s=defaultdict(list), flags=[])
    for p in map(Path, paths):
        if p.is_file() and p.suffix == '.zip':
            tmp = Path(tempfile.mkdtemp(prefix='wsz'))
            zipfile.ZipFile(p).extractall(tmp)
            p = tmp
        for rj in sorted(p.rglob('result.json')):
            payload = json.loads(rj.read_text())
            job = payload['job']
            meta['jobs'] += 1
            meta['versions'].add(json.dumps(payload.get('versions', {}), sort_keys=True))
            if job['kind'].endswith('_base'):
                variant = job['kind'][:3]
            elif job['kind'] == 'rpp_ws':                  # the n = 100 model is also tested on larger maps
                variant = 'rpp' if job['n_train'] == 100 else f"rpp-n{job['n_train']}"
            elif isinstance(job['n_train'], list):         # trained on a range of sizes, tested on larger graphs
                variant = 'aim-gen'
            elif job['sleep'] != [1, 2]:
                variant = 'aim-sleep%d/%d' % tuple(job['sleep'])
            else:
                variant = 'aim'
            for r in payload['results']:
                rows = list(csv.DictReader(open(rj.parent / f"{r['policy']}_n{r['n_nodes']}.csv")))
                arr = (np.array([float(x['reward']) for x in rows]), np.array([float(x['discounted']) for x in rows]))
                base = 'rpp' if variant.startswith('rpp') else 'aim'
                v = base if r['policy'] in HEUR + ['greedy', 'GA', 'GA-replayed'] else variant
                data[(v, r['T'], r['K'], r['n_nodes'], r['policy'])][job.get('seed')] = arr
                if r.get('violations') or r.get('unspent'):
                    meta['flags'].append(f"{job['id']} {r['policy']} n={r['n_nodes']}: "
                                         f"violations={r.get('violations')} unspent={r.get('unspent')}")
            if 'seed' in job:
                meta['train_s'][variant].append(payload['results'][0].get('train_seconds', float('nan')))
    return data, meta


class Report:
    def __init__(self, data, metric):
        self.d, self.m = data, metric  # metric: 0 = undiscounted reward, 1 = discounted (what the authors' scripts print)

    def cell(self, key, digits=2):
        runs = self.d.get(key)
        if not runs:
            return '—'
        means = [float(a[self.m].mean()) for a in runs.values()]
        if list(runs) == [None]:
            return f'{means[0]:.{digits}f}'
        sd = np.std(means, ddof=1) if len(means) > 1 else float('nan')
        return f'{np.mean(means):.{digits}f} ± {sd:.{digits}f} ({len(means)})'

    def avg(self, key):
        runs = self.d.get(key)
        if not runs:
            return None
        n = min(len(a[self.m]) for a in runs.values())
        return np.mean([a[self.m][:n] for a in runs.values()], axis=0)

    def paired(self, key_a, key_b, digits=2):
        a, b = self.avg(key_a), self.avg(key_b)
        if a is None or b is None:
            return '—'
        n = min(len(a), len(b))
        d = a[:n] - b[:n]
        return f'{d.mean():+.{digits}f} ± {d.std(ddof=1) / np.sqrt(n):.{digits}f}'

    def best(self, keys):
        have = [(self.avg(k).mean(), k) for k in keys if self.avg(k) is not None]
        return max(have)[1] if have else None


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out) + '\n'


def build(data, meta):
    L = []
    w = L.append
    w('# WS-option: re-run of the paper\'s experiments with the released code\n')
    w(f'{meta["jobs"]} jobs read. Library versions: ' + '; '.join(sorted(meta['versions'])) + '\n')
    w('Cells for trained policies: mean over training seeds ± sd across seeds (number of seeds). '
      '"vs" columns: paired difference on the same test instances, ± standard error over instances. '
      'Two metrics are shown: the undiscounted total, and the 0.99-discounted return that the '
      'authors\' AIM script prints (the paper does not say which one its tables use). '
      'RPP is undiscounted in the authors\' test script.\n')
    for metric, name in ((0, 'undiscounted total'), (1, 'discounted return (gamma = 0.99)')):
        R = Report(data, metric)
        cols = [f'T={T}, K={K}' for T, K in TK]
        w(f'\n## AIM, metric: {name}\n')
        w('### Table 1 — AIM, n = 200 (paper value in brackets)\n')
        rows = []
        for pol in ['WS-option'] + HEUR:
            rows.append([pol] + [f'{R.cell(("aim", T, K, 200, pol))} [{PAPER["t1"][pol][i]:.2f}]'
                                 for i, (T, K) in enumerate(TK)])
        best = [R.best([('aim', T, K, 200, h) for h in HEUR]) for T, K in TK]
        rows.append(['best heuristic here'] + [b[4] if b else '—' for b in best])
        rows.append(['WS-option vs best heuristic'] +
                    [R.paired(('aim', T, K, 200, 'WS-option'), b) if b else '—' for (T, K), b in zip(TK, best)])
        w(table(['policy'] + cols, rows))
        w('### Table 3 — one layer replaced by a fixed rule (AIM, n = 200)\n')
        rows = []
        for pol, lab in (('WS-option', 'learned budget + learned nodes'), ('average-agent', 'average + learned nodes'),
                         ('normal-agent', 'normal + learned nodes'), ('static-agent', 'static + learned nodes'),
                         ('agent-score', 'learned budget + score'), ('agent-degree', 'learned budget + degree'),
                         ('average-score', 'average + score'), ('average-degree', 'average + degree')):
            paper = PAPER['t3a'].get(pol) or PAPER['t3b'].get(pol)
            rows.append([lab] + [R.cell(('aim', T, K, 200, pol)) +
                                 (f' [{paper[i]:.2f}]' if paper and i < 2 else '') for i, (T, K) in enumerate(TK)])
        w(table(['budget rule + node rule'] + cols, rows))
        w('### Table 4 — AIM generalisation: trained on 50–100 nodes (T=10, K=20), tested on larger graphs\n')
        rows = []
        for pol in ['WS-option'] + HEUR:
            v = 'aim-gen' if pol == 'WS-option' else 'aim'
            rows.append([pol] + [f'{R.cell((v, 10, 20, n, pol))} [{PAPER["t4"][pol][i]:.2f}]'
                                 for i, n in enumerate(GEN_N)])
        best = [R.best([('aim', 10, 20, n, h) for h in HEUR]) for n in GEN_N]
        rows.append(['best heuristic here'] + [b[4] if b else '—' for b in best])
        rows.append(['WS-option vs best heuristic'] +
                    [R.paired(('aim-gen', 10, 20, n, 'WS-option'), b) if b else '—' for n, b in zip(GEN_N, best)])
        rows.append(['WS-option trained at n=200 (Table 1)', R.cell(('aim', 10, 20, 200, 'WS-option')), '', '', ''])
        w(table(['policy'] + [f'n = {n}' for n in GEN_N], rows))
        w('### Table 9 — length of the sleep stage (AIM, n = 200, T=10, K=20)\n')
        rows = []
        for frac, v in (('1/3', 'aim-sleep1/3'), ('1/2', 'aim'), ('2/3', 'aim-sleep2/3')):
            rows.append([f'sleep = {frac} of the epochs', R.cell((v, 10, 20, 200, 'WS-option')),
                         f'{PAPER["t9"][frac]:.2f}',
                         R.paired((v, 10, 20, 200, 'WS-option'), ('aim', 10, 20, 200, 'WS-option'))])
        w(table(['variant', 'WS-option', 'paper', 'vs sleep = 1/2'], rows))
    R = Report(data, 0)
    cols = [f'T={T}, K={K}' for T, K in TK]
    w('\n## RPP (undiscounted total, as in the authors\' test script)\n')
    w('GA = what the authors\' GA returns: the best fitness seen during its search, each fitness being one '
      'noisy rollout. GA-replayed = that same plan played once more on the common noise stream.\n')
    w('### Table 2 — RPP, n = 100 (paper value in brackets)\n')
    rows = []
    for pol in ('WS-option', 'greedy', 'GA', 'GA-replayed'):
        rows.append([pol] + [R.cell(('rpp', T, K, 100, pol)) +
                             (f' [{PAPER["t2"][pol][i]:.2f}]' if pol in PAPER['t2'] else '')
                             for i, (T, K) in enumerate(TK)])
    for other in ('greedy', 'GA', 'GA-replayed'):
        rows.append([f'WS-option vs {other}'] +
                    [R.paired(('rpp', T, K, 100, 'WS-option'), ('rpp', T, K, 100, other)) for T, K in TK])
    w(table(['policy'] + cols, rows))
    w('### Table 7 — RPP generalisation: trained at n = 100 (T=10, K=20), tested on larger instances\n')
    rows = []
    for pol in ('WS-option', 'greedy', 'GA', 'GA-replayed'):
        rows.append([pol, R.cell(('rpp', 10, 20, 100, pol))] +
                    [R.cell(('rpp', 10, 20, n, pol)) + (f' [{PAPER["t7"][pol][i]:.2f}]' if pol in PAPER['t7'] else '')
                     for i, n in enumerate(GEN_N)])
    for other in ('greedy', 'GA', 'GA-replayed'):
        rows.append([f'WS-option vs {other}'] +
                    [R.paired(('rpp', 10, 20, n, 'WS-option'), ('rpp', 10, 20, n, other)) for n in [100] + GEN_N])
    w(table(['policy', 'n = 100'] + [f'n = {n}' for n in GEN_N], rows))
    w('\n## Run details\n')
    for v, secs in sorted(meta['train_s'].items()):
        w(f'- {v}: {len(secs)} training runs, mean training time {np.nanmean(secs):.0f} s')
    w('- flags (invalid seeds chosen or budget left unspent): ' + ('none' if not meta['flags'] else ''))
    for f in meta['flags']:
        w(f'  - {f}')
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    text = build(*load(a.paths))
    if a.out:
        Path(a.out).write_text(text, encoding='utf-8')
        print('wrote', a.out)
    else:
        sys.stdout.reconfigure(encoding='utf-8')
        print(text)
