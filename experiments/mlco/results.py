#!/usr/bin/env python
"""Collect the ML-CO runs from the downloaded kernels and compare them with the other methods on the same 30 instances per size.

    python results.py            (from experiments/; writes runs_mlco/runs.csv and prints the tables)
"""
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parents[1]
rows, spent = [], {}
for z in sorted((HERE / 'runs_long' / 'kaggle').glob('*__ssco-long-mc*/results.zip')):
    with zipfile.ZipFile(z) as f:
        for name in f.namelist():
            if name.startswith('mlco/') and name.endswith('result.json'):
                r = json.load(io.TextIOWrapper(f.open(name), encoding='utf-8'))
                rows.append(dict(n=r['n'], index=r['index'], instance=r['instance'], family=r['family'], method=f'ML-CO ({r["source"]})', seed=r['seed'], cost=r['cost'],
                                 holding=r['holding'], shortage=r['shortage'], travel=r['travel'], fill_rate=r['fill_rate'], minutes=r['seconds'] / 60, epochs=r['train']['epochs'],
                                 best_epoch=r['train']['best_epoch'], stopped=r['train']['stopped'], first=r['train']['log'][0]['cost'], best=r['train']['best_cost']))
ml = pd.DataFrame(rows).drop_duplicates(['n', 'index', 'method', 'seed'])
ml.to_csv(HERE / 'runs_mlco' / 'runs.csv', index=False)
print('ML-CO runs:', ml.groupby(['method', 'n']).size().to_dict())
print(ml.groupby(['method', 'n'])[['minutes', 'epochs', 'best_epoch']].agg(['mean', 'max']).round(1).to_string())
print('stopped by:', ml.groupby(['method', 'n']).stopped.value_counts().to_dict())

other = []
for n in (20, 50):
    base = HERE / 'runs_long' / 'results'
    files = [('INTACT-RL', s, base / 'intact_rl_e2000' / f'dsirp_n{n}_s{s}' / 'episodes.csv') for s in range(42, 52)]
    files += [('flat DQN', s, base / 'flat_dqn_e2000_u4' / f'dsirp_n{n}_s{s}' / 'episodes.csv') for s in range(42, 52)]
    files += [('WS-option', s, base / f'ws_routing_e2000_dsirp_n{n}' / 'experiments' / 'runs' / f'ws_routing_{s}' / 'dsirp' / 'test.csv') for s in range(42, 52)]
    rules = HERE.parents[1] / 'ssco-intact-combination-8d0a2d' / 'experiments' / 'runs_baselines'
    files += [('rule: safety stock', 0, rules / 'rules' / f'dsirp_n{n}' / 'need_sd' / 'episodes.csv'), ('rule: net gain', 0, rules / 'intact_controls' / f'dsirp_n{n}' / 'net1' / 'episodes.csv')]
    for m, s, f in files:
        d = pd.read_csv(f)
        assert len(d) == 30, f
        other.append(d[['instance', 'family', 'cost', 'holding', 'shortage', 'travel', 'fill_rate']].assign(method=m, seed=s, n=n))
e = pd.concat([ml[['instance', 'family', 'cost', 'holding', 'shortage', 'travel', 'fill_rate', 'method', 'seed', 'n']]] + other, ignore_index=True)
ideal = pd.read_csv(HERE / 'runs_mlco' / 'anticipative.csv').groupby(['n', 'instance']).env_cost.min()

for n in (20, 50):
    d = e[e.n == n]
    full = d.groupby(['method', 'seed']).cost.agg(['size', 'mean'])
    full = full[full['size'] == 30]['mean']
    d = d.set_index(['method', 'seed']).loc[full.index].reset_index()
    best = ideal[n].reindex(d.instance).to_numpy()
    d = d.assign(gap=100 * (d.cost / best - 1))
    print(f'\n== {n} customers: mean over the 30 instances, only seeds with all 30')
    t = d.groupby('method')[['cost', 'holding', 'shortage', 'travel', 'fill_rate', 'gap']].mean()
    t.insert(1, 'sd', full.groupby('method').std())
    t.insert(2, 'seeds', full.groupby('method').size())
    fam = d.pivot_table(index='method', columns='family', values='cost')
    print(t.join(fam).sort_values('cost').round(3).to_string())
    per = d.groupby(['method', 'instance']).cost.mean().unstack(0)
    for a in ('ML-CO (history)', 'ML-CO (paper)'):
        if a not in per:
            continue
        for b in per.columns.drop(a):
            v = per[a] - per[b]
            print(f'  {a} - {b}: {v.mean():+.0f} ({100 * v.mean() / per[b].mean():+.1f}%), ML-CO cheaper on {(v < 0).sum()}/30, p={stats.ttest_1samp(v, 0).pvalue:.1e} (paired over instances)')
