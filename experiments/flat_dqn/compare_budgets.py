#!/usr/bin/env python
"""WS-option, flat DQN and INTACT-RL with 200 and with 2,000 training episodes, on the same test instances.

    python compare_budgets.py --long ../runs_long --short <.../experiments> --out ../runs_long/BUDGETS.md

--long    holds results/ (waves 7 and 8 of batch.py; `collect` unpacks kaggle/*/results.zip into it)
--short   the experiments folder with runs_baselines and runs_ws_paper: the 200-episode runs and WS-option on RPP n = 100
The flat DQN learns after every step in the 200-episode runs and after every 4th step in the 2,000-episode runs.
Mean over the training seeds +- their standard deviation.  AIM and RPP: higher is better; DSIRP and DDWP: cost, lower is better.
"""
import argparse
import csv
import io
import json
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

METHODS = ('WS-option', 'flat DQN', 'INTACT-RL', 'INTACT')
NODES = dict(aim=200, rpp=100)
FIRST = dict(dsirp='p200_h10', ddwp='TW2')


def mean_of(text, n, *columns):
    rows = [r for r in csv.DictReader(io.StringIO(text)) if not n or int(r.get('n', n)) == n]     # some runs also test other sizes
    column = next(c for c in columns if c in rows[0])
    return float(np.mean([float(r[column]) for r in rows])), len(rows)


def collect(long):
    """Later kernels never overwrite an earlier result: the first copy of a file stays."""
    root, new = long / 'results', 0
    for z in sorted((long / 'kaggle').glob('*/results.zip')):
        with zipfile.ZipFile(z) as f:
            for name in f.namelist():
                target = (root / name).resolve()
                assert root.resolve() in target.parents, name
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(f.read(name))
                    new += 1
    return new


def cell_of(name):
    m = re.fullmatch(r'(aim|rpp)(\d*)_T(\d+)_K(\d+)', name)
    if m:
        return m[1], int(m[2] or NODES[m[1]]), int(m[3]), int(m[4])
    task, _, setting = name.partition('_')
    return (task, setting or FIRST[task]) if task in FIRST else None


def load(long, short):
    data = defaultdict(dict)                              # (cell, method, episodes) -> seed -> mean score

    def put(name, method, episodes, seed, text, *columns):
        cell = cell_of(name)
        if cell:
            value, count = mean_of(text, cell[1] if len(cell) == 4 else 0, *columns)
            data[cell, method, episodes].setdefault(int(seed), (value, count))

    def ws_folders(paths, episodes):
        for f in paths:
            m = re.fullmatch(r'(aim|rpp)(\d*)_ws(?:_it100)?_T(\d+)_K(\d+)_s(\d+)', f.parent.name)
            if m and (f.parent / 'result.json').exists():
                n = int(m[2] or NODES[m[1]])
                if f.name == f'WS-option_n{n}.csv':
                    put(f'{m[1]}{m[2]}_T{m[3]}_K{m[4]}', 'WS-option', episodes, m[5], f.read_text(), 'reward')

    def folders(paths, method, episodes):
        for f in paths:
            m = re.fullmatch(r'(.+)_s(\d+)', f.parent.name)
            if m and (f.parent / 'result.json').exists():
                put(m[1], method, episodes, m[2], f.read_text(), 'score')

    def routing(paths, episodes):
        for f in paths:                                   # .../ws_routing[_e2000_task][_setting]/experiments/runs/ws_routing_<seed>/<task>/test.csv
            top, task = f.parents[4].name, f.parent.name
            setting = re.sub(rf'^ws_routing(_e2000_{task})?_?', '', top) or FIRST[task]
            put(f'{task}_{setting}', 'WS-option', episodes, f.parent.parent.name.rsplit('_', 1)[1], f.read_text(), 'cost')

    res, base = long / 'results', short / 'runs_baselines'
    ws_folders(res.glob('ws_paper_e2000/*/*.csv'), 2000)
    folders(res.glob('flat_dqn_e2000_u4/*/episodes.csv'), 'flat DQN', 2000)
    folders(res.glob('flat_dqn_e2000/*/episodes.csv'), 'flat DQN, 1 update per step', 2000)
    routing(res.glob('ws_routing_e2000_*/experiments/runs/*/*/test.csv'), 2000)
    for e in (200, 2000):
        folders(res.glob(f'intact_rl_e{e}/*/episodes.csv'), 'INTACT-RL', e)
    for root in [base, *sorted((base / 'kaggle_unpacked').glob('*'))]:
        ws_folders(root.glob('ws_paper/*/*.csv'), 200)
        ws_folders(root.glob('ws_rpp_it100/*/*.csv'), 2000)
        folders(root.glob('flat_dqn/*/episodes.csv'), 'flat DQN', 200)
        folders(root.glob('intact/*/episodes.csv'), 'INTACT', 200)
        routing(root.glob('ws_routing*/experiments/runs/*/*/test.csv'), 200)
    main = next((p.parent for p in short.parents if p.name == '.claude'), short.parent)
    for task in FIRST:                                    # seed 42 of the first settings was run in the main checkout
        f = main / 'experiments/runs/ws_routing_42' / task / 'test.csv'
        if f.exists():
            put(f'{task}_{FIRST[task]}', 'WS-option', 200, 42, f.read_text(), 'cost')
    for z in sorted((short / 'runs_ws_paper' / 'kaggle').glob('*/results.zip')):      # seeds 42-46 of the paper's cells
        with zipfile.ZipFile(z) as f:
            for name in f.namelist():
                m = re.search(r'(?:^|/)(aim|rpp)_ws_T(\d+)_K(\d+)_s(\d+)/WS-option_n(\d+)\.csv$', name)
                if m and int(m[5]) == NODES[m[1]]:
                    put(f'{m[1]}_T{m[2]}_K{m[3]}', 'WS-option', 200, m[4], f.read(name).decode(), 'reward')
    for f in (short / 'runs_ws_paper' / 'config_check').glob('chk_rpp_it100_*/WS-option_n100.csv'):
        m = re.fullmatch(r'chk_rpp_it100_T(\d+)_K(\d+)_s(\d+)', f.parent.name)
        if m:
            put(f'rpp_T{m[1]}_K{m[2]}', 'WS-option', 2000, m[3], f.read_text(), 'reward')
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--long', required=True, type=Path)
    ap.add_argument('--short', required=True, type=Path)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    print('new files unpacked:', collect(a.long.resolve()))
    data = load(a.long.resolve(), a.short.resolve())
    columns = [(m, e) for m in METHODS[:3] for e in (200, 2000)] + [('INTACT', 200)]
    columns += sorted({k[1:] for k in data} - set(columns))
    lines = ['| cell | ' + ' | '.join(f'{m}, {e:,}' for m, e in columns) + ' |', '|' + '---|' * (len(columns) + 1)]
    missing = defaultdict(int)
    for cell in sorted({k[0] for k in data}, key=lambda c: (('aim', 'rpp', 'dsirp', 'ddwp').index(c[0]), tuple(map(str, c[1:])))):
        counts, texts = {data[(cell, *c)][s][1] for c in columns if (cell, *c) in data for s in data[(cell, *c)]}, []
        if len(cell) == 4 and cell[1] not in (100, 200, 500) or len(counts) != 1:
            print('test sets differ, left out:', cell, counts)
            continue
        for c in columns:
            v = [x[0] for x in data.get((cell, *c), {}).values()]
            missing[c] += 10 - len(v)
            seeds = '' if len(v) == 10 else f' ({len(v)} seeds)'
            digits = 2 if len(cell) == 4 else 0
            texts.append(f'{np.mean(v):,.{digits}f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:,.{digits}f}{seeds}' if v else '—')
        name = f'{cell[0].upper()} n={cell[1]} ({cell[2]}, {cell[3]})' if len(cell) == 4 else f'{cell[0].upper()} {cell[1]}'
        lines.append(f'| {name} | ' + ' | '.join(texts) + ' |')
    print('\n'.join(lines))
    print('runs still missing:', {f'{m} {e}': n for (m, e), n in missing.items() if n})
    if a.out:
        a.out.write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
