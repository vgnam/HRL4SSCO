#!/usr/bin/env python
"""INTACT-RL against INTACT (same seeds), its base rule, the online teacher and the control rules, on the same test instances.

    python compare_rl.py --rl ../runs_rl/main --baselines <.../runs_baselines>

`diff` is INTACT-RL minus the other method, averaged over the training seeds first, +- the standard error over
the test instances.  For DSIRP and DDWP lower is better.
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def scores(path):
    with open(path) as f:
        return np.array([float(r['score']) for r in csv.DictReader(f)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rl', required=True)
    ap.add_argument('--baselines', required=True)
    a = ap.parse_args()
    root = Path(a.baselines)
    old = {p.parent.name: p.parent for pat in ('kaggle_unpacked/*/intact/*/result.json', 'intact/*/result.json') for p in root.glob(pat)}
    cells = defaultdict(dict)
    for p in Path(a.rl).glob('*/result.json'):
        cell, init, seed = re.fullmatch(r'(.+)_(warm|none)_s(\d+)', p.parent.name).groups()
        cells[cell, init][int(seed)] = p.parent
    for (cell, init), runs in sorted(cells.items()):
        seeds = sorted(runs)
        rl = np.array([scores(runs[s] / 'episodes.csv') for s in seeds])
        info = [json.loads((runs[s] / 'result.json').read_text()) for s in seeds]
        per_seed = rl.mean(1)
        print(f'\n{cell}, start {init}, {len(seeds)} seeds: INTACT-RL {per_seed.mean():.2f} (seeds {np.round(per_seed, 2).tolist()}), '
              f'kept updates {[i["train"]["kept"] for i in info]}')
        others = {'INTACT, same seeds': np.array([scores(old[f'{cell}_s{s}'] / 'episodes.csv') for s in seeds]),
                  'its base rule': np.array([scores(old[f'{cell}_s{s}'] / 'base_episodes.csv') for s in seeds]),
                  'online teacher': np.array([scores(old[f'{cell}_s{s}'] / 'teacher_episodes.csv') for s in seeds])}
        m = re.fullmatch(r'(aim|rpp)(\d*)_(T\d+_K\d+)', cell)
        folder = f'{m[1]}_{m[3]}_n{m[2] or 200}' if m else cell
        for f in sorted((root / 'intact_controls' / folder).glob('*/episodes.csv')):
            others['control ' + f.parent.name] = scores(f)[None]
        for name, o in others.items():
            if o.shape[1] != rl.shape[1]:
                continue
            d = rl.mean(0) - o.mean(0)
            extra = f'  seeds ahead {int((per_seed > o.mean(1)).sum())}/{len(seeds)}' if len(o) == len(seeds) else ''
            print(f'   {name:22s} {o.mean():9.2f}   diff {d.mean():+8.2f} +- {d.std(ddof=1) / len(d) ** 0.5:.2f}{extra}')


if __name__ == '__main__':
    main()
