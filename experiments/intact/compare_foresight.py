"""SOF and FF (foresight.py) next to the learned methods and the rules on the same 100 AIM test graphs.

    python compare_foresight.py --controls <folder of controls.py results> [--choose]

--choose prints, for every cell, the policy settings with the best mean on the fresh graphs (runs_foresight/val).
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

HERE = Path(__file__).resolve().parent.parent
CELLS = [(200, 10, 10), (200, 10, 20), (200, 10, 30), (200, 10, 40), (200, 20, 10),
         (500, 10, 25), (500, 10, 50), (500, 20, 10), (500, 20, 25)]


def graphs(text, n):
    """graph -> score (mean over the runs in the file)."""
    out = defaultdict(list)
    rows = [r for r in csv.DictReader(io.StringIO(text)) if int(r.get('n', n)) == n]
    for i, r in enumerate(rows):
        key = int(r['graph_seed']) if 'graph_seed' in r else 700000 + i
        out[key].append(float(r['score'] if 'score' in r else r['reward']))
    return {k: float(np.mean(v)) for k, v in out.items()}


def learned():
    data = defaultdict(dict)                              # (cell, method) -> seed -> {graph: score}
    want = {'intact_rl_e2000': 'INTACT-RL', 'flat_dqn_e2000_u4': 'flat DQN', 'ws_paper_e2000': 'WS-option'}

    def put(path, text):
        m = re.search(r'(intact_rl_e2000|flat_dqn_e2000_u4|ws_paper_e2000)/aim(\d*)(?:_ws)?_T(\d+)_K(\d+)_s(\d+)/(episodes|WS-option_n\d+)\.csv$', path)
        if m:
            n = int(m[2] or 200)
            data[(n, int(m[3]), int(m[4])), want[m[1]]].setdefault(int(m[5]), graphs(text, n))
    for d in want:
        for f in (HERE / 'runs_long/results' / d).glob('aim*/*.csv'):
            put(f.as_posix(), f.read_text())
    for z in (HERE / 'runs_k40/kaggle').glob('*/results.zip'):
        with zipfile.ZipFile(z) as f:
            for name in f.namelist():
                if 'aim' in name and name.endswith('.csv'):
                    put(name, f.read(name).decode())
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--controls', default='')
    ap.add_argument('--choose', action='store_true')
    ap.add_argument('--runs', default=str(HERE / 'runs_foresight'))
    a = ap.parse_args()
    runs = Path(a.runs)
    name = lambda c: f'aim_T{c[1]}_K{c[2]}_n{c[0]}'
    if a.choose:
        for c in CELLS:
            s = {f.parent.name: json.loads(f.read_text())['score'] for f in (runs / 'val' / name(c)).glob('*/result.json')}
            ff = {k: v for k, v in s.items() if k.startswith('FF')}
            st = {k: v for k, v in s.items() if k.startswith('static')}
            if ff:
                print(name(c), max(ff, key=ff.get), max(st, key=st.get), {k: round(v, 1) for k, v in sorted(s.items())})
        return
    data = learned()
    for c in CELLS:
        table = {m: data[c, m] for m in ('INTACT-RL', 'flat DQN', 'WS-option')}
        for f in sorted((runs / 'test' / name(c)).glob('*/episodes.csv')):
            table[f.parent.name] = {0: graphs(f.read_text(), c[0])}
        for root in (Path(a.controls), HERE / 'runs_k40/controls'):
            for f in sorted((root / name(c)).glob('*/episodes.csv')) if str(root) != '.' else ():
                table['rule ' + f.parent.name] = {0: graphs(f.read_text(), c[0])}
        print(f'\n{name(c)}')
        ids = range(700000, 700100)
        mean = {m: np.array([np.mean([s[g] for s in runs_.values()]) for g in ids]) for m, runs_ in table.items() if runs_}
        for m, v in sorted(mean.items(), key=lambda x: -x[1].mean()):
            d = v - mean['INTACT-RL']
            seeds = [np.mean([s[g] for g in ids]) for s in table[m].values()]
            spread = f'seeds {len(seeds):2d} sd {np.std(seeds, ddof=1):5.2f}' if len(seeds) > 1 else ''
            print(f'  {m:16s} {v.mean():7.2f}   minus INTACT-RL {d.mean():+7.2f} +- {1.96 * d.std(ddof=1) / 10:.2f}   {spread}')


if __name__ == '__main__':
    main()
