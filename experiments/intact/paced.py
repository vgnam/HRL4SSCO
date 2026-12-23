#!/usr/bin/env python
"""Play the rule `paced` of rpp.py (visit cities while a visit still pays) on the RPP test maps, without training INTACT.

    python paced.py --T 10 --K 40 --n 200 --out experiments/runs_k40/controls

main.py writes the same episodes as base_episodes.csv; this is for settings where INTACT itself was not run.

--slack 1 (default) is `paced` itself: at most ceil(budget left / days left) + 1 visits a day.
--slack 0 is the even split: at most ceil(budget left / days left) visits a day; written as `even`.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'flat_dqn')]

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--T', type=int, required=True)
    ap.add_argument('--K', type=int, required=True)
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--n-test', type=int, default=100)
    ap.add_argument('--slack', type=int, default=1)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import rpp
    from rpp import RPP
    from run import find_root
    problem, rows = RPP(find_root('rpp', ''), T=a.T, K=a.K, n=a.n, n_test=a.n_test), []
    problem.base, name = 'paced', {1: 'paced', 0: 'even'}.get(a.slack, f'slack{a.slack}')

    class Quota:                                          # greedy_day takes ceil(budget / days) + 1; shift it by slack - 1
        def __getattr__(self, k):
            return getattr(math, k)

        def ceil(self, x):
            return math.ceil(x) - 1 + a.slack
    rpp.math = Quota()
    for meta, world in problem.test_worlds():
        world.reset()
        while not world.done():
            s = world.state()
            world.play(s.base_action() if s.hi > 0 else [])
        rows.append(dict(meta, **{k: json.dumps(v, default=int) if isinstance(v, (list, dict)) else v for k, v in world.report().items()}))
    folder = Path(a.out) / f'rpp_T{a.T}_K{a.K}_n{a.n}' / name
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / 'episodes.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{name} n={a.n} T={a.T} K={a.K}: {np.mean([float(r["score"]) for r in rows]):.4f} on {len(rows)} maps')
