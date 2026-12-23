"""Matched timing intervention on new ER500 AIM episodes. Read-only import of user's worktree."""
import csv
import hashlib
import json
import os
from pathlib import Path
from multiprocessing import Pool
from time import perf_counter
import sys

for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get('PROPHET_SRC', HERE.parent / '.claude' / 'worktrees' /
                            'ssco-intact-combination-8d0a2d' / 'experiments')).resolve()
sys.path.insert(0, str(SOURCE))
import prophet_unlearned as p

OUT = HERE / 'runs' / 'prophet_audit'
N, K, T, M = 500, 50, 10, 64
# Rounded mean schedule of the pilot medoid+SAA, adjusted to spend exactly 50.
FIXED = [5, 6, 6, 7, 7, 5, 5, 3, 3, 3]
assert sum(FIXED) == K


class Coins:
    """Same uniform per (graph, day, bank, scenario, original edge) across policies."""
    def __init__(self, inst, status, index, t, vote):
        self.inst = inst
        st = np.asarray(status)
        self.valid = (st[inst.src] != 2) & (st[inst.dst] == 0)
        self.index, self.t, self.vote = index, t, vote

    def random(self, shape):
        assert shape[1] == self.valid.sum()
        def bank(flag):
            rng = np.random.default_rng([96312, self.index, self.t, int(flag)])
            return rng.random((M, len(self.valid)))[:, self.valid]
        if shape[0] == M:
            return bank(self.vote)
        assert shape[0] == 2 * M and not self.vote
        return np.concatenate([bank(False), bank(True)])


def play(index, name, plan=None):
    inst = p.instance(N, 750000 + index, 850000 + index)
    sim = p.Sim(inst, T, K)
    actions, spread, count = [], 0, 0
    start = perf_counter()
    for t in range(T):
        r = T - t
        if name == 'adaptive':
            b = 0
            if sim.budget_r:
                b = len(p.consensus_action(sim, t, M, Coins(inst, sim.status, index, t, True),
                                           .3, .2, True))
                count += M
        else:
            b = plan[t]
        a = []
        if b:
            cands = [v for v, s in enumerate(sim.status) if s == 0]
            m = 2 * M if name == 'equal128' else M
            reaches, bases = p.sample_scenarios(inst, sim.status, r, m,
                                                Coins(inst, sim.status, index, t, False))
            count += m
            a = p.saa_greedy(cands, reaches, bases, b)
        assert len(a) == b <= sim.budget_r
        sim.budget_r -= len(a)
        spread += sim.step(a)
        actions.append(a)
    assert sim.budget_r == 0 and spread == sum(s != 0 for s in sim.status)
    return dict(pair=index//2, graph=750000+index, edge=850000+index, model=name,
                spread=spread, scenarios=count, seconds=perf_counter()-start,
                schedule=[len(a) for a in actions], actions=actions)


def pair(i):
    a, b = play(i, 'adaptive'), play(i+1, 'adaptive')
    rows = [a, b]
    for j, donor in [(i, b), (i+1, a)]:
        rows += [play(j, 'swapped', donor['schedule']), play(j, 'fixed64', FIXED),
                 play(j, 'equal64', [5]*T), play(j, 'equal128', [5]*T)]
    return rows


def write(name, rows):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    print('source', p.__file__, 'sha256', hashlib.sha256(Path(p.__file__).read_bytes()).hexdigest(),
          flush=True)
    start = perf_counter()
    rows = []
    with Pool(5) as pool:
        for i, batch in enumerate(pool.imap(pair, range(0, 100, 2)), 1):
            rows.extend(batch)
            if i % 5 == 0:
                print(2*i, 'graphs', round(perf_counter()-start, 1), 'seconds', flush=True)
                write('episodes.csv', rows)
    assert len(rows) == 500
    for model in ['adaptive', 'swapped', 'fixed64', 'equal64', 'equal128']:
        rs = [r for r in rows if r['model'] == model]
        print(model, *(round(np.mean([r[k] for r in rs]), 3)
                        for k in ['spread', 'scenarios', 'seconds']),
              np.mean([r['schedule'] for r in rs], axis=0))
    print('DONE', flush=True)


if __name__ == '__main__':
    main()

