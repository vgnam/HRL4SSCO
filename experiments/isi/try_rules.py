"""Rules on training-like seeds.  python try_rules.py paper | budget"""
import sys
from multiprocessing import Pool
import numpy as np
from env import Env, load
from isi_rules import Rules, RANKINGS

def cell(a):
    name, T, K, alpha, c, ranking, schedule, seeds = a
    g = load(name); env = Env(g, T, K, alpha, c); rules = Rules(g, alpha, c, T); out = []
    for s in seeds:
        rng = np.random.default_rng([s, 1]); env.reset(s); tot = 0
        while not env.done():
            tot += env.step(rules.act(ranking, schedule, env, rng) if ranking else [])
        out.append(g.n * T - tot)
    return float(np.mean(out))

if __name__ == '__main__':
    S = range(400000, 400040)
    with Pool(6) as p:
        if sys.argv[1] == 'paper':
            print('infections prevented, 20% of the people per round, T = 10, alpha = c = 0.1 (paper: hospital 144 150 151 150 156; india 605 470 420 636 890; face 809 843 745 1057 1297)')
            for name in ('hospital', 'india', 'face'):
                n = load(name).n; K = 10 * int(.2 * n)
                r = p.map(cell, [(name, 10, K, .1, .1, k, 'even', S) for k in (None,) + RANKINGS])
                print(name, 'none', r[0], dict(zip(RANKINGS, [round(r[0] - x, 1) for x in r[1:]])))
        else:
            scheds = ['even', 'frac:.2', 'frac:.3', 'frac:.5', 'frac:.7', 'front']
            jobs, keys = [], []
            for name in ('hospital', 'india', 'face'):
                n = load(name).n
                for alpha in (.03, .1):
                    for share in (.025, .05, .1):
                        K = int(share * 10 * n)
                        for rk in ('belief', 'remedy'):
                            for sc in scheds:
                                keys.append((name, alpha, K, rk, sc)); jobs.append((name, 10, K, alpha, .1, rk, sc, S))
                        keys.append((name, alpha, K, None, 'none')); jobs.append((name, 10, K, alpha, .1, None, 'even', S))
            res = dict(zip(keys, p.map(cell, jobs)))
            for name, alpha, K in dict.fromkeys(k[:3] for k in keys):
                print(f'{name} alpha {alpha} K {K}: none {res[name, alpha, K, None, "none"]:.0f}')
                for rk in ('belief', 'remedy'):
                    print('   ', rk, ' '.join(f'{sc} {res[name, alpha, K, rk, sc]:.0f}' for sc in scheds))
