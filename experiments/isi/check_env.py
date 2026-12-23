"""Checks of the environment: python check_env.py"""
import numpy as np
from env import Env, Graph, load, step_belief
from isi_rules import Rules, RANKINGS

for name, n in (('hospital', 75), ('india', 202), ('face', 410)):
    g = load(name)
    lam = np.linalg.eigvalsh(g.dense())[-1]
    print(f'{name}: {g.n} people, {len(g.src) // 2} contacts, mean degree {g.deg.mean():.2f}, 1/lambda {1 / lam:.3f}')
    assert g.n == n
# belief against the exact posterior on a 4-person path, one round from an independent prior
g, alpha, c = Graph(4, [(0, 1), (1, 2), (2, 3)]), 0.3, 0.2
rng, prior = np.random.default_rng(0), np.array([.5, .2, .7, .4])
N = 400000
x = rng.random((N, 4)) < prior
x[:, 1] = False                                            # person 1 is screened
catch = rng.random((N, len(g.src))) < alpha
hit = np.zeros((N, 4), bool)
for k, (u, v) in enumerate(zip(g.src, g.dst)):
    hit[:, v] |= catch[:, k] & x[:, u]
rec = x & (rng.random((N, 4)) < c)
nxt = (x & ~rec) | (hit & ~x)
seen = np.array([False, False, True, False])
keep = (rec == seen).all(1)
exact = nxt[keep].mean(0)
mine = step_belief(g, prior, np.array([False, True, False, False]), seen, alpha, c)
print('belief, simulated posterior', exact.round(3), 'formula', mine.round(3))
assert np.abs(exact - mine).max() < 0.01
# same seed, same world; screening everybody ends the disease; doing nothing never beats it
env = Env(load('india'), T=10, K=202)
env.reset(3); a = [env.step([]) for _ in range(10)]
env.reset(3); b = [env.step([]) for _ in range(10)]
env.reset(3); d = [env.step(np.arange(202))] + [env.step([]) for _ in range(9)]
assert a == b and d == [202] * 10 and sum(a) < sum(d)
# calibration of the belief over whole episodes
bs, ys = [], []
for s in range(200):
    env.reset(s)
    bs.append(env.belief.copy()); ys.append(env.infected.copy())
bs, ys = np.concatenate(bs), np.concatenate(ys)
for lo in np.arange(0, 1, .2):
    m = (bs >= lo) & (bs < lo + .2)
    if m.sum() > 100:
        print(f'belief {lo:.1f}-{lo + .2:.1f}: mean belief {bs[m].mean():.2f}, truly infected {ys[m].mean():.2f} ({m.sum()})')
print('ok')
