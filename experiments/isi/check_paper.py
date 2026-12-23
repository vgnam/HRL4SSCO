"""Table 1 of the REMEDY paper with the paper's own timing: the screened still infect others in that round and
are susceptible at the next one.  python check_paper.py"""
from multiprocessing import Pool
import numpy as np
from env import load
from isi_rules import Rules
PAPER = dict(hospital=(144, 150, 151, 150, 156), india=(605, 470, 420, 636, 890), face=(809, 843, 745, 1057, 1297))
KINDS = ('random', 'degree', 'eigenvalue', 'belief', 'remedy')

def episode(g, rules, kind, seed, alpha=.1, c=.1, T=10, survey=10):
    rng = np.random.default_rng(seed); n = g.n; k = int(.2 * n); A = g.dense()
    sick = np.zeros(n, bool); sick[rng.permutation(n)[:int(.25 * n)]] = True
    b, tot = np.full(n, .5), 0
    for t in range(survey + T):
        heal = sick & (rng.random(n) < c)
        catch = rng.random(len(g.src)) < alpha
        hit = np.zeros(n, bool); hit[g.dst[catch & sick[g.src]]] = True
        x = np.where(heal, 1., (1 - c) * b / ((1 - b) + (1 - c) * b))
        p = 1 - np.exp(g.spread(np.log1p(-alpha * x)))
        act = np.zeros(n, bool)
        if t >= survey and kind != 'none':
            left = survey + T - t
            s = dict(random=lambda: rng.random(n), degree=lambda: g.deg, eigenvalue=lambda: rules.eigen, belief=lambda: np.where(heal, 0, x),
                     remedy=lambda: rules.reach[left] * np.where(heal, 0, (alpha * A + np.eye(n)) @ x))[kind]()
            act[np.argsort(-np.asarray(s, float), kind='stable')[:k]] = True
        off = heal | act
        sick = (sick | hit) & ~off
        b = np.where(off, 0, x + (1 - x) * p)
        if t >= survey: tot += int(sick.sum())
    return tot

def cell(a):
    g = load(a[0]); r = Rules(g, .1, .1, 10)
    return np.mean([episode(g, r, a[1], s) for s in range(60)])

if __name__ == '__main__':
    with Pool(6) as p:
        for name in PAPER:
            r = p.map(cell, [(name, k) for k in ('none',) + KINDS])
            print(name, ' '.join(f'{k} {r[0] - x:.0f} (paper {q})' for k, x, q in zip(KINDS, r[1:], PAPER[name])))
