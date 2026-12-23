"""Schedule x ranking for many episodes at once (matrix form of env.py; check_env compares the two).
python sweep.py <network> <alpha>"""
import sys
import numpy as np
from env import Env, load
from isi_rules import Rules, size

SCHED = ('even', 'frac:.2', 'frac:.3', 'frac:.5', 'frac:.7', 'front')

def coins(g, seeds, T, alpha, c, start=.25, survey=10):
    """The same coins as Env.reset."""
    out = []
    for s in seeds:
        rng = np.random.default_rng(s); x = np.zeros(g.n, bool); x[rng.permutation(g.n)[:int(start * g.n)]] = True
        out.append((x, rng.random((survey + T, len(g.src))) < alpha, rng.random((survey + T, g.n)) < c))
    return [np.stack(v) for v in zip(*out)]

class Batch:
    def __init__(self, g, coin, T, K, alpha, c, survey=10):
        self.g, self.A, self.T, self.K, self.alpha, self.c, self.survey = g, g.dense(), T, K, alpha, c, survey
        self.x0, self.catch, self.heal = coin
        x, b = self.x0.copy(), np.full(self.x0.shape, .5)
        for r in range(survey):
            x, b = self.advance(x, b, np.zeros_like(x), r)
        self.start = x, b
    def advance(self, x, b, scr, r):
        g = self.g
        live = self.catch[:, r] & x[:, g.src]
        hit = np.zeros(x.shape, bool); row, e = np.nonzero(live); hit[row, g.dst[e]] = True
        rec = x & self.heal[:, r]
        y = (1 - self.c) * b / ((1 - b) + (1 - self.c) * b)
        y = np.where(scr, 0., np.where(rec, 1., y))
        nb = y + (1 - y) * (1 - np.exp(np.log1p(-self.alpha * y) @ self.A)); nb[rec] = 0
        return (x & ~rec) | (hit & ~x), nb
    def run(self, plan, score):
        """plan(day, left) -> screenings today; score(b, day, x) -> (S, n).  Infections per episode."""
        x, b = self.start; left, tot = self.K, 0
        for t in range(self.T):
            k = min(plan(t, left), self.g.n); left -= k
            scr = np.zeros(x.shape, bool)
            if k:
                np.put_along_axis(scr, np.argsort(-score(b, t, x), axis=1, kind='stable')[:, :k], True, 1)
            x = x & ~scr; tot = tot + x.sum(1); x, b = self.advance(x, b, scr, self.survey + t)
        return tot

if __name__ == '__main__':
    name, alpha, T, c = sys.argv[1], float(sys.argv[2]), 10, .1
    g = load(name); rules = Rules(g, alpha, c, T); coin = coins(g, range(400000, 400060), T, alpha, c)
    rk = dict(random=lambda b, t, x: np.random.default_rng(t).random(b.shape), degree=lambda b, t, x: g.deg + 1e-3 * b, belief=lambda b, t, x: b,
              remedy=lambda b, t, x: rules.reach[T - t] * b, truth=lambda b, t, x: x * rules.reach[T - t])
    for share in (.025, .05, .1):
        K = int(share * 10 * g.n); B = Batch(g, coin, T, K, alpha, c)
        print(f'{name} alpha {alpha} K {K}: none {B.run(lambda t, l: 0, None).mean():.0f}')
        for k, f in rk.items():
            print(f'   {k:7s}', ' '.join(f'{s} {B.run(lambda t, l: size(s, l, T - t), f).mean():.0f}' for s in SCHED))
