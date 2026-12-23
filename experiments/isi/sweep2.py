"""When does the split of the budget over the rounds matter?  Outbreak variants, all policies on the same coins.
python sweep2.py <network>"""
import sys
import numpy as np
from env import load
from isi_rules import Rules

def run(g, A, reach, S, T, K, alpha, c, start, eps, survey, policy, seed=1):
    rng = np.random.default_rng(seed); n = g.n
    x = rng.random((S, n)).argsort(1) < max(1, int(round(start * n)))
    b = np.full((S, n), max(1, round(start * n)) / n)
    left, tot, used = np.full(S, K), np.zeros(S), np.zeros((T, S))
    for r in range(survey + T):
        catch, heal, imp = rng.random((S, len(g.src))) < alpha, rng.random((S, n)) < c, rng.random((S, n)) < eps
        t = r - survey; scr = np.zeros((S, n), bool)
        if t >= 0 and policy:
            sched, rank = policy
            s = b * reach[T - t] if rank == 'remedy' else b
            days = T - t
            if t == T - 1: k = left.copy()
            elif sched == 'even': k = np.ceil(left / days).astype(int)
            elif sched == 'front': k = left.copy()
            elif sched[0] == 'w': k = left.copy() if t >= int(sched[1:]) else np.zeros(S, int)
            elif sched[0] == 'f': k = np.round(float(sched[1:]) * left).astype(int)
            else: k = np.minimum(left, (b > float(sched[1:])).sum(1))
            k = np.minimum(k, n)
            pos = np.empty((S, n), int); np.put_along_axis(pos, np.argsort(-s, 1, kind='stable'), np.arange(n)[None].repeat(S, 0), 1)
            scr = pos < k[:, None]; left = left - k; used[t] = k
        x = x & ~scr
        if t >= 0: tot += x.sum(1)
        live = catch & x[:, g.src]; hit = imp.copy(); row, e = np.nonzero(live); hit[row, g.dst[e]] = True
        rec = x & heal
        y = np.where(scr, 0., np.where(rec, 1., (1 - c) * b / ((1 - b) + (1 - c) * b)))
        nb = y + (1 - y) * (1 - (1 - eps) * np.exp(np.log1p(-alpha * y) @ A)); nb[rec] = 0
        x, b = (x & ~rec) | (hit & ~x), nb
    return tot, used.mean(1)

if __name__ == '__main__':
    name = sys.argv[1]; g = load(name); A = g.dense(); lam = np.linalg.eigvalsh(A)[-1]; S = 60
    pol = ['even', 'front', 'w1', 'w2', 'w4', 'w6', 'f.2', 'f.3', 'f.5', 't.1', 't.2', 't.3', 't.5']
    for T in (10, 20):
      for c in (.1, .3):
        for R in (1.5, 3):                                  # alpha = R c / lambda: R times the epidemic threshold
          alpha = R * c / lam; reach = Rules(g, alpha, c, T).reach
          for start, eps in ((.02, 0), (.05, 0), (.02, .005), (.05, .01)):
            for share in (.25, .5):
              K = int(share * g.n)
              none = run(g, A, reach, S, T, K, alpha, c, start, eps, 0, None)[0].mean()
              res = {(p, rk): run(g, A, reach, S, T, K, alpha, c, start, eps, 0, (p, rk))[0] for p in pol for rk in ('belief', 'remedy')}
              m = {k: v.mean() for k, v in res.items()}; best = min(m, key=m.get)
              part = lambda p: min(m[p, 'belief'], m[p, 'remedy'])
              print(f'{name} T{T} c{c} R{R} start{start} import{eps} K{K}: none {none:.0f} even {part("even"):.0f} front {part("front"):.0f} best {best[0]}-{best[1]} {m[best]:.0f} | thr {min(part(p) for p in pol if p[0]=="t"):.0f} wait {min(part(p) for p in pol if p[0]=="w"):.0f} frac {min(part(p) for p in pol if p[0]=="f" and p!="front"):.0f}', flush=True)
