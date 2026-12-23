"""Checks of foresight.py against exact enumeration on small graphs, and of its episodes against IM/Env.py.

    python check_foresight.py
"""
import itertools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'flat_dqn')]
import foresight as F  # noqa: E402


def rounds(net, edges, status, seeds, live, t):
    st = list(status)
    for s in seeds:
        st[s] = 1
    for _ in range(t):
        now = [u for u in range(net.n) if st[u] == 1]
        hit = {v for (u, v), on in zip(edges, live) if on and st[u] == 1 and st[v] == 0}
        for u in now:
            st[u] = 2
        for v in hit:
            st[v] = 1
    return st


def exact(net, edges, status, f):
    """Expectation of f(live) over every outcome of the edges that can still fire."""
    p = [1 / (net.ip[v + 1] - net.ip[v]) for _, v in edges]
    can = [status[u] != 2 and status[v] == 0 for u, v in edges]
    total = 0.0
    for live in itertools.product(*[((0, 1) if c else (0,)) for c in can]):
        w = 1.0
        for on, q, c in zip(live, p, can):
            w *= (q if on else 1 - q) if c else 1.0
        if w:
            total += w * f(live)
    return total


def main():
    rng, worst = np.random.default_rng(0), {}

    def note(name, a, b):
        worst[name] = max(worst.get(name, 0.0), abs(a - b))
    for trial in range(12):
        n = 7
        pairs = [(u, v) for u in range(n) for v in range(n) if u != v]
        edges = sorted(pairs[i] for i in rng.choice(len(pairs), 10, replace=False))
        net = F.Net(n, edges)
        status = np.zeros(n, np.int64)
        status[rng.integers(n)], status[rng.integers(n)] = 1, 2
        free, t = np.flatnonzero(status == 0), int(rng.integers(2, 5))
        g = lambda st, S, t: exact(net, edges, st, lambda live: sum(x > 0 for x in rounds(net, edges, st, S, live, t)))
        mask = lambda S: np.isin(np.arange(n), S)
        S = free[:2].tolist()
        note('g', g(status, S, t), F.spread(status, mask(S), t, 40000, net.ip, net.ii, 5))
        # greedy: the exact gain of every pick is the largest one, up to the noise of ties
        order = F.greedy(status, t, 3, 40000, net.ip, net.ii, 9).tolist()
        for i, v in enumerate(order):
            vals = {u: g(status, order[:i] + [u], t) for u in free if u not in order[:i]}
            note('greedy pick', max(vals.values()), vals[v])
        # Ma
        ma, zero = F.gain_kept(status, t, np.array(order), 40000, net.ip, net.ii, 11), g(status, [], t)
        for i, v in enumerate(order):
            note('Ma', (g(status, order[:i + 1], t) - g(status, order[:i], t)) / (g(status, [v], t) - zero), ma[i])

        # Mt: v is added t rounds after the first node; h(r) = E g(U*, v, r) - |A(U*)|
        def h(r):
            def f(live):
                st = rounds(net, edges, status, order[:1], live, t)
                return sum(x > 0 for x in rounds(net, edges, st, [order[1]] if st[order[1]] == 0 else [], live, r)) - sum(x > 0 for x in st)
            return exact(net, edges, status, f)
        if h(t) > 1e-9:
            note('Mt', (h(t) - h(t - 1)) / h(t), F.loss_of_waiting(status, t, np.array(order[:1]), order[1], 200000, net.op, net.oi, net.oprob, 3))
        # beta(U, k, t, i) with k = 3: enumerate the round, then exact greedy and exact g
        got, p = F.sof_values(status, t, np.array(order), 4000, 60, net.ip, net.ii, net.op, net.oi, net.oprob, 17).mean(0), None
        for i in range(4):
            seen = {}

            def f(live):
                key = tuple(rounds(net, edges, status, order[:i], live, 1))
                if key not in seen:
                    st, S = np.array(key), []
                    for _ in range(min(3 - i, int((st == 0).sum()))):
                        S.append(max((u for u in range(n) if st[u] == 0 and u not in S), key=lambda u: g(st, S + [u], t - 1)))
                    seen[key] = g(st, S, t - 1)
                return seen[key]
            if trial < 5:
                note('beta', exact(net, edges, status, f), got[i])
    for k, v in worst.items():
        print(f'largest error of {k:12s} {v:.4f}')
    assert worst['g'] < .03 and worst['greedy pick'] < .03 and worst['Ma'] < .02 and worst['Mt'] < .01 and worst['beta'] < .08, worst

    # the same test episodes and the same score as IM/Env.py
    from aim import AIM
    from run import find_root
    a = dict(graphs='test', n_test=4, n=200)
    for (meta, world), (mine, graph, live) in zip(AIM(find_root('aim', ''), T=10, K=20, n=200, n_test=4).test_worlds(), F.worlds(a)):
        assert mine == meta and [sorted(x) for x in world.env.live] == [sorted(x) for x in live]
        net = F.Net(200, list(graph.edges()))
        for name in ('even', 'static:2', 'greedy', 'nonad', 'FF:0.6', 'SOF'):
            r = F.episode(net, live, F.Policy(name, L=4), 10, 20, 7)
            world.reset()
            for day in r['actions']:
                world.play(day)
            rep = world.report()
            assert rep['score'] == r['score'] and rep['violations'] == 0 and rep['unspent'] == r['unspent'] == 0, (name, rep, r)
    print('episodes equal to IM/Env.py')


if __name__ == '__main__':
    main()
