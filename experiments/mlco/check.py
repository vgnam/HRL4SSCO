#!/usr/bin/env python
"""Checks of the ML-CO re-implementation.

    python check.py published <InferOpt_DSIRP>    the model and cost stored in the authors' repository
    python check.py cpctsp                        our CPCTSP solver against the MILP of pctsp.jl (HiGHS)
    python check.py irp                           our IRP solver against the MILP of sirp_solver.jl (HiGHS)
"""
import json
import sys
import time
from pathlib import Path

import highspy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'flat_dqn')]
import dsirp_gen  # noqa: E402
import solvers as S  # noqa: E402


def cycles(edges, nodes):
    """Connected components of the chosen edges, for the lazy subtour cuts."""
    left, out = set(nodes), []
    near = {v: [] for v in nodes}
    for a, b in edges:
        near[a].append(b), near[b].append(a)
    while left:
        todo, part = [left.pop()], set()
        while todo:
            v = todo.pop()
            part.add(v)
            todo += [w for w in near[v] if w not in part]
        left -= part
        out.append(part)
    return out


def model(limit):
    h = highspy.Highs()
    h.setOptionValue('output_flag', False), h.setOptionValue('threads', 1), h.setOptionValue('mip_rel_gap', 1e-6)
    h.setOptionValue('time_limit', float(limit))
    return h


def binary(h, cost, integer=True, ub=1.0):
    j = h.getNumCol()
    h.addCol(cost, 0.0, ub, 0, [], [])
    if integer:
        h.changeColIntegrality(j, highspy.HighsVarType.kInteger)
    return j




def solve(h, x, ys, limit):
    """Solve and cut subtours until none is left.  x[t][(a, b)] edge columns, ys[t][i] visit columns.  Returns the bound's status."""
    end = time.time() + limit
    while True:
        h.setOptionValue('time_limit', max(1.0, end - time.time()) + h.getRunTime())
        h.run()
        done = h.getModelStatus() == highspy.HighsModelStatus.kOptimal
        v = h.getSolution().col_value
        cut = False
        for t in range(len(x)):
            on = {e: v[c] for e, c in x[t].items() if v[c] > 0.5}
            nodes = {0} | {i for i, c in ys[t].items() if v[c] > 0.5}
            if len(nodes) == 1:
                continue
            for part in cycles(on, nodes):
                if 0 in part:
                    continue
                for tt in range(len(x)):                   # valid in every period
                    cols = [c for (a, b), c in x[tt].items() if a in part and b in part]
                    for k in part:
                        rest = [ys[tt][i] for i in part if i != k]
                        h.addRow(-highspy.kHighsInf, 0.0, len(cols) + len(rest), cols + rest, [1.0] * len(cols) + [-1.0] * len(rest))
                cut = True
        if not cut or time.time() > end:
            return done and not cut, h.getInfo().objective_function_value, h.getInfo().mip_dual_bound, v


def cpctsp_milp(theta, load, cap, dist, limit=60):
    n, h = len(theta), model(limit)
    y = {i: binary(h, -float(theta[i - 1])) for i in range(1, n + 1)}
    x = {(a, b): binary(h, float(dist[a, b]), ub=2.0 if a == 0 else 1.0) for a in range(n + 1) for b in range(a + 1, n + 1)}
    used = binary(h, 0.0)
    h.addRow(-highspy.kHighsInf, float(cap), n, list(y.values()), [float(v) for v in load])
    for i in range(1, n + 1):
        cols = [c for e, c in x.items() if i in e]
        h.addRow(0.0, 0.0, len(cols) + 1, cols + [y[i]], [1.0] * len(cols) + [-2.0])
        h.addRow(-highspy.kHighsInf, 0.0, 2, [y[i], used], [1.0, -1.0])
    cols = [c for e, c in x.items() if 0 in e]
    h.addRow(0.0, 0.0, len(cols) + 1, cols + [used], [1.0] * len(cols) + [-2.0])
    ok, value, bound, v = solve(h, [x], [y], limit)
    return ok, -value, -bound, [i - 1 for i in y if v[y[i]] > 0.5]


def irp_milp(inv, top, demand, hold, pen, cap, dist, limit=60):
    """The optimum of sirp_solver.jl from a tighter model: one binary per customer and delivery plan, one per period and set of customers."""
    n, H = demand.shape
    table, h = S.tour_table(dist).astype(float), model(limit)
    member = [[s for s in range(1 << n) if s >> i & 1] for i in range(n)]
    z = [[binary(h, table[s], integer=False) for s in range(1 << n)] for _ in range(H)]
    for t in range(H):
        h.addRow(1.0, 1.0, 1 << n, z[t], [1.0] * (1 << n))
    loads = [([], []) for _ in range(H)]
    for i in range(n):
        cols, by_day = [], [[] for _ in range(H)]
        for a in range(1 << H):
            s, c, q = float(inv[i]), 0.0, [0.0] * H
            for t in range(H):
                if a >> t & 1:
                    q[t], s = top[i] - s, float(top[i])
                s -= demand[i, t]
                if s < 0:
                    c, s = c - s * pen[i], 0.0
                c += s * hold[i]
            j = binary(h, float(c))
            cols.append(j)
            for t in range(H):
                if a >> t & 1:
                    by_day[t].append(j), loads[t][0].append(j), loads[t][1].append(float(q[t]))
        h.addRow(1.0, 1.0, len(cols), cols, [1.0] * len(cols))
        for t in range(H):
            h.addRow(0.0, 0.0, len(by_day[t]) + len(member[i]), by_day[t] + [z[t][s] for s in member[i]], [1.0] * len(by_day[t]) + [-1.0] * len(member[i]))
    for t in range(H):
        h.addRow(-highspy.kHighsInf, float(cap), len(loads[t][0]), *loads[t])
    h.run()
    return h.getModelStatus() == highspy.HighsModelStatus.kOptimal, h.getInfo().objective_function_value, h.getInfo().mip_dual_bound


def tour_of(d, n):
    """Tour length of a set of customers: exact up to 20, the router of the test environment above (up to 3% too long)."""
    if n <= 20:
        table = S.tour_table(d['dist'])
        return lambda ids: float(table[sum(1 << int(i) for i in ids)])
    route = dsirp_gen.router(d['dist'])
    return lambda ids: route(frozenset((np.asarray(ids) + 1).tolist()))[0]


def states(n, count, seed):
    """Instances with random stock levels and demands drawn from the past."""
    rng, items = np.random.default_rng(seed), dsirp_gen.instances(n)
    for _ in range(count):
        d = items[int(rng.integers(len(items)))]
        inv = d['maximum'] * rng.uniform(0, 1, n) ** 1.5
        demand = np.take_along_axis(d['hist'], rng.integers(0, d['hist'].shape[1], (n, 6)), axis=1)
        yield rng, d, inv, demand


def one_cpctsp(args):
    n, seed = args
    rng, d, inv, _ = next(states(n, 1, seed))
    short = np.maximum(d['hist'] - inv[:, None], 0).mean(1) * d['penalty']
    theta, load = short * rng.uniform(0.3, 2) + rng.normal(0, 60, n), d['maximum'] - inv
    ok, value, bound, _ = cpctsp_milp(theta, load, d['cap'], d['dist'], 40)
    out = [n, ok, value, bound]
    for kicks in (0, 5, 20, 100):
        seed_ = np.array([99], np.uint64)
        S.cpctsp_search(theta, load, d['cap'], d['dist'], 1, seed_)
        t = time.perf_counter()
        for _ in range(20):
            got = S.cpctsp_search(theta, load, d['cap'], d['dist'], kicks, np.array([99], np.uint64))
        out += [got[1], (time.perf_counter() - t) / 20 * 1000]
        tour = tour_of(d, n)(np.flatnonzero(got[0]))
        assert load[got[0]].sum() <= d['cap'] + 1e-6 and theta[got[0]].sum() - tour >= got[1] - (1e-3 if n <= 20 else 0.03 * tour)
    if n <= 20:
        table = S.tour_table(d['dist'])
        value, weight = np.zeros((2, len(table))), np.zeros(len(table))
        t = time.perf_counter()
        S.cpctsp_exact(theta, load, d['cap'], table, value, weight)
        t = time.perf_counter()
        for _ in range(5):
            e = S.cpctsp_exact(theta, load, d['cap'], table, value, weight)
        out += [e[1], (time.perf_counter() - t) / 5 * 1000]
    return out


def one_irp(args):
    n, seed, limit = args
    rng, d, inv, demand = next(states(n, 1, seed))
    a = (inv, d['maximum'], demand, d['hold'], d['penalty'], float(d['cap']), d['dist'])
    if limit:
        ok, value, bound = irp_milp(*a, limit)
    else:                                                  # no proof at this size: the best of long searches
        ok, value = True, min(S.irp(*a, 60000 // n, np.array([70 + k], np.uint64))[1] for k in range(4))
        bound = value
    out = [n, ok, value, bound]
    S.irp(*a, 2, np.array([7], np.uint64))
    tour = tour_of(d, n)
    for rounds in (100, 300, 1000, 3000):
        t = time.perf_counter()
        plan, cost = S.irp(*a, rounds, np.array([7], np.uint64))
        out += [cost, (time.perf_counter() - t) * 1000]
        slow = S.irp_cost(plan, *a[:6], tour)
        assert slow <= cost + (1e-3 if n <= 20 else 0.02 * cost), (slow, cost)
    return out


def main():
    from concurrent.futures import ProcessPoolExecutor
    what = sys.argv[1]
    if what in ('cpctsp', 'irp'):
        if what == 'cpctsp':
            jobs, f = [(n, s) for n in (10, 20, 50) for s in range(8)], one_cpctsp
        else:
            jobs, f = [(10, s, 80) for s in range(12)] + [(n, s, 0) for n in (20, 50) for s in range(6)], one_irp
        with ProcessPoolExecutor(4) as ex:
            rows = list(ex.map(f, jobs))
        for n in sorted({r[0] for r in rows}):
            g = [r for r in rows if r[0] == n]
            print(f'{n} customers: ' + ('reference is the best of four long searches of our own solver' if what == 'irp' and n > 10 else f'{sum(r[1] for r in g)}/{len(g)} proven optimal by HiGHS'))
            for name, k in zip(('0 kicks', '5 kicks', '20 kicks', '100 kicks', 'exact') if what == 'cpctsp' else ('100 rounds', '300 rounds', '1000 rounds', '3000 rounds'), range(4, 99, 2)):
                if k >= len(g[0]):
                    continue
                sign = 1 if what == 'cpctsp' else -1
                gap = [100 * sign * (r[2] - r[k]) / max(1.0, abs(r[2])) for r in g if r[1]]
                bound = [100 * sign * (r[3] - r[k]) / max(1.0, abs(r[3])) for r in g if not r[1]]
                print(f'   {name:12s} below the optimum: mean {np.mean(gap) if gap else float("nan"):.3f}%, worst {np.max(gap) if gap else float("nan"):.3f}%'
                      + (f'; against the bound of the unsolved ones: mean {np.mean(bound):.2f}%' if bound else '') + f'; {np.mean([r[k + 1] for r in g]):.2f} ms')
    else:
        import mlco
        mlco.check_published(Path(sys.argv[2]))


if __name__ == '__main__':
    main()
