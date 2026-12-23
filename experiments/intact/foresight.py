#!/usr/bin/env python
"""The seeding policies of Tong et al., "Time-constrained Adaptive Influence Maximization" (arXiv 2001.01742, the source of
WS-option's T, K and budget rules), on the AIM test graphs of this project.  Nothing is learned.

    python foresight.py --T 10 --K 20 --n 200 --policies SOF FF:0.5 static:1 --out experiments/runs_foresight/test
    python foresight.py ... --graphs val --n-test 30        (fresh graphs, to choose the threshold of FF)

State (U, t, k): who is inactive / active / removed, t diffusion rounds left, k seeds left.
g(U, S, t)   expected number of activated nodes t rounds after seeding S in U; estimated with reverse reachable sets.
Greedy(U, t, b)   b seeds, one after the other by the largest gain in g.  Every policy picks its nodes with it.

SOF        Policy 4 / Alg. 3: for every i = 0..k, seed the first i greedy nodes, simulate one round, seed the other k - i
           greedily and take the spread after the t - 1 rounds that are left; average over L simulations; play the best i.
FF:theta   Policy 5 / Alg. 4: go through the greedy nodes and stop at the first with alpha Ma + (1 - alpha) Mt < theta,
           alpha = 1 - 1/t.  Ma = gain of v on top of the nodes already taken / gain of v alone.  Mt = share of the spread of
           v that is lost when it is seeded one round later (simulated after the t rounds of the nodes already taken).
static:k   Policy 1, k-filter uniform pattern: floor(K/d) seeds every k rounds, d = floor(T/k), the rest on the last day.
even       ceil(budget left / days left) seeds a day (the `even` rule of controls.py with this Greedy).
greedy     Policy 2: one seed when the cascade has died out, otherwise wait; everything on the last day.
nonad      everything on day one.

All policies spend what is left on the last day, as every other method here does.

Two things the paper leaves open.  The simulations of the different i share their random numbers, so their comparison is
less noisy; and the spread in SOF is measured on other reverse sets than the ones the greedy nodes were chosen on, because
measuring on the same ones overrates the seeds that are kept for later.
"""
import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'flat_dqn')]

U64 = np.uint64


@njit(inline='always')
def coin(a, b, c):
    """A number in [0, 1) that depends only on (a, b, c): splitmix64."""
    x = U64(a) * U64(0x9E3779B97F4A7C15) + U64(b)
    x = (x ^ (x >> U64(30))) * U64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> U64(27))) * U64(0x94D049BB133111EB)
    x = (x ^ (x >> U64(31))) + U64(c) * U64(0xD1B54A32D192ED03)
    x = (x ^ (x >> U64(30))) * U64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> U64(27))) * U64(0x94D049BB133111EB)
    return float((x ^ (x >> U64(31))) >> U64(11)) / 9007199254740992.0


@njit(cache=True)
def reverse_set(root, j, status, seeded, depth, ip, ii, seed, stamp, mark, queue):
    """Inactive nodes that would reach `root` within `depth` rounds in random world j; size -1 if an active or seeded one does."""
    if seeded[root]:
        return -1
    queue[0], m, start = root, 1, 0
    stamp[root] = mark
    for _ in range(depth):
        end = m
        for q in range(start, end):
            v = queue[q]
            a, b = ip[v], ip[v + 1]
            p = 1.0 / max(b - a, 1)
            for e in range(a, b):
                u = ii[e]
                if status[u] == 2 or stamp[u] == mark or coin(seed, j, e) >= p:
                    continue
                if status[u] == 1 or seeded[u]:
                    return -1
                stamp[u] = mark
                queue[m] = u
                m += 1
        start = end
        if start == m:
            break
    return m


@njit(cache=True)
def spread(status, seeded, depth, per, ip, ii, seed):
    """g(U, S, depth) for the seeds marked in `seeded`; every inactive node is the root of `per` sets."""
    n = len(status)
    stamp, queue, mark, hit, gone = np.zeros(n, np.int64), np.empty(n, np.int64), 0, 0, 0
    for r in range(n):
        if status[r] != 0:
            gone += 1
            continue
        for w in range(per):
            mark += 1
            if reverse_set(r, w, status, seeded, depth, ip, ii, seed, stamp, mark, queue) < 0:
                hit += 1
    return gone + hit / per


@njit(cache=True)
def collect(status, depth, per, ip, ii, seed):
    """Reverse sets not reached by the nodes that are active already, and for every node the sets it is in."""
    n = len(status)
    stamp, queue, mark = np.zeros(n, np.int64), np.empty(n, np.int64), 0
    none = np.zeros(n, np.bool_)
    ptr, m = np.zeros(n * per + 1, np.int64), 0
    nodes, size = np.empty(8 * n * per + n, np.int32), 0
    for r in range(n):
        if status[r] != 0:
            continue
        for w in range(per):
            mark += 1
            s = reverse_set(r, w, status, none, depth, ip, ii, seed, stamp, mark, queue)
            if s < 0:
                continue
            if size + s > len(nodes):
                more = np.empty(2 * len(nodes) + s, np.int32)
                more[:size] = nodes[:size]
                nodes = more
            for q in range(s):
                nodes[size + q] = queue[q]
            size += s
            m += 1
            ptr[m] = size
    count = np.zeros(n, np.int64)
    for q in range(size):
        count[nodes[q]] += 1
    at = np.zeros(n + 1, np.int64)
    for v in range(n):
        at[v + 1] = at[v] + count[v]
    fill, sets = at[:-1].copy(), np.empty(size, np.int32)
    for s in range(m):
        for q in range(ptr[s], ptr[s + 1]):
            v = nodes[q]
            sets[fill[v]] = s
            fill[v] += 1
    return ptr[:m + 1], nodes[:size], at, sets, count


@njit(cache=True)
def cover(v, ptr, nodes, at, sets, count, done):
    for q in range(at[v], at[v + 1]):
        s = sets[q]
        if not done[s]:
            done[s] = True
            for x in range(ptr[s], ptr[s + 1]):
                count[nodes[x]] -= 1


@njit(cache=True)
def greedy(status, depth, b, per, ip, ii, seed):
    n = len(status)
    ptr, nodes, at, sets, count = collect(status, depth, per, ip, ii, seed)
    done, taken, out = np.zeros(len(ptr) - 1, np.bool_), np.zeros(n, np.bool_), np.empty(b, np.int64)
    for i in range(b):
        best, arg = -1, -1
        for v in range(n):
            if status[v] == 0 and not taken[v] and count[v] > best:
                best, arg = count[v], v
        if arg < 0:
            return out[:i]
        out[i] = arg
        taken[arg] = True
        cover(arg, ptr, nodes, at, sets, count, done)
    return out


@njit(cache=True)
def one_round(status, seeds, op, oi, oprob, seed, j):
    """The status after `seeds` are activated and every active node has tried its neighbours once."""
    new = status.copy()
    for s in seeds:
        new[s] = 1
    now = new.copy()
    for u in range(len(status)):
        if now[u] == 1:
            new[u] = 2
            for e in range(op[u], op[u + 1]):
                if now[oi[e]] == 0 and coin(seed, j, e) < oprob[e]:
                    new[oi[e]] = 1
    return new


@njit(cache=True)
def sof_values(status, t, order, L, per, ip, ii, op, oi, oprob, seed):
    """beta(U, k, t, i) for i = 0..k, one row per simulation."""
    k, n = len(order), len(status)
    out = np.empty((L, k + 1))
    for l in range(L):
        for i in range(k + 1):
            after = one_round(status, order[:i], op, oi, oprob, seed, l)
            seeded = np.zeros(n, np.bool_)
            if i < k:
                for v in greedy(after, t - 1, k - i, per, ip, ii, seed + 1 + 2 * l):
                    seeded[v] = True
            out[l, i] = spread(after, seeded, t - 1, per, ip, ii, seed + 2 + 2 * l)
    return out


@njit(cache=True)
def gain_kept(status, t, order, per, ip, ii, seed):
    """Ma for every node of the greedy order, given the ones before it."""
    ptr, nodes, at, sets, count = collect(status, t, per, ip, ii, seed)
    alone, done, out = count.copy(), np.zeros(len(ptr) - 1, np.bool_), np.empty(len(order))
    for i in range(len(order)):
        v = order[i]
        out[i] = count[v] / max(alone[v], 1)
        cover(v, ptr, nodes, at, sets, count, done)
    return out


@njit(cache=True)
def loss_of_waiting(status, t, chosen, v, L, op, oi, oprob, seed):
    """Mt: simulate the nodes already taken for t rounds, then add v; share of h(t) that needs the t-th round."""
    if t == 1:
        return 1.0                                     # nothing can be seeded after the last round (as the paper states)
    last = total = 0.0
    n = len(status)
    front, nxt = np.empty(n, np.int64), np.empty(n, np.int64)
    for l in range(L):
        st = status.copy()
        for s in chosen:
            st[s] = 1
        m = 0
        for u in range(n):
            if st[u] == 1:
                front[m] = u
                m += 1
        got = 0
        for r in range(2 * t):
            if r == t:                                 # U*: from here on v spreads too, and the active nodes of U* go on
                got = 0
                if st[v] == 0:
                    st[v] = 1
                    front[m] = v
                    m += 1
                    got = 1
            c = 0
            for q in range(m):
                st[front[q]] = 2
            for q in range(m):
                u = front[q]
                for e in range(op[u], op[u + 1]):
                    if st[oi[e]] == 0 and coin(seed, l, e) < oprob[e]:
                        st[oi[e]] = 1
                        nxt[c] = oi[e]
                        c += 1
            front, nxt, m = nxt, front, c
            if r >= t:
                got += c
                if r == 2 * t - 1:
                    last += c
        total += got
    return last / total if total > 0 else 0.0


class Net:
    def __init__(self, n, edges):
        e = np.asarray(edges, np.int64).reshape(-1, 2)
        self.n = n
        a, b = np.lexsort((e[:, 1], e[:, 0])), np.lexsort((e[:, 0], e[:, 1]))
        ptr = lambda x: np.concatenate([[0], np.cumsum(np.bincount(x, minlength=n))]).astype(np.int64)
        self.op, self.oi, self.ip, self.ii = ptr(e[:, 0]), e[a, 1], ptr(e[:, 1]), e[b, 0]
        self.oprob = 1.0 / np.maximum(np.diff(self.ip), 1)[self.oi]


class Policy:
    def __init__(self, name, L=50, L_ff=500, per=5, per_order=100):
        self.name, _, x = name.partition(':')
        self.x = float(x) if x else None
        self.L, self.L_ff, self.per, self.per_order = L, L_ff, per, per_order

    def pattern(self, day, T, K):
        gap = int(self.x)
        d = T // gap
        return K // d if day % gap == 0 and day // gap < d else 0

    def act(self, net, status, day, T, k, K, seed):
        """Seeds of today."""
        t, k = T - day, int(min(k, (status == 0).sum()))
        if k == 0:
            return []
        order = lambda b: greedy(status, t, b, self.per_order, net.ip, net.ii, seed)
        if t == 1 or self.name == 'nonad':
            return order(k).tolist()
        if self.name == 'even':
            return order(-(-k // t)).tolist()
        if self.name == 'static':
            return order(min(k, self.pattern(day, T, K))).tolist()
        if self.name == 'greedy':
            return [] if (status == 1).any() else order(1).tolist()
        o = order(k)
        if self.name == 'SOF':
            v = sof_values(status, t, o, self.L, self.per, net.ip, net.ii, net.op, net.oi, net.oprob, seed + 1000).mean(0)
            return o[:int(np.argmax(v))].tolist()
        if self.name == 'FF':
            alpha, ma = 1 - 1 / t, gain_kept(status, t, o, self.per_order, net.ip, net.ii, seed + 1000)
            for i in range(k):
                if alpha * ma[i] + 1 - alpha < self.x:         # rejected whatever Mt is
                    return o[:i].tolist()
                mt = loss_of_waiting(status, t, o[:i], o[i], self.L_ff, net.op, net.oi, net.oprob, seed + 2000 + i)
                if alpha * ma[i] + (1 - alpha) * mt < self.x:
                    return o[:i].tolist()
            return o.tolist()
        raise ValueError(self.name)


def worlds(a):
    """(what identifies the episode, graph, coin of every edge) - `test` are the test episodes of every other method."""
    import networkx as nx
    import random
    first = dict(test=(700000, 800000), val=(1700000, 1800000))[a['graphs']]
    for i in range(a['n_test']):
        g = nx.erdos_renyi_graph(a['n'], 0.01, directed=True, seed=first[0] + i)
        r = random.Random(first[1] + i)
        live = [[v for v in g[u] if r.random() < 1 / g.in_degree(v)] for u in range(a['n'])]      # flat_dqn/tasks.py, test_set
        yield dict(n=a['n'], graph_seed=first[0] + i, edge_seed=first[1] + i), g, live


def episode(net, live, policy, T, K, seed):
    """IM/Env.py: seeds and active nodes fire once, then are removed; the score counts every node that left `inactive`."""
    status, left, days, total = np.zeros(net.n, np.int64), K, [], 0
    for day in range(T):
        seeds = [int(v) for v in policy.act(net, status, day, T, left, K, seed + 10000 * day)]
        assert len(set(seeds)) == len(seeds) <= left and (status[seeds] == 0).all()
        now = set(np.flatnonzero(status == 1).tolist()) | set(seeds)
        status[seeds] = 1
        hit = {v for u in now for v in live[u] if status[v] == 0}
        status[list(now)] = 2
        status[list(hit)] = 1
        total += len(seeds) + len(hit)
        left -= len(seeds)
        days.append(seeds)
    return dict(score=float(total), unspent=left, budgets=[len(d) for d in days], actions=days)


def work(job):
    a, part, parts = job
    rows = []
    for i, (meta, g, live) in enumerate(worlds(a)):
        if i % parts != part:
            continue
        net = Net(a['n'], list(g.edges()))
        for name in a['policies']:
            policy = Policy(name, a['L'], a['L_ff'], a['per'], a['per_order'])
            for s in range(a['seeds']):
                t0 = time.perf_counter()
                r = episode(net, live, policy, a['T'], a['K'], 1 + 10_000_000 * (1000 * s + i))
                rows.append(dict(policy=name, run=s, **meta, **r, seconds=time.perf_counter() - t0))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--T', type=int, required=True)
    ap.add_argument('--K', type=int, required=True)
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--policies', nargs='+', default=['SOF'])
    ap.add_argument('--graphs', default='test', choices=('test', 'val'))
    ap.add_argument('--n-test', type=int, default=100)
    ap.add_argument('--seeds', type=int, default=1, help='runs of every policy on every graph (its simulations differ)')
    ap.add_argument('--L', type=int, default=50, help='simulations per estimate in SOF (50 in the paper)')
    ap.add_argument('--L-ff', type=int, default=500, help='simulations per estimate in FF (500 in the paper)')
    ap.add_argument('--per', type=int, default=5, help='reverse sets per node inside a simulation of SOF')
    ap.add_argument('--per-order', type=int, default=100, help='reverse sets per node for the greedy order of the day')
    ap.add_argument('--procs', type=int, default=6)
    ap.add_argument('--out', required=True)
    a = vars(ap.parse_args())
    cell, t0 = f"aim_T{a['T']}_K{a['K']}_n{a['n']}", time.perf_counter()
    with Pool(a['procs']) as pool:
        parts = 4 * a['procs']
        rows = [r for part in pool.imap_unordered(work, [(a, p, parts) for p in range(parts)]) for r in part]
    summary = {}
    for name in a['policies']:
        mine = sorted((r for r in rows if r['policy'] == name), key=lambda r: (r['run'], r['graph_seed']))
        folder = Path(a['out']) / cell / name.replace(':', '_')
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / 'episodes.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(mine[0]))
            w.writeheader()
            w.writerows([{k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()} for r in mine])
        summary[name] = dict(score=float(np.mean([r['score'] for r in mine])), episodes=len(mine),
                             seconds=float(np.mean([r['seconds'] for r in mine])),
                             budgets=np.mean([r['budgets'] for r in mine], axis=0).round(2).tolist(),
                             unspent=int(max(r['unspent'] for r in mine)))
        (folder / 'result.json').write_text(json.dumps(dict(cell=cell, policy=name, **summary[name],
                                                            settings={k: a[k] for k in ('graphs', 'seeds', 'L', 'L_ff', 'per', 'per_order')}), indent=1))
        print(cell, a['graphs'], f"{name:9s} {summary[name]['score']:7.2f}  {summary[name]['seconds']:6.2f}s/ep  {summary[name]['budgets']}", flush=True)
    print(f'{time.perf_counter() - t0:.0f}s')


if __name__ == '__main__':
    main()
