#!/usr/bin/env python
"""AIM with hidden spread probabilities: how much does greedy seeding lose when it does not know them?  Nothing is learned.

    python hidden.py --T 10 --K 20 --out <folder>          (n = 200 Erdos-Renyi graphs, edge probability 0.01, as in AIM)

Every episode draws its own edge probabilities from a prior.  After every round the policy sees which nodes are active
(node-level feedback, as in AIM), never which edge did it.

Dynamics (prior)
  strength   p_uv = min(1, c / indegree v), one hidden c ~ U(0.2, 2) for the whole network
  sender     5 visible groups; p_uv = s[group u], s ~ Beta(.5, .5)
  pairs      5 visible groups; p_uv = W[group u, group v], W ~ Beta(.5, .5): 25 hidden numbers
  features   4 visible features per node; p_uv = sigmoid(-0.5 + a x_u + b x_v), a, b ~ N(0, 1): 8 hidden numbers
  node       p_uv = q[u], q ~ Beta(.5, .5) for every node, nothing visible: a node fires once, so nothing can be learned

What greedy believes
  truth      the real probabilities (not available to anybody; the ceiling for this way of choosing nodes)
  bayes      the posterior given everything seen so far (elliptical slice sampling, 64 chains, exact likelihood; weighting
             draws of the prior is not enough, 1-2 of 4,000 survive); nodes maximise the spread averaged over the posterior
  prior      the prior, never updated
  wrong      1 / indegree, the usual AIM assumption
  degree     no spread model: most inactive successors
Schedules    even, static:2, static:5, nonad (foresight.py) and probe:q = q seeds today, nothing tomorrow, then even
"""
import argparse
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(v, '1')
import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foresight import coin, cover  # noqa: E402

DYNAMICS = ('strength', 'sender', 'pairs', 'features', 'node')
BELIEFS = ('truth', 'bayes', 'prior', 'wrong', 'degree')
SCHEDULES = ('even', 'static:2', 'static:5', 'nonad', 'probe:2', 'probe:5')


@njit(cache=True)
def greedy(status, depth, b, per, ip, ii, P, sel, seed):
    """foresight.greedy with edge probabilities P[draw, edge]; reverse set number i uses draw sel[i % len(sel)]."""
    n = len(status)
    stamp, queue, mark = np.zeros(n, np.int64), np.empty(n, np.int64), 0
    ptr, m = np.zeros(n * per + 1, np.int64), 0
    nodes, size = np.empty(8 * n * per + n, np.int32), 0
    for r in range(n):
        if status[r] != 0:
            continue
        for w in range(per):
            mark += 1
            p = P[sel[(r * per + w) % len(sel)]]
            queue[0], c, start, bad = r, 1, 0, False
            stamp[r] = mark
            for _ in range(depth):
                end = c
                for q in range(start, end):
                    v = queue[q]
                    for e in range(ip[v], ip[v + 1]):
                        u = ii[e]
                        if status[u] == 2 or stamp[u] == mark or coin(seed, w, e) >= p[e]:
                            continue
                        if status[u] == 1:
                            bad = True
                            break
                        stamp[u] = mark
                        queue[c] = u
                        c += 1
                    if bad:
                        break
                if bad or end == c:
                    break
                start = end
            if bad:
                continue
            if size + c > len(nodes):
                more = np.empty(2 * len(nodes) + c, np.int32)
                more[:size] = nodes[:size]
                nodes = more
            for q in range(c):
                nodes[size + q] = queue[q]
            size += c
            m += 1
            ptr[m] = size
    ptr, nodes = ptr[:m + 1], nodes[:size]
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
    done, taken, out = np.zeros(m, np.bool_), np.zeros(n, np.bool_), np.empty(b, np.int64)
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


class Net:
    """Edges sorted by target, as foresight.Net."""

    def __init__(self, n, edges):
        e = np.asarray(edges, np.int64).reshape(-1, 2)
        e = e[np.lexsort((e[:, 0], e[:, 1]))]
        self.n, self.src, self.dst, self.ii = n, e[:, 0], e[:, 1], e[:, 0]
        self.ip = np.concatenate([[0], np.cumsum(np.bincount(e[:, 1], minlength=n))]).astype(np.int64)
        self.indeg = np.maximum(np.diff(self.ip), 1)


def look(dyn, net, rng):
    """What everybody can see about the nodes."""
    return rng.integers(5, size=net.n) if dyn in ('sender', 'pairs') else rng.normal(size=(net.n, 4)) if dyn == 'features' else None


DIM = dict(strength=1, sender=5, pairs=25, features=8)
KIND = dict(strength=0, sender=1, pairs=1, features=2)


def design(dyn, net, seen):
    """What the hidden numbers z ~ N(0, 1) need to give the edge probabilities: (group of the edge, features of the edge)."""
    u, v, none = net.src, net.dst, np.zeros((len(net.src), 1))
    if dyn == 'strength':
        return np.zeros(len(u), np.int64), 1.0 / net.indeg[v][:, None]
    if dyn == 'sender':
        return seen[u], none
    if dyn == 'pairs':
        return 5 * seen[u] + seen[v], none
    return np.zeros(len(u), np.int64), np.hstack([seen[u], seen[v]])


@njit(cache=True)
def edge_probs(kind, z, grp, x, edges, out):
    if kind == 0:
        c = .2 + 1.8 * .5 * (1 + math.erf(z[0] / math.sqrt(2)))
        for i in range(len(edges)):
            out[i] = min(1.0, c * x[edges[i], 0])
    elif kind == 1:                                        # Beta(.5, .5) = sin^2(pi/2 * uniform)
        s = np.empty(len(z))
        for j in range(len(z)):
            s[j] = math.sin(math.pi / 4 * (1 + math.erf(z[j] / math.sqrt(2)))) ** 2
        for i in range(len(edges)):
            out[i] = s[grp[edges[i]]]
    else:
        for i in range(len(edges)):
            y = -.5
            for j in range(len(z)):
                y += x[edges[i], j] * z[j]
            out[i] = 1 / (1 + math.exp(-y))


@njit(cache=True)
def history_loglik(kind, z, grp, x, edges, ptr, hit, buf):
    edge_probs(kind, z, grp, x, edges, buf)
    total = 0.0
    for g in range(len(hit)):
        miss = 1.0
        for i in range(ptr[g], ptr[g + 1]):
            miss *= 1 - min(max(buf[i], 1e-9), 1 - 1e-9)
        total += math.log(1 - miss) if hit[g] else math.log(miss)
    return total


@njit(cache=True)
def slice_sample(kind, Z, grp, x, edges, ptr, hit, sweeps, keep, seed):
    """Elliptical slice sampling; Z (chains, dim) is moved in place, the last `keep` states 5 sweeps apart are returned."""
    np.random.seed(seed)
    m, d = Z.shape
    out, buf, new = np.empty((m * keep, d)), np.empty(len(edges)), np.empty(d)
    for c in range(m):
        z = Z[c].copy()
        ll = history_loglik(kind, z, grp, x, edges, ptr, hit, buf)
        for s in range(sweeps):
            nu = np.empty(d)
            for j in range(d):
                nu[j] = np.random.normal()
            y = ll + math.log(1 - np.random.random())
            th = 2 * math.pi * np.random.random()
            lo, hi = th - 2 * math.pi, th
            while True:
                for j in range(d):
                    new[j] = z[j] * math.cos(th) + nu[j] * math.sin(th)
                l2 = history_loglik(kind, new, grp, x, edges, ptr, hit, buf)
                if l2 >= y or hi - lo < 1e-9:
                    break
                if th < 0:
                    lo = th
                else:
                    hi = th
                th = lo + (hi - lo) * np.random.random()
            if l2 >= y:
                z[:], ll = new, l2
            back = sweeps - 1 - s
            if back % 5 == 0 and back // 5 < keep:
                out[c * keep + back // 5] = z
        Z[c] = z
    return out


@njit(cache=True)
def all_probs(kind, Z, grp, x):
    m, edges = len(grp), np.arange(len(grp))
    P, buf = np.empty((len(Z), m), np.float32), np.empty(m)
    for c in range(len(Z)):
        edge_probs(kind, Z[c], grp, x, edges, buf)
        P[c] = buf
    return P


class Posterior:
    def __init__(self, dyn, net, seen, seed, chains=64, sweeps=30, keep=4):
        self.kind, (self.grp, self.x), self.net = KIND[dyn], design(dyn, net, seen), net
        self.rng, self.sweeps, self.keep = np.random.default_rng([seed, 7]), sweeps, keep
        self.Z = self.rng.normal(size=(chains, DIM[dyn]))
        self.edges, self.sizes, self.hit = [], [], []
        self.draws = None

    def see(self, before, now, after):
        """One round: `now` fired; nodes that were inactive and not seeded were hit or not."""
        net = self.net
        e = np.flatnonzero(now[net.src] & (before[net.dst] == 0) & ~now[net.dst])
        if len(e):
            d, size = np.unique(net.dst[e], return_counts=True)      # sorted, so the edges into one node are neighbours
            self.edges.append(e), self.sizes.append(size), self.hit.append(after[d] == 1)
            self.draws = None

    def probs(self):
        if not self.edges:
            return all_probs(self.kind, self.rng.normal(size=(256, self.Z.shape[1])), self.grp, self.x)
        if self.draws is None:
            ptr = np.r_[0, np.cumsum(np.concatenate(self.sizes))].astype(np.int64)
            self.draws = slice_sample(self.kind, self.Z, self.grp, self.x, np.concatenate(self.edges), ptr, np.concatenate(self.hit),
                                      self.sweeps, self.keep, int(self.rng.integers(1 << 31)))
        return all_probs(self.kind, self.draws, self.grp, self.x)


def draw(dyn, net, seen, rng, m):
    """m draws of the prior: edge probabilities (m, edges)."""
    if dyn == 'node':
        return rng.beta(.5, .5, size=(m, net.n))[:, net.src].astype(np.float32)
    return all_probs(KIND[dyn], rng.normal(size=(m, DIM[dyn])), *design(dyn, net, seen))


def seeds_today(name, day, T, k, K):
    name, _, x = name.partition(':')
    t = T - day
    if t == 1 or name == 'nonad':
        return k
    if name == 'even' or name == 'probe' and day >= 2:
        return -(-k // t)
    if name == 'probe':
        return min(k, int(x)) if day == 0 else 0
    gap = int(x)
    d = T // gap
    return min(k, K // d) if day % gap == 0 and day // gap < d else 0


def episode(net, truth, coins, belief, schedule, T, K, seed, P=None, per=100, post=None):
    status, left, total = np.zeros(net.n, np.int64), K, 0
    live = coins < truth
    for day in range(T):
        b = int(min(seeds_today(schedule, day, T, left, K), (status == 0).sum()))
        if not b:
            seeds = np.empty(0, np.int64)
        elif belief == 'degree':
            free = np.flatnonzero(status == 0)
            deg = np.bincount(net.src[status[net.dst] == 0], minlength=net.n)
            seeds = free[np.argsort(-deg[free], kind='stable')[:b]]
        else:
            if belief == 'bayes':
                P = post.probs()
            sel = np.arange(len(P))
            seeds = greedy(status, T - day, b, per, net.ip, net.ii, P, sel, seed + 10000 * day)
        before = status.copy()
        now = status == 1
        now[seeds] = True
        hit = np.zeros(net.n, bool)
        hit[net.dst[live & now[net.src]]] = True
        hit &= (before == 0) & ~now
        status[now], status[hit] = 2, 1
        if belief == 'bayes':
            post.see(before, now, status)
        total += len(seeds) + int(hit.sum())
        left -= len(seeds)
    assert left == 0 or (status == 0).sum() == 0
    return total


def world(dyn, first, i, n, m):
    import networkx as nx
    rng = np.random.default_rng([first, i, DYNAMICS.index(dyn)])
    net = Net(n, list(nx.erdos_renyi_graph(n, 0.01, directed=True, seed=first + i).edges()))
    seen = look(dyn, net, rng)
    truth = draw(dyn, net, seen, rng, 1)
    return net, truth, rng.random(len(net.src)), draw(dyn, net, seen, rng, m), seen


def work(job):
    a, dyn, first, i = job
    net, truth, coins, P, seen = world(dyn, first, i, a['n'], a['draws'])
    wrong = (1 / net.indeg[net.dst]).astype(np.float32)[None]
    out = np.full((len(BELIEFS), len(SCHEDULES)), np.nan)
    for x, belief in enumerate(BELIEFS):
        for y, schedule in enumerate(SCHEDULES):
            use = dict(truth=truth, bayes=P, prior=P, wrong=wrong, degree=None)[belief]
            learns = belief == 'bayes' and dyn != 'node'
            out[x, y] = episode(net, truth[0], coins, 'prior' if belief == 'bayes' and not learns else belief, schedule, a['T'], a['K'],
                                1 + 1_000_000 * i, use, post=Posterior(dyn, net, seen, i) if learns else None)
    return dyn, first, i, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in dict(T=10, K=20, n=200, draws=1009, test=300, val=100, procs=8).items():
        ap.add_argument('--' + k, type=int, default=v)
    ap.add_argument('--dynamics', nargs='+', default=list(DYNAMICS))
    ap.add_argument('--out', required=True)
    a = vars(ap.parse_args())
    t0 = time.perf_counter()
    jobs = [(a, d, f, i) for d in a['dynamics'] for f, c in ((3_000_000, a['val']), (4_000_000, a['test'])) for i in range(c)]
    res = {}
    with Pool(a['procs']) as pool:
        for d, f, i, o in pool.imap_unordered(work, jobs, chunksize=4):
            res.setdefault((d, f), {})[i] = o
    Path(a['out']).mkdir(parents=True, exist_ok=True)
    print(f"T={a['T']} K={a['K']} n={a['n']}: activated nodes, higher is better; schedule chosen on {a['val']} other networks; {a['test']} test networks")
    for d in a['dynamics']:
        val, test = (np.stack([res[d, f][i] for i in sorted(res[d, f])]) for f in (3_000_000, 4_000_000))
        np.savez_compressed(Path(a['out']) / f"{d}_T{a['T']}_K{a['K']}.npz", val=val, test=test, beliefs=BELIEFS, schedules=SCHEDULES)
        pick = val.mean(0).argmax(1)
        s = {b: test[:, x, pick[x]] for x, b in enumerate(BELIEFS)}
        print(d)
        for x, b in enumerate(BELIEFS):
            gap = s[b] - s['bayes']
            print(f"   {b:7s} {s[b].mean():7.2f}  minus bayes {gap.mean():+6.2f} +- {gap.std(ddof=1) / len(gap) ** .5:.2f} ({100 * gap.mean() / s['bayes'].mean():+5.1f}%)  {SCHEDULES[pick[x]]:9s} all: "
                  + ' '.join(f'{v:.1f}' for v in test[:, x].mean(0)))
    print(f'{time.perf_counter() - t0:.0f}s')


if __name__ == '__main__':
    main()
