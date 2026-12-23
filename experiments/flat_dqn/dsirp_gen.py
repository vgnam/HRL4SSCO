#!/usr/bin/env python
"""DSIRP instances with more than 10 customers.

The released benchmark (InferOpt_DSIRP; Greif et al., arXiv 2402.04463) has 10 customers in every
instance, so larger ones are drawn here.  They are NOT part of the published benchmark.

    python dsirp_gen.py --check              # statistics next to the released files, and the tour check
    python dsirp_gen.py --dump DIR --n 20    # write the 30 instances of one size as JSON

An instance is a dict with the fields of tmp/ws_dsirp_data/*.json, the export experiments/ws_routing
reads, and there are 10 instances of each of the three families of that export (bimodal, contextual,
normal), in the order of its file names.

Taken from Appendix A of the paper and confirmed on the 30 released instances:
  * depot and customers at integer coordinates in [0, 500]^2, Euclidean distances;
  * holding cost ~ U[0.02, 0.10], shortage penalty = 200 x holding cost;
  * normal:     mean in {10..100}, sd in {2..10}, demand ~ normal truncated to [0, maximum];
  * bimodal:    two truncated normals, delta in {4..20}, means in {10..50-delta} and {50-delta..100},
                sds in {2..10}; "mean" below is the average of the two means;
  * contextual: demand = clip(mean + sum_n a_n x_n + sum_{n<m} a_nm x_n x_m + noise, 0, maximum) with
                8 features, 2-6 of them with a_n ~ U[-1, 1] (the others 0), every pair with a_nm ~ U[-1, 1]
                or 0 with equal chance, the coefficients shared by all customers, noise sd in {2..10};
  * maximum = mean x one of {2, 3, 4};  initial stock = maximum - mean;
  * vehicle capacity = 1.5 x sum of the means;  50 past periods (4900 for contextual, as released)
    and 10 test periods.
Read off the released files, because the paper does not say:
  * a contextual instance uses one feature distribution (arcsine, uniform, or standard normal cut to
    [-1, 1]) and each draw is scaled by sqrt(k), k uniform in {10..100};
  * the share of the lower mode of a bimodal customer differs by customer (0.10 to 0.88 in the
    release); it is drawn from U[0.1, 0.9] here.

Tours.  experiments/ws_routing prices a period by the exact tour (Held-Karp), which is out of reach
beyond about 12 stops.  Here the tour is nearest neighbour, then 2-opt and Or-opt until neither
improves it, then (from 8 stops) KICKS double-bridge restarts of that local search, seeded by the set
of stops, so the same stops always cost the same.  --check measures the gap to the exact tour on
tours of up to 13 stops; beyond that the gap is not measured.
"""
import argparse
import hashlib
import itertools
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

FAMILIES = ('bimodal', 'contextual', 'normal')
HIST = dict(bimodal=50, contextual=4900, normal=50)
TEST = 10
KICKS = 40
# sha256 of the 30 instances of a size (see digest); set after the first run, checked on every machine
EXPECTED = {10: '73a934f0e2e40ad2f924d721d502bcaa42bd3758f698750bcbaf6e680a79ac01',
            20: '05914448f839790990506db5d1135927bfcac8895d22a874bdb2c2545fae6d1a',
            50: 'e907171f9fb14225a7157c96a8999234ff14d862e04019e8e6b5b154b34a6e99',
            100: 'b80244ce2df2e81fbb818fb24910038bb286d017e231e8d91a63a803838000b1'}


def truncated(rng, mean, sd, high, size):
    """Normal(mean, sd) conditioned on [0, high], drawn again where it falls outside."""
    mean, sd, high = (np.broadcast_to(np.asarray(a, float), size) for a in (mean, sd, high))
    out = rng.normal(mean, sd)
    bad = (out < 0) | (out > high)
    while bad.any():
        out[bad] = rng.normal(mean[bad], sd[bad])
        bad = (out < 0) | (out > high)
    return out


def make(family, n, index):
    rng = np.random.default_rng([2402_04463, n, FAMILIES.index(family), index])
    xy = rng.integers(0, 501, (n + 1, 2)).astype(float)
    hold = rng.uniform(0.02, 0.10, n)
    periods = HIST[family] + TEST
    size = (n, periods)
    extra = {}
    if family == 'bimodal':
        delta = rng.integers(4, 21, n)
        m1, m2 = rng.integers(10, 50 - delta + 1), rng.integers(50 - delta, 101)
        s1, s2 = rng.integers(2, 11, n), rng.integers(2, 11, n)
        mean = (m1 + m2) / 2.
        top = mean * rng.integers(2, 5, n)
        low = rng.random(size) < rng.uniform(0.1, 0.9, n)[:, None]
        demand = np.where(low, truncated(rng, m1[:, None], s1[:, None], top[:, None], size),
                          truncated(rng, m2[:, None], s2[:, None], top[:, None], size))
    else:
        mean = rng.integers(10, 101, n).astype(float)
        sd = rng.integers(2, 11, n)
        top = mean * rng.integers(2, 5, n)
        if family == 'normal':
            demand = truncated(rng, mean[:, None], sd[:, None], top[:, None], size)
        else:
            kind = int(rng.integers(3))
            shape = (n, periods, 8)
            if kind == 0:
                unit = np.sin(rng.uniform(-np.pi / 2, np.pi / 2, shape))          # arcsine on [-1, 1]
            elif kind == 1:
                unit = rng.uniform(-1, 1, shape)
            else:
                unit = truncated(rng, 1., 1., 2., shape) - 1.                    # standard normal cut to [-1, 1]
            x = np.round(unit * np.sqrt(rng.integers(10, 101, shape)), 4)
            informative = rng.permutation(8) < rng.integers(2, 7)
            a = rng.uniform(-1, 1, 8) * informative
            pairs = list(itertools.combinations(range(8), 2))
            b = rng.uniform(-1, 1, len(pairs)) * (rng.random(len(pairs)) < 0.5)
            signal = x @ a + sum(c * x[..., i] * x[..., j] for c, (i, j) in zip(b, pairs))
            demand = np.clip(mean[:, None] + signal + rng.normal(0, sd[:, None], size), 0, top[:, None])
            extra = dict(context_hist=x[:, :HIST[family]], context_test=x[:, HIST[family]:])
    top = np.round(top)                                   # the released maxima are whole numbers
    demand = np.round(np.minimum(demand, top[:, None]), 4)
    rel = xy - xy[0]
    return dict(name=f'{family}-{n}_generated-{index:02d}', xy=rel,
                dist=np.linalg.norm(rel[:, None] - rel[None], axis=2).round(6),
                maximum=top, initial=top - mean, hold=np.round(hold, 6),
                penalty=np.round(200 * np.round(hold, 6), 6), cap=float(round(1.5 * mean.sum())),
                hist=demand[:, :HIST[family]], test=demand[:, HIST[family]:], **extra)


def digest(items):
    h = hashlib.sha256()
    for d in items:
        for key in sorted(d):
            v = d[key]
            h.update(key.encode() + (v.encode() if isinstance(v, str) else
                                     np.ascontiguousarray(np.round(np.asarray(v, float) * 1e4)).astype('<i8').tobytes()))
    return h.hexdigest()


@lru_cache(None)
def instances(n):
    items = [make(family, n, i) for family in FAMILIES for i in range(10)]
    if n in EXPECTED and digest(items) != EXPECTED[n]:
        raise RuntimeError(f'the generated DSIRP instances of size {n} differ from the ones of the first run '
                           '(another numpy or libm?); results would not be comparable')
    return items


# --------------------------------------------------------------------------- tours
def tour_length(dist, route):
    path = (0, *route, 0)
    return float(sum(dist[a, b] for a, b in zip(path, path[1:])))


def improve(dist, route):
    """2-opt, then Or-opt (segments of 1-3 stops, either direction), best move first, until neither helps."""
    p = np.array([0, *route, 0])
    k = len(route)
    while True:
        i = np.arange(1, k + 1)
        a, b, c = p[i - 1], p[i], p[i + 1]
        delta = dist[a[:, None], b[None]] + dist[b[:, None], c[None]] - dist[a, b][:, None] - dist[b, c][None]
        delta[np.tril_indices(k)] = 0.                    # reverse p[i..j] only for i < j
        best = np.unravel_index(np.argmin(delta), delta.shape)
        if delta[best] < -1e-9:
            lo, hi = best[0] + 1, best[1] + 1
            p[lo:hi + 1] = p[lo:hi + 1][::-1].copy()
            continue
        move, gain = None, -1e-9
        for size in range(1, min(3, k - 1) + 1):
            s = np.arange(1, k - size + 2)                # the segment is p[s .. s+size-1]
            first, last, before, after = p[s], p[s + size - 1], p[s - 1], p[s + size]
            saved = dist[before, first] + dist[last, after] - dist[before, after]
            j = np.arange(0, k + 1)                       # insert between p[j] and p[j+1]
            u, v = p[j], p[j + 1]
            edge = dist[u, v][None]
            forward = dist[first[:, None], u[None]] + dist[last[:, None], v[None]] - edge
            backward = dist[last[:, None], u[None]] + dist[first[:, None], v[None]] - edge
            cost = np.minimum(forward, backward) - saved[:, None]
            cost[(j[None] >= s[:, None] - 1) & (j[None] <= s[:, None] + size - 1)] = 0.   # edges touching the segment
            at = np.unravel_index(np.argmin(cost), cost.shape)
            if cost[at] < gain:
                gain, move = cost[at], (int(s[at[0]]), size, int(j[at[1]]), bool(backward[at] < forward[at]))
        if move is None:
            return tuple(int(x) for x in p[1:-1])
        start, size, j, flip = move
        segment = p[start:start + size][::-1] if flip else p[start:start + size]
        rest = np.concatenate([p[:start], p[start + size:]])
        at = j + 1 if j < start else j + 1 - size
        p = np.concatenate([rest[:at], segment, rest[at:]])


def router(dist):
    """tour(frozenset of customers, numbered from 1) -> (length, route), as inventory_task.tsp returns."""
    cache = {}

    def tour(nodes):
        if nodes not in cache:
            left, route = set(nodes), []
            while left:                                   # nearest neighbour, ties to the lower number
                here = route[-1] if route else 0
                nxt = min(left, key=lambda v: (dist[here, v], v))
                route.append(nxt)
                left.remove(nxt)
            route = improve(dist, route) if len(route) > 2 else tuple(route)
            best = tour_length(dist, route)
            if len(route) >= 8:
                rng = np.random.default_rng(sorted(nodes))
                for _ in range(KICKS):
                    a, b, c = np.sort(rng.choice(np.arange(1, len(route)), 3, replace=False))
                    other = improve(dist, route[:a] + route[b:c] + route[a:b] + route[c:])
                    length = tour_length(dist, other)
                    if length < best - 1e-9:
                        best, route = length, other
            cache[nodes] = (best, route)
        return cache[nodes]

    return tour


def exact(dist, nodes):
    """Held-Karp, for the check only."""
    nodes = list(nodes)
    k = len(nodes)
    if not k:
        return 0.
    d = dist[np.ix_([0] + nodes, [0] + nodes)]
    best = np.full((1 << k, k), np.inf)
    for i in range(k):
        best[1 << i, i] = d[0, i + 1]
    for mask in range(1, 1 << k):
        row = best[mask]
        for j in np.flatnonzero(np.isfinite(row)):
            free = [m for m in range(k) if not mask >> m & 1]
            for m in free:
                best[mask | 1 << m, m] = min(best[mask | 1 << m, m], row[j] + d[j + 1, m + 1])
    return float(min(best[(1 << k) - 1, j] + d[j + 1, 0] for j in range(k)))


# --------------------------------------------------------------------------- command line
def describe(items):
    by = {}
    for d in items:
        by.setdefault(d['name'].split('-')[0], []).append(d)
    for family, group in by.items():
        mean = np.concatenate([d['hist'].mean(1) for d in group])
        print(f'  {family:10s} {len(group)} instances, {len(group[0]["maximum"])} customers | mean demand '
              f'{mean.min():5.1f}..{mean.max():5.1f} | demand sd {np.mean([d["hist"].std(1).mean() for d in group]):5.1f} | '
              f'capacity / total mean demand {np.mean([d["cap"] / d["hist"].mean(1).sum() for d in group]):.2f} | '
              f'maximum / mean {np.mean([(d["maximum"] / d["hist"].mean(1)).mean() for d in group]):.2f} | '
              f'zero demand {np.mean([(d["hist"] == 0).mean() for d in group]):.3f} | '
              f'mean distance {np.mean([d["dist"].mean() for d in group]):.0f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--released', default='', help='folder of the released export (tmp/ws_dsirp_data), for --check')
    ap.add_argument('--dump', default='')
    ap.add_argument('--n', type=int, default=20)
    a = ap.parse_args()
    if a.dump:
        out = Path(a.dump)
        out.mkdir(parents=True, exist_ok=True)
        for d in instances(a.n):
            (out / (d['name'] + '.json')).write_text(json.dumps(
                {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in d.items()}), encoding='utf-8')
        return print('wrote', len(instances(a.n)), 'instances to', out)
    if a.check:
        released = []
        for f in sorted(Path(a.released).glob('*.json')) if a.released else []:
            d = json.loads(f.read_text(encoding='utf-8'))
            released.append({k: np.asarray(v, float) if isinstance(v, list) else v for k, v in d.items()})
        if released:
            print('released, 10 customers')
            describe(released)
        for n in (10, 20, 50):
            print(f'generated, {n} customers   sha256 {digest(instances(n))}')
            describe(instances(n))
        rng = np.random.default_rng(0)
        import time
        for n in (20, 50):
            d, start, lengths = instances(n)[0], time.perf_counter(), []
            for k in (n // 2, 3 * n // 4, n):
                for _ in range(5):
                    lengths.append(router(d['dist'])(frozenset(rng.choice(np.arange(1, n + 1), k, replace=False).tolist()))[0])
            print(f'  {n} customers: {(time.perf_counter() - start) / 15 * 1000:.0f} ms per tour of {n // 2}-{n} stops')
        for label, pool, sizes in (('released', released, (4, 6, 8, 10)), ('generated n=20', instances(20), (8, 11, 13))):
            for k in sizes:
                gaps = []
                for d in pool:
                    n = len(d['maximum'])
                    for _ in range(4 if k < 12 else 1):
                        nodes = sorted(rng.choice(np.arange(1, n + 1), k, replace=False).tolist())
                        best, got = exact(d['dist'], nodes), router(d['dist'])(frozenset(nodes))[0]
                        assert got >= best - 1e-6
                        gaps.append(got / best - 1)
                if gaps:
                    print(f'  tours of {k:2d} stops on {label}: {len(gaps)} tours, {np.mean(np.array(gaps) < 1e-9):.0%} exact, '
                          f'mean gap {np.mean(gaps):.3%}, worst {np.max(gaps):.2%}')


if __name__ == '__main__':
    sys.exit(main())
