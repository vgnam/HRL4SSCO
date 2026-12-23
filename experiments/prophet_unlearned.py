"""Unlearned Prophet-Intent on adaptive influence maximization (AIM).

Everything the Prophet-Intent networks are meant to learn is computed exactly here:
scenarios come from the true live-edge posterior, the hindsight solver (greedy max
coverage within the remaining rounds) runs on each scenario, and node votes are
thresholded as in the design note. Nothing is trained.

Policies
  heur   <schedule>-<score|degree>   the WS-option paper heuristics (author code semantics)
  saa    <schedule>-saa              greedy on expected coverage over M sampled scenarios
  vote   <schedule>-vote             top nodes by prophet inclusion frequency (consensus)
  cons   consensus(tau0, rho, medoid) the design note's threshold schedule
  conssaa                            that schedule's seed count, nodes picked by saa
  prophet                            hindsight greedy on the true live-edge graph (bound)

Run:  py -3.11 experiments/prophet_unlearned.py --n 200 --K 10 --ref-dir <runs/aim_42>
"""
import argparse
import csv
import heapq
import json
import random
import time
import zlib
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import networkx as nx
import numpy as np

P_EDGE = 0.01
SCHEDULES = ('normal', 'average', 'static')


# ---------------------------------------------------------------- instance
class Inst:
    __slots__ = ('n', 'succ', 'indeg', 'live', 'src', 'dst', 'prob')


@lru_cache(maxsize=2)
def instance(n, gseed, eseed):
    """Same graph and live-edge draw as experiments/run_aim.py (FixedEdges)."""
    g = nx.erdos_renyi_graph(n, P_EDGE, directed=True, seed=gseed)
    inst = Inst()
    inst.n = n
    inst.succ = [list(g[u]) for u in range(n)]
    inst.indeg = [g.in_degree(v) for v in range(n)]
    rng = random.Random(eseed)
    inst.live = [[v for v in inst.succ[u] if rng.random() < 1 / inst.indeg[v]]
                 for u in range(n)]
    inst.src = np.array([u for u in range(n) for _ in inst.succ[u]], dtype=np.int64)
    inst.dst = np.array([v for u in range(n) for v in inst.succ[u]], dtype=np.int64)
    inst.prob = 1.0 / np.maximum(np.array(inst.indeg, dtype=float), 1.0)[inst.dst]
    return inst


class Sim:
    """IM/Env.py step semantics: seeds transmit in the step they are chosen."""

    def __init__(self, inst, T, K):
        self.inst, self.T, self.K = inst, T, K
        self.status = [0] * inst.n          # 0 inactive, 1 active, 2 removed
        self.budget_r = K

    def step(self, action):
        st, live = self.status, self.inst.live
        assert len(set(action)) == len(action) and all(st[a] == 0 for a in action)
        active = [v for v in range(self.inst.n) if st[v] == 1] + list(action)
        act = set(active)
        new = {v for u in active for v in live[u] if st[v] == 0 and v not in act}
        for u in active:
            st[u] = 2
        for v in new:
            st[v] = 1
        return len(action) + len(new)


# ---------------------------------------------------------------- author heuristics
def budget_today(name, t_r, budget_r, T, K):
    if budget_r == 0:
        return 0
    if name == 'normal':                      # whole budget on the first day
        return budget_r if t_r == T else 0
    if name == 'average':                     # K/T a day, remainder on the last day
        return budget_r if t_r == 1 else min(budget_r, max(K // T, 1))
    if name == 'static':                      # one batch every 5 days
        p = 5
        k = K // (T // p)
        if t_r == 1:
            return budget_r
        return min(budget_r, k) if t_r % p == T % p else 0
    raise ValueError(name)


def heuristic(sim, b, mode):
    st, succ, indeg = sim.status, sim.inst.succ, sim.inst.indeg
    inactive = [v for v in range(sim.inst.n) if st[v] == 0]
    if not inactive or b == 0:
        return []
    if len(inactive) <= b:
        return inactive
    vals = []
    for v in inactive:
        val = 0
        for u in succ[v]:
            if st[u] == 0 and u != v:
                val += (1 / indeg[u]) if mode == 'score' else 1
        vals.append(val)
    order = sorted(range(len(inactive)), key=lambda i: vals[i], reverse=True)  # stable
    return [inactive[i] for i in order[:b]]


# ---------------------------------------------------------------- scenarios
def reach_sets(n, selfbit, out, R):
    """cur[v] = bitset of inactive nodes within R live hops of v (v included if inactive)."""
    cur = selfbit[:]
    srcs = list(out)
    for _ in range(R):
        new = []
        for u in srcs:
            b = selfbit[u]
            for w in out[u]:
                b |= cur[w]
            new.append(b)
        changed = False
        for u, b in zip(srcs, new):
            if cur[u] != b:
                cur[u] = b
                changed = True
        if not changed:
            break
    return cur


def sample_scenarios(inst, status, R, M, rng):
    """Exact posterior: every edge that can still fire gets a fresh coin."""
    n = inst.n
    st = np.asarray(status)
    idx = np.nonzero((st[inst.src] != 2) & (st[inst.dst] == 0))[0]
    src, dst = inst.src[idx].tolist(), inst.dst[idx].tolist()
    draws = rng.random((M, idx.size)) < inst.prob[idx]
    selfbit = [(1 << v) if status[v] == 0 else 0 for v in range(n)]
    active = [v for v in range(n) if status[v] == 1]
    reaches, bases = [], []
    for j in range(M):
        out = {}
        for e in np.nonzero(draws[j])[0].tolist():
            out.setdefault(src[e], []).append(dst[e])
        cur = reach_sets(n, selfbit, out, R)
        base = 0
        for u in active:
            base |= cur[u]
        reaches.append(cur)
        bases.append(base)
    return reaches, bases


def greedy_cover(cands, reach, covered, k):
    """Lazy greedy max coverage on one scenario. Returns (chosen, first-round gains)."""
    g0 = {v: (reach[v] & ~covered).bit_count() for v in cands}
    heap = [(-g, v) for v, g in g0.items() if g > 0]
    heapq.heapify(heap)
    chosen = []
    while heap and len(chosen) < k:
        _, v = heapq.heappop(heap)
        gain = (reach[v] & ~covered).bit_count()
        if gain == 0:
            continue
        if not heap or gain >= -heap[0][0]:
            chosen.append(v)
            covered |= reach[v]
        else:
            heapq.heappush(heap, (-gain, v))
    return chosen, g0


def saa_greedy(cands, reaches, bases, k):
    """Lazy greedy on coverage averaged over scenarios."""
    M = len(reaches)
    cov = list(bases)

    def gain(v):
        return sum((reaches[j][v] & ~cov[j]).bit_count() for j in range(M))

    heap = [(-gain(v), v) for v in cands]
    heapq.heapify(heap)
    chosen = []
    while heap and len(chosen) < k:
        _, v = heapq.heappop(heap)
        g = gain(v)
        if g == 0:
            continue
        if not heap or g >= -heap[0][0]:
            chosen.append(v)
            for j in range(M):
                cov[j] |= reaches[j][v]
        else:
            heapq.heappush(heap, (-g, v))
    if len(chosen) < k:                       # nothing left to gain: fill by id
        rest = [v for v in cands if v not in set(chosen)]
        chosen += rest[:k - len(chosen)]
    return chosen


def hop_gain(inst, status, R, chosen):
    """Deterministic stand-in for expected coverage: no sampling.

    Q[w] is the mean-field probability that w is reached within R rounds from the
    active nodes and today's chosen seeds. A seed's value is then a tree recursion over
    its inactive successors, each node weighted by the chance it is still uncovered.
    """
    n = inst.n
    st = np.asarray(status)
    inactive = st == 0
    e = np.nonzero((st[inst.src] != 2) & inactive[inst.dst])[0]
    src, dst, p = inst.src[e], inst.dst[e], inst.prob[e]
    new = (st == 1).astype(float)
    Q = np.zeros(n)
    if chosen:
        new[chosen] = 1.0
        Q[chosen] = 1.0
    with np.errstate(divide='ignore'):
        for _ in range(R):
            lg = np.bincount(dst, weights=np.log1p(-np.minimum(p * new[src], 1.0)), minlength=n)
            new = (1.0 - Q) * (1.0 - np.exp(lg)) * inactive
            Q = Q + new
    own = (1.0 - Q) * inactive
    ii = inactive[src]
    s2, d2, p2 = src[ii], dst[ii], p[ii]
    g = own.copy()
    for _ in range(R):
        g = own + np.bincount(s2, weights=p2 * g[d2], minlength=n)
    return g, inactive


def hop_action(inst, status, R, b, greedy):
    chosen = []
    g, inactive = hop_gain(inst, status, R, chosen)
    if not greedy:
        g = np.where(inactive, g, -1.0)
        return np.argsort(-g, kind='stable')[:min(b, int(inactive.sum()))].tolist()
    for _ in range(min(b, int(inactive.sum()))):
        if chosen:
            g, inactive = hop_gain(inst, status, R, chosen)
        g = np.where(inactive, g, -1.0)
        g[chosen] = -1.0
        chosen.append(int(np.argmax(g)))
    return chosen


def prophet_votes(sim, t_r, M, rng):
    """Per-scenario hindsight sets with the whole remaining budget, and their frequencies."""
    inst, st = sim.inst, sim.status
    reaches, bases = sample_scenarios(inst, st, t_r, M, rng)
    cands = [v for v in range(inst.n) if st[v] == 0]
    cnt = dict.fromkeys(cands, 0)
    g0sum = dict.fromkeys(cands, 0)
    sets = []
    for j in range(M):
        chosen, g0 = greedy_cover(cands, reaches[j], bases[j], sim.budget_r)
        sets.append(chosen)
        for v in chosen:
            cnt[v] += 1
        for v, g in g0.items():
            g0sum[v] += g
    return cands, cnt, g0sum, sets


def ranked(cands, cnt, g0sum):
    """Votes first; ties (frequent with M=16) broken by expected single-seed gain."""
    return sorted(cands, key=lambda v: (-cnt[v], -g0sum[v], v))


def consensus_action(sim, t, M, rng, tau0, rho, medoid):
    """The design note's inference rule, with exact scenarios instead of networks."""
    T, k = sim.T, sim.budget_r
    t_r = T - t
    cands, cnt, g0sum, sets = prophet_votes(sim, t_r, M, rng)
    order = ranked(cands, cnt, g0sum)
    if t_r == 1:
        return order[:k]
    tau = min(1.0, max(0.0, tau0 - rho * t / (T - 1)))      # t is 0-based here
    need = tau * M - 1e-9
    if medoid:
        # ||h_j - c||_1 = sum_i c_i + sum_{i in U_j} (1 - 2 c_i)
        dist = [sum(1 - 2 * cnt[v] / M for v in s) for s in sets]
        keep = set(sets[int(np.argmin(dist))])
        pool = [v for v in order if v in keep and cnt[v] >= need]
    else:
        pool = [v for v in order if cnt[v] >= need]
    return pool[:k]


# ---------------------------------------------------------------- episodes
def run_episode(inst, T, K, M, spec, eseed):
    kind = spec[0]
    if kind == 'prophet':
        n = inst.n
        out = {u: vs for u, vs in enumerate(inst.live) if vs}
        reach = reach_sets(n, [1 << v for v in range(n)], out, T)
        chosen, _ = greedy_cover(list(range(n)), reach, 0, K)
        cov = 0
        for v in chosen:
            cov |= reach[v]
        return dict(spread=cov.bit_count(), acts=[chosen] + [[]] * (T - 1), sec=0.0)
    sim = Sim(inst, T, K)
    rng = np.random.default_rng([eseed, zlib.crc32(repr(spec).encode())])
    acts, total, secs = [], 0, 0.0
    for t in range(T):
        t_r = T - t
        start = time.perf_counter()
        if kind == 'cons':
            a = consensus_action(sim, t, M, rng, *spec[1:]) if sim.budget_r else []
        elif kind == 'conssaa':
            # the threshold schedule decides how many seeds today, expected coverage decides which
            b = len(consensus_action(sim, t, M, rng, *spec[1:])) if sim.budget_r else 0
            a = []
            if b:
                reaches, bases = sample_scenarios(inst, sim.status, t_r, M, rng)
                cands = [v for v in range(inst.n) if sim.status[v] == 0]
                a = saa_greedy(cands, reaches, bases, b)
        else:
            b = budget_today(spec[1], t_r, sim.budget_r, T, K)
            if b == 0:
                a = []
            elif kind == 'heur':
                a = heuristic(sim, b, spec[2])
            elif kind == 'saa':
                reaches, bases = sample_scenarios(inst, sim.status, t_r, M, rng)
                cands = [v for v in range(inst.n) if sim.status[v] == 0]
                a = saa_greedy(cands, reaches, bases, min(b, len(cands)))
            elif kind == 'saatop':            # expected coverage, one shot, no overlap handling
                reaches, bases = sample_scenarios(inst, sim.status, t_r, M, rng)
                cands = [v for v in range(inst.n) if sim.status[v] == 0]
                g = {v: sum((reaches[j][v] & ~bases[j]).bit_count() for j in range(M))
                     for v in cands}
                a = sorted(cands, key=lambda v: (-g[v], v))[:b]
            elif kind in ('hop', 'hoptop'):
                a = hop_action(inst, sim.status, t_r, b, greedy=kind == 'hop')
            elif kind == 'vote':
                cands, cnt, g0sum, _ = prophet_votes(sim, t_r, M, rng)
                a = ranked(cands, cnt, g0sum)[:b]
            else:
                raise ValueError(kind)
        secs += time.perf_counter() - start
        sim.budget_r -= len(a)
        total += sim.step(a)
        acts.append([int(v) for v in a])
    return dict(spread=total, acts=acts, sec=secs / T)


def label(spec):
    if spec[0] == 'heur':
        return f'{spec[1]}-{spec[2]}'
    if spec[0] in ('saa', 'vote', 'saatop', 'hop', 'hoptop'):
        return f'{spec[1]}-{spec[0]}'
    if spec[0] in ('cons', 'conssaa'):
        return f'{spec[0]}(tau0={spec[1]:g},rho={spec[2]:g},{"medoid" if spec[3] else "all"})'
    return spec[0]


def work(task):
    n, T, K, M, gseed, eseed, specs = task
    inst = instance(n, gseed, eseed)
    return gseed, [(spec, run_episode(inst, T, K, M, spec, eseed)) for spec in specs]


def run_bank(pool, n, T, K, M, seeds, specs, tag):
    tasks = [(n, T, K, M, g, e, specs) for g, e in seeds]
    res, done, start = {}, 0, time.perf_counter()
    for gseed, rows in pool.imap_unordered(work, tasks):
        res[gseed] = rows
        done += 1
        if done % max(1, len(tasks) // 5) == 0:
            print(f'  [{tag}] {done}/{len(tasks)} episodes, {time.perf_counter() - start:.0f}s',
                  flush=True)
    by = {spec: [] for spec in specs}
    for g, _ in seeds:
        for spec, r in res[g]:
            by[spec].append(r)
    return by


# ---------------------------------------------------------------- diagnostics
def rankdata(a):
    a = np.asarray(a, float)
    order = np.argsort(a, kind='mergesort')
    ranks = np.empty(len(a))
    sa, i = a[order], 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def diag_one(task):
    """Inclusion frequencies on day 1 and on day 5 (after 4 days of average-saa)."""
    n, T, K, M, gseed, eseed, Mbig = task
    inst = instance(n, gseed, eseed)
    out = []
    for day in (1, 5):
        sim = Sim(inst, T, K)
        rng = np.random.default_rng([eseed, 7, day])
        for t in range(day - 1):
            b = budget_today('average', T - t, sim.budget_r, T, K)
            a = []
            if b:
                reaches, bases = sample_scenarios(inst, sim.status, T - t, M, rng)
                cands = [v for v in range(n) if sim.status[v] == 0]
                a = saa_greedy(cands, reaches, bases, min(b, len(cands)))
            sim.budget_r -= len(a)
            sim.step(a)
        cands, cnt, g0sum, _ = prophet_votes(sim, T - day + 1, Mbig, rng)
        c = np.array([cnt[v] / Mbig for v in cands])
        g0 = np.array([g0sum[v] / Mbig for v in cands])
        st = sim.status
        score = np.array([sum(1 / inst.indeg[u] for u in inst.succ[v] if st[u] == 0)
                          for v in cands])
        out.append(dict(day=day, k=sim.budget_r, cands=len(cands), mean=float(c.mean()),
                        max=float(c.max()), top=np.sort(c)[::-1][:10].tolist(),
                        ge={str(x): int((c >= x - 1e-9).sum())
                            for x in (.1, .2, .3, .4, .5, .6, .7, .8, .9)},
                        rho_g0=spearman(c, g0), rho_score=spearman(c, score)))
    return out


# ---------------------------------------------------------------- reporting
def stats(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def validate(by, ref_dir, seeds):
    ok = True
    for sched in SCHEDULES:
        for mode in ('score', 'degree'):
            path = Path(ref_dir) / f'{sched}-{mode}.csv'
            if not path.exists():
                print(f'  no reference file {path.name}')
                ok = False
                continue
            ref = {int(r['graph_seed']): r for r in csv.DictReader(path.open())}
            rows = by[('heur', sched, mode)]
            same_spread = sum(int(ref[g]['spread']) == r['spread']
                              for (g, _), r in zip(seeds, rows) if g in ref)
            same_acts = sum(json.loads(ref[g]['actions']) == r['acts']
                            for (g, _), r in zip(seeds, rows) if g in ref)
            m = sum(g in ref for g, _ in seeds)
            print(f'  {sched}-{mode}: spread {same_spread}/{m}, actions {same_acts}/{m}')
            ok &= same_spread == m and same_acts == m
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--T', type=int, default=10)
    ap.add_argument('--M', type=int, default=16)
    ap.add_argument('--val', type=int, default=100)
    ap.add_argument('--test', type=int, default=100)
    ap.add_argument('--diag', type=int, default=30)
    ap.add_argument('--procs', type=int, default=10)
    ap.add_argument('--ref-dir', default=None, help='runs/aim_<seed> of run_aim.py')
    ap.add_argument('--out', default=None)
    ap.add_argument('--skip-tune', action='store_true', help='fixed schedules only')
    ap.add_argument('--kinds', default=None, help='e.g. saa,saatop,hop,hoptop (plus heuristics)')
    ap.add_argument('--schedules', default='average,static')
    args = ap.parse_args()
    n, T, K, M = args.n, args.T, args.K, args.M
    out = Path(args.out or Path(__file__).parent / 'runs_prophet' / f'n{n}_K{K}_T{T}_M{M}')
    out.mkdir(parents=True, exist_ok=True)
    test_seeds = [(700000 + i, 800000 + i) for i in range(args.test)]   # run_aim.py bank
    val_seeds = [(710000 + i, 810000 + i) for i in range(args.val)]
    print(f'AIM n={n} T={T} K={K} M={M} val={args.val} test={args.test} '
          f'networkx {nx.__version__} numpy {np.__version__}', flush=True)

    heur = [('heur', s, m) for s in SCHEDULES for m in ('score', 'degree')]
    fixed = heur + [(k, s) for k in ('saa', 'vote') for s in SCHEDULES] + [('prophet',)]
    if args.kinds:
        fixed = heur + [(k, s) for k in args.kinds.split(',') for s in args.schedules.split(',')]
    taus = (.05, .1, .15, .2, .3, .4, .5, .6, .7, .8, .9)
    rhos = (-.4, -.2, 0., .2, .4, .6)
    grid = [('cons', a, r, m) for m in (True, False) for a in taus for r in rhos]

    with Pool(args.procs) as pool:
        # 1. simulator check against the existing per-episode files
        if args.ref_dir:
            print('validate against', args.ref_dir, flush=True)
            by = run_bank(pool, n, T, K, M, test_seeds[:100], heur, 'validate')
            if not validate(by, args.ref_dir, test_seeds[:100]):
                raise SystemExit('simulator does not reproduce the reference runs')

        # 2. how peaked are the prophet inclusion frequencies?
        Mbig = 256
        rows = pool.map(diag_one, [(n, T, K, M, g, e, Mbig) for g, e in test_seeds[:args.diag]])
        diag = {}
        for day_i, day in enumerate((1, 5)):
            d = [r[day_i] for r in rows]
            diag[day] = dict(
                budget=float(np.mean([x['k'] for x in d])),
                inactive=float(np.mean([x['cands'] for x in d])),
                mean_c=float(np.mean([x['mean'] for x in d])),
                max_c=float(np.mean([x['max'] for x in d])),
                top10=np.mean([x['top'] for x in d], 0).round(3).tolist(),
                nodes_ge={k: float(np.mean([x['ge'][k] for x in d])) for k in d[0]['ge']},
                spearman_c_vs_expected_gain=float(np.mean([x['rho_g0'] for x in d])),
                spearman_c_vs_1hop_score=float(np.mean([x['rho_score'] for x in d])))
            print(f'diag day {day} (M={Mbig}, {len(d)} graphs):', json.dumps(diag[day]),
                  flush=True)

        # 3. tune the threshold schedule on validation graphs
        picked, tuned = [], {}
        if not args.skip_tune:
            by_val = run_bank(pool, n, T, K, M, val_seeds, grid, 'tune')
            val_mean = {spec: stats([r['spread'] for r in rs])[0]
                        for spec, rs in by_val.items()}
            best = max(grid, key=val_mean.get)
            best_doc = max((s for s in grid if s[1] >= .3 and s[3]), key=val_mean.get)
            best_medoid = max((s for s in grid if s[3]), key=val_mean.get)
            picked = list(dict.fromkeys([best, best_medoid, best_doc]))
            tuned = dict(best=label(best), best_medoid=label(best_medoid),
                         best_note_grid=label(best_doc))
            with (out / 'tune.csv').open('w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['tau0', 'rho', 'medoid', 'val_spread'])
                for s in grid:
                    w.writerow([s[1], s[2], int(s[3]), round(val_mean[s], 3)])
            print('tuned: best', label(best), f'{val_mean[best]:.2f} | best medoid',
                  label(best_medoid), f'{val_mean[best_medoid]:.2f} | best in note grid',
                  label(best_doc), f'{val_mean[best_doc]:.2f}', flush=True)

        # 4. test
        hybrid = [('conssaa',) + s[1:] for s in picked]
        by_test = run_bank(pool, n, T, K, M, test_seeds, fixed + picked + hybrid, 'test')

    spread = {label(s): np.array([r['spread'] for r in rs]) for s, rs in by_test.items()}
    ms = {label(s): 1000 * float(np.mean([r['sec'] for r in rs])) for s, rs in by_test.items()}
    days = {label(s): np.mean([[len(a) for a in r['acts']] for r in rs], 0).round(2).tolist()
            for s, rs in by_test.items()}
    if args.ref_dir and (Path(args.ref_dir) / 'WS-option.csv').exists():
        ref = {int(r['graph_seed']): int(r['spread'])
               for r in csv.DictReader((Path(args.ref_dir) / 'WS-option.csv').open())}
        if all(g in ref for g, _ in test_seeds):
            spread['WS-option (existing run)'] = np.array([ref[g] for g, _ in test_seeds])
    heur_labels = [label(s) for s in heur]
    base = max(heur_labels, key=lambda k: spread[k].mean())
    print(f'\ntest ({len(test_seeds)} episodes), paired difference against {base}:')
    table = []
    for name in sorted(spread, key=lambda k: -spread[k].mean()):
        m, se = stats(spread[name])
        dm, dse = stats(spread[name] - spread[base])
        row = dict(policy=name, spread=round(m, 2), sem=round(se, 2), diff=round(dm, 2),
                   diff_sem=round(dse, 2), ms_per_decision=round(ms.get(name, float('nan')), 2),
                   seeds_per_day=days.get(name))
        table.append(row)
        print(f"  {name:42s} {m:7.2f} +- {se:4.2f}   diff {dm:+6.2f} +- {dse:4.2f}"
              f"   {ms.get(name, float('nan')):7.2f} ms   {days.get(name, '')}")
    (out / 'summary.json').write_text(json.dumps(dict(
        args=vars(args), diag=diag, tuned=tuned, baseline=base, table=table), indent=2))
    with (out / 'episodes.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['policy', 'graph_seed', 'edge_seed', 'spread', 'actions'])
        for s, rs in by_test.items():
            for (g, e), r in zip(test_seeds, rs):
                w.writerow([label(s), g, e, r['spread'], json.dumps(r['acts'])])
    print('wrote', out, flush=True)


if __name__ == '__main__':
    main()
