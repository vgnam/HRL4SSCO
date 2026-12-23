#!/usr/bin/env python
"""Score stored DDWP decisions again with PyVRP routes, next to the published costs of the DDWP paper.

    python ddwp_pyvrp.py rl      --out ../runs_long/ddwp_pyvrp               # replay the trained INTACT-RL models (their routes were not stored)
    python ddwp_pyvrp.py collect --out ../runs_long/ddwp_pyvrp --short <.../experiments> --long ../runs_long
    python ddwp_pyvrp.py solve   --out ../runs_long/ddwp_pyvrp --workers 5 --iterations 300
    python ddwp_pyvrp.py table   --out ../runs_long/ddwp_pyvrp

A decision is the set of requests sent in a wave.  All requests of an episode are drawn when it starts, so the state
depends on the sets that were sent and not on the routes: the decisions stay valid when only the routes change.
A wave with set S is a VRPTW from the depot at the time of the wave; its cost is the driving time, as in Environment.step.
Every (setting, map, seed, wave, set) is solved once, by PyVRP 0.6.3 with a fixed number of iterations and seed 1, and
with --router insertion by good_routes.py with --iterations steps per request (waves_insertion.csv).  100 iterations of
PyVRP are too few for waves of more than 200 requests, so the table takes the shorter of the two for every set.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
HERE = Path(__file__).resolve().parent
MAIN = next((p.parent for p in HERE.parents if p.name == '.claude'), HERE.parents[1])      # holds dynamic-dispatch-waves, tmp/ws_deps
sys.path[:0] = [str(MAIN / 'tmp/ws_deps'), str(MAIN / 'dynamic-dispatch-waves'), str(MAIN / 'experiments/ws_routing'), str(HERE.parent / 'intact'), str(HERE)]
CONFIGS = dict(TW2=('TW2', [75] * 8), TW8=('TW8', [75] * 8), DL2=('DL2', [75] * 8), TW2u=('TW2', [20, 50, 80, 150, 150, 80, 50, 20]))
PUBLISHED = dict(TW2=('TW2', 'hom'), TW8=('TW8', 'hom'), DL2=('DL2', 'hom'), TW2u=('TW2', 'uni'))
WAVE = 600


@lru_cache(None)
def episode(config, name, seed):
    """All requests of one test episode, as the original environment draws them."""
    import wave_task
    tw, counts = CONFIGS[config]
    path = next(p for p in wave_task.MAPS if p.stem == name)
    env = wave_task.configure_environment(seed, wave_task.base_map(path), 5., wave_task.SAMPLING_METHODS[tw], list(counts))
    env.reset()
    return env


def cost_of(env, wave, routes):
    """Driving time of the routes, after checking capacity and time windows (the checks of Environment.step)."""
    d, total = env.instance.duration_matrix, 0
    for r in routes:
        c = env.req_customer_idx[r]
        assert env.req_demand[r].sum() <= env.instance.capacity
        clock, prev = wave * WAVE, 0
        for u, k in zip(r, c):
            clock = max(clock + d[prev, k], env.req_tw[u, 0])
            assert clock <= env.req_tw[u, 1]
            clock += env.req_service[u]
            prev = k
        assert clock + d[prev, 0] <= env.instance.horizon
        total += d[0, c[0]] + d[c[:-1], c[1:]].sum() + d[c[-1], 0]
    return int(total)


def solve_wave(env, wave, ids, stop):
    from pyvrp import Client, Model, ProblemData, VehicleType
    ids = [0, *ids]
    c, tw = env.req_customer_idx[ids], env.req_tw[ids].copy()
    tw[0] = wave * WAVE, env.instance.horizon
    xy, d = env.instance.coords[c], env.instance.duration_matrix[c[:, None], c]
    clients = [Client(int(xy[i][0]), int(xy[i][1]), int(env.req_demand[u]), int(env.req_service[u]), int(tw[i][0]), int(tw[i][1]))
               for i, u in enumerate(ids)]
    data = ProblemData(clients, [VehicleType(int(env.instance.capacity), len(ids) - 1)], d, d)
    res = Model.from_data(data).solve(stop, seed=1)
    assert res.best.is_feasible()
    return [[ids[v] for v in r.visits()] for r in res.best.get_routes()], res.num_iterations


def runs_of(short, long):
    """(method, setting, training seed) -> test.json with the routes of every wave."""
    base, res, out = short / 'runs_baselines', long / 'results', {}
    roots = [base, *sorted((base / 'kaggle_unpacked').glob('*'))]

    def flat(paths, method):
        for f in paths:
            m = re.fullmatch(r'ddwp_?(\w*)_s(\d+)', f.parent.name)
            if m:
                out.setdefault((method, m[1] or 'TW2', int(m[2])), f)

    def ws(paths, method):
        for f in paths:
            top = re.sub(r'^ws_routing(_e2000_ddwp)?_?', '', f.parents[4].name) or 'TW2'
            out.setdefault((method, top, int(f.parent.parent.name.rsplit('_', 1)[1])), f)

    for r in roots:
        flat(r.glob('intact/ddwp*/test.json'), 'INTACT, 200')
        flat(r.glob('flat_dqn/ddwp*/test.json'), 'flat DQN, 200')
        ws(r.glob('ws_routing*/experiments/runs/*/ddwp/test.json'), 'WS-option, 200')
    out.setdefault(('WS-option, 200', 'TW2', 42), MAIN / 'experiments/runs/ws_routing_42/ddwp/test.json')
    for f in base.glob('rules/ddwp*/uniform/test.json'):
        out[f'rule: {f.parent.name}', f.parents[1].name[5:] or 'TW2', 0] = f
    flat(res.glob('flat_dqn_e2000_u4/ddwp*/test.json'), 'flat DQN, 2,000')
    ws(res.glob('ws_routing_e2000_ddwp*/experiments/runs/*/ddwp/test.json'), 'WS-option, 2,000')
    return out


def replay_rl(args):
    """Run one trained INTACT-RL model on the test episodes and store its routes (insertion heuristic of wave_task.py)."""
    folder, target = map(Path, args)
    import torch
    import core
    import rl
    from main import DEFAULTS, make_problem
    from run import find_root
    torch.set_num_threads(1)
    old = json.loads((folder / 'result.json').read_text())
    config = old['config']['config'] or 'TW2'
    problem, base = make_problem('ddwp', find_root('ddwp', ''), dict(DEFAULTS['ddwp'], n_test=100, config=old['config']['config'])), core.Cfg()
    for key, attr in (('MAX_STEPS', 'max_steps'), ('SWAPS', 'swaps')):
        if hasattr(problem, attr):
            setattr(base, key, getattr(problem, attr))
    problem.base = tuple(old['base']) if isinstance(old['base'], list) else old['base']
    decoder = core.Decoder(problem.n_feat, problem.n_glob, problem.d, base.HIDDEN)
    planner = core.Planner(problem.n_feat, problem.n_glob, problem.d, base.HIDDEN, base.MIX)
    state = torch.load(folder / 'model.pt')
    decoder.load_state_dict(state['decoder'])
    planner.load_state_dict(state['planner'])
    agent = rl.Agent(planner, decoder, core.Norm(old['norm']['mean'], old['norm']['std']), base, problem.scale,
                     rl.Critic(problem.n_feat, problem.n_glob, problem.d, base.HIDDEN))
    with torch.no_grad():
        agent.log_sharp.copy_(state['log_sharp'])
    rows, start = [], time.perf_counter()
    for _, world in problem.test_worlds():
        world.reset()
        while not world.done():
            s = world.state()
            world.play(agent.act(s) if s.hi > 0 else [])
        world.report()
        rows.append(world.full)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(rows, default=int), encoding='utf-8')
    stored = [float(r['cost']) for r in csv.DictReader(open(folder / 'episodes.csv'))]
    same = sum(a == r['cost'] for a, r in zip(stored, rows))
    return f'{folder.name} ({config}): {sum(r["cost"] for r in rows) / len(rows):.0f} here, {sum(stored) / len(stored):.0f} in the training run, ' \
           f'{same}/{len(rows)} episodes identical, {time.perf_counter() - start:.0f} s'


def collect_one(args):
    """The sets that were sent, one line per wave, after checking the stored cost of every wave."""
    (method, config, seed), f = args
    rows, out = json.loads(Path(f).read_text(encoding='utf-8')), []
    assert len(rows) == 60, (f, len(rows))
    for r in rows:
        env = episode(config, r['instance'], r['seed'])
        assert len(r['days']) == 8
        for wave, day in enumerate(r['days']):
            assert cost_of(env, wave, day['routes']) == day['cost'], (f, r['instance'], r['seed'], wave)
            out.append((method, config, seed, r['instance'], r['seed'], wave, day['cost'], ' '.join(map(str, sorted(u for q in day['routes'] for u in q)))))
        assert sorted(u for d in r['days'] for q in d['routes'] for u in q) == env.req_idx[1:].tolist()
    return out


def low_priority():
    if os.name == 'nt':                                   # leave the computer usable
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def solve_chunk(args):
    keys, iterations, router = args
    if router == 'insertion':
        import good_routes
        import wave_task                                  # noqa  (episode() imports it)
        good_routes.install(iterations)
    else:
        from pyvrp.stop import MaxIterations
    out = []
    for key in keys:
        config, name, seed, wave, ids = key
        t, env = time.perf_counter(), episode(config, name, seed)
        ids = [int(u) for u in ids.split()]
        cost, n = 0, 0
        if ids and router == 'insertion':
            cost, n = insertion_cost(env, wave, ids), 0
        elif ids:
            routes, _ = solve_wave(env, wave, ids, MaxIterations(iterations))
            assert sorted(u for r in routes for u in r) == ids
            cost, n = cost_of(env, wave, routes), len(routes)
        out.append((*key[:4], iterations, cost, n, round(time.perf_counter() - t, 3), key[4]))
    return out


def insertion_cost(env, wave, ids):
    """Cost of the insertion heuristic of wave_task.py, as in wave_task.route."""
    import numpy as np
    import wave_task
    ids = np.r_[0, np.asarray(ids, int)]
    if len(ids) == 1:
        return 0
    c, tw = env.req_customer_idx[ids], env.req_tw[ids].copy()
    tw[0, 0] = wave * WAVE
    order = 1 + np.argsort(tw[1:, 1], kind='stable')
    routes, sizes = wave_task.insert(order, env.instance.duration_matrix[c[:, None], c], tw, env.req_demand[ids], env.instance.capacity,
                                     env.req_service[ids], env.req_release_time[ids])
    return cost_of(env, wave, [ids[r[1:n + 1]].tolist() for r, n in zip(routes, sizes)])


def rule_rows():
    """Decisions of three rules: send everything, only what must go now, or also what must go in the next wave."""
    import numpy as np
    import wave_task
    out = []
    for config in CONFIGS:
        for path in wave_task.MAPS:
            for seed in range(1, 11):
                env = episode(config, path.stem, seed)
                for rule, ahead in (('all', 9), ('none', 0), ('due-next', 1)):
                    left = env.req_idx[1:]
                    for wave in range(8):
                        known = left[env.req_epoch[left] <= wave]
                        send = known if wave == 7 else known[env.req_must_dispatch_epoch[known] <= wave + ahead]
                        out.append((f'rule: {rule}', config, 0, path.stem, seed, wave, insertion_cost(env, wave, send), ' '.join(map(str, sorted(send.tolist())))))
                        left = np.setdiff1d(left, send)
                    assert not len(left)
    for rule in ('all', 'none', 'due-next'):
        print('rule', rule, 'with insertion:', {c: round(sum(r[6] for r in out if r[0] == f'rule: {rule}' and r[1] == c) / 60) for c in CONFIGS}, flush=True)
    return out


HEAD = ['method', 'config', 'train_seed', 'map', 'env_seed', 'wave', 'insertion_cost', 'ids']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['rl', 'collect', 'solve', 'table'])
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--short', type=Path)
    ap.add_argument('--long', type=Path, default=HERE.parent / 'runs_long')
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--iterations', type=int, default=300)
    ap.add_argument('--router', choices=['pyvrp', 'insertion'], default='pyvrp', help='for the step solve')
    ap.add_argument('--max-minutes', type=float, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    decisions, solved = a.out / 'decisions.csv', a.out / ('waves_insertion.csv' if a.router == 'insertion' else 'waves.csv')
    if a.step == 'rl':
        jobs = []
        for e in (200, 2000):
            for f in sorted((a.long / 'results' / f'intact_rl_e{e}').glob('ddwp_*/model.pt')):
                target = a.out / f'rl_e{e}' / f.parent.name / 'test.json'
                if not target.exists():
                    jobs.append((f.parent, target))
        print(len(jobs), 'models to replay', flush=True)
        with ProcessPoolExecutor(a.workers) as ex:
            for line in ex.map(replay_rl, jobs):
                print(line, flush=True)
    elif a.step == 'collect':
        runs = runs_of(a.short, a.long)
        for f in sorted(a.out.glob('rl_e*/ddwp_*/test.json')):
            m = re.fullmatch(r'ddwp_?(\w*)_s(\d+)', f.parent.name)
            runs['INTACT-RL, ' + dict(rl_e200='200', rl_e2000='2,000')[f.parents[1].name], m[1] or 'TW2', int(m[2])] = f
        count = {}
        for m, c, s in runs:
            count.setdefault(m, {}).setdefault(c, []).append(s)
        for m in sorted(count):
            print(m, {c: len(v) for c, v in sorted(count[m].items())})
        with ProcessPoolExecutor(a.workers) as ex, open(decisions, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(HEAD)
            w.writerows(rule_rows())
            for rows in ex.map(collect_one, sorted(runs.items(), key=str)):
                w.writerows(rows)
        rows = list(csv.DictReader(open(decisions)))
        print(len(rows), 'waves,', len({(r['config'], r['map'], r['env_seed'], r['wave'], r['ids']) for r in rows}), 'different sets; every stored cost reproduced')
    elif a.step == 'solve':
        done = set()
        if solved.exists():
            done = {(r[0], r[1], int(r[2]), int(r[3]), r[8]) for r in csv.reader(open(solved)) if int(r[4]) == a.iterations}
        rows = sorted(csv.DictReader(open(decisions)), key=lambda r: int(r['train_seed']))      # all methods get their first seeds first
        todo = dict.fromkeys((r['config'], r['map'], int(r['env_seed']), int(r['wave']), r['ids']) for r in rows)
        todo = [k for k in todo if k not in done]
        chunks = [todo[i:i + 20] for i in range(0, len(todo), 20)]
        print(f'{len(done)} solved before, {len(todo)} to solve, {a.workers} workers', flush=True)
        start, n = time.time(), 0
        with ProcessPoolExecutor(a.workers, initializer=low_priority) as ex, open(solved, 'a', newline='') as f:
            w = csv.writer(f)
            for i, rows in enumerate(ex.map(solve_chunk, [(c, a.iterations, a.router) for c in chunks]), 1):
                w.writerows(rows)
                f.flush()
                n += len(rows)
                if i % 100 == 0 or i == len(chunks):
                    print(f'{(time.time() - start) / 60:6.1f} min  {n}/{len(todo)}', flush=True)
                if a.max_minutes and time.time() - start > a.max_minutes * 60:
                    ex.shutdown(cancel_futures=True)
                    break
    else:
        table(a, decisions, solved)


def table(a, decisions, solved):
    import numpy as np
    import pandas as pd
    key = ['config', 'map', 'env_seed', 'wave', 'ids']
    w = pd.read_csv(solved, names=['config', 'map', 'env_seed', 'wave', 'iterations', 'cost', 'routes', 'seconds', 'ids'], keep_default_na=False)
    w = w[w.iterations == a.iterations].drop_duplicates(key)
    better = pd.read_csv(a.out / 'waves_insertion.csv', names=list(w.columns), keep_default_na=False).drop_duplicates(key)
    w = w.merge(better[key + ['cost']].rename(columns=dict(cost='other')), on=key, how='left')
    print('sets routed both ways:', int(w.other.notna().sum()), 'of', len(w), '; improved insertion shorter in', f'{(w.other < w.cost).mean():.0%}')
    w['cost'] = w.cost.where(w.other.notna(), np.nan)      # only sets that both heuristics have routed
    w['cost'] = np.minimum(w.cost, w.other)
    d = pd.read_csv(decisions, keep_default_na=False).merge(w[key + ['cost', 'routes', 'seconds']], on=key, how='left')
    d['insertion_cost'] = pd.to_numeric(d.insertion_cost, errors='coerce')
    d['missing'] = d.cost.isna()
    e = d.groupby(['method', 'config', 'train_seed', 'map', 'env_seed']).agg(cost=('cost', 'sum'), insertion=('insertion_cost', 'sum'), routes=('routes', 'sum'),
                                                                         missing=('missing', 'any')).reset_index()
    print('episodes without all waves solved, left out:', int(e.missing.sum()), 'of', len(e))
    whole = e.groupby(['method', 'config', 'train_seed']).missing.transform('any')
    e = e[~whole]
    e.to_csv(a.out / 'episodes_good.csv', index=False)
    b = pd.read_csv(MAIN / 'dynamic-dispatch-waves/data/benchmark.csv')
    names = {'hindsight': 'hindsight (paper)', 'icd-double-threshold': 'ICD-double (paper)', 'icd-hamming-distance': 'ICD-Hamming (paper)',
             'icd-dispatch-only': 'DSHH (paper)', 'icd-postpone-only': 'ICD-postpone (paper)', 'icd-rolling-horizon1': 'rolling horizon (paper)'}
    pub = pd.concat([b[(b.tw == tw) & (b.arrival == arr) & (b.env_seed <= 10)].assign(config=c) for c, (tw, arr) in PUBLISHED.items()])
    pub = pub.assign(method=pub.method.map(names)).pivot_table(index=['config', 'instance', 'env_seed'], columns='method', values='cost')
    ref = pub['ICD-double (paper)']
    lines = ['| method | ' + ' | '.join(CONFIGS) + ' |', '|---' * (len(CONFIGS) + 1) + '|']
    gaps = ['| method | ' + ' | '.join(CONFIGS) + ' |', '|---' * (len(CONFIGS) + 1) + '|']
    ins = ['| method | ' + ' | '.join(CONFIGS) + ' |', '|---' * (len(CONFIGS) + 1) + '|']
    for m in names.values():
        lines.append(f'| {m} | ' + ' | '.join(f'{pub.loc[c, m].mean():,.0f}' for c in CONFIGS) + ' |')
    order = sorted(e.method.unique(), key=lambda m: (not m.startswith('rule'), m))
    for m in order:
        cells, gap, old = [], [], []
        for c in CONFIGS:
            x = e[(e.method == m) & (e.config == c)]
            if not len(x):
                cells.append('—'), gap.append('—'), old.append('—')
                continue
            seeds = x.groupby('train_seed').cost.mean()
            mean = x.groupby(['map', 'env_seed']).cost.mean()
            r = ref.loc[c]
            r.index.names = mean.index.names
            diff = mean - r
            assert len(diff) == 60 and diff.notna().all()
            n = f' ({len(seeds)})' if not m.startswith('rule') and len(seeds) != 10 else ''
            cells.append(f'{seeds.mean():,.0f}' + (f' ± {seeds.std(ddof=1):,.0f}' if len(seeds) > 1 else '') + n)
            gap.append(f'{100 * (mean.mean() / r.mean() - 1):+.1f}% ± {100 * diff.std(ddof=1) / np.sqrt(60) / r.mean():.1f}' + (
                '' if m.startswith('rule') else f'; {int((seeds < r.mean()).sum())}/{len(seeds)}'))
            old.append(f'{x.insertion.mean() / x.cost.mean():.2f}' if x.insertion.sum() else '—')
        lines.append(f'| {m} | ' + ' | '.join(cells) + ' |')
        gaps.append(f'| {m} | ' + ' | '.join(gap) + ' |')
        ins.append(f'| {m} | ' + ' | '.join(old) + ' |')
    text = '\n'.join(['# DDWP with good routes', '',
        f'Mean driving time over the 60 test episodes (6 maps x environment seeds 1-10), lower is better; ± is the standard deviation over 10 training seeds (their number in brackets if fewer).',
        f'Our methods: stored decisions, every wave routed by PyVRP 0.6.3 ({a.iterations} iterations) and by good_routes.py (100 steps per request), the shorter routes count.  "(paper)": per-episode costs published in dynamic-dispatch-waves/data/benchmark.csv, 120 s per wave.', '', *lines, '',
        '## Difference to ICD-double', '', 'Paired over the 60 episodes, ± one standard error; then the number of training seeds that are cheaper than ICD-double.', '', *gaps, '',
        '## Plain insertion routes / good routes', '', 'Cost of the plain insertion heuristic over the cost of the good routes, for the same decisions.', '', *ins, ''])
    (a.out / 'DDWP_GOOD.md').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
