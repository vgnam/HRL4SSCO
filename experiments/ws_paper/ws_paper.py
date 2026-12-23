#!/usr/bin/env python
"""Re-run the experiments of the WS-option paper with the authors' released code.

Paper: Feng et al., "Sequential Stochastic Combinatorial Optimization Using
Hierarchical Reinforcement Learning" (ICLR 2025, arXiv 2502.05537).
Code under test: IM/ (adaptive influence maximization) and RPP/ (route planning),
used unmodified.  This file only drives them.

What is run (paper table -> job kind):
  Table 1  AIM n=200, (T,K) in {(10,10),(10,20),(10,30),(20,10)}   aim_ws + aim_base
  Table 3  one layer swapped for a fixed rule                      extra policy pairs in aim_ws
  Table 4  AIM trained on 50-100 nodes, tested on 200..1000        aim_ws (gen) + aim_base
  Table 9  sleep stage = 1/3, 1/2, 2/3 of the epochs               aim_ws (sleep)
  Table 2  RPP n=100, same four (T,K)                              rpp_ws + rpp_base
  Table 7  RPP tested on 200..1000                                 rpp_ws (T=10,K=20) + rpp_base
Not run: Table 8 (power2500 graph is not released) and Table 10 (the
"non-simplified option" variant is not in the released code).

Protocol (the paper states neither the number of test instances nor seeds):
  * training exactly as the authors' train_model: 20 epochs x 10 episodes;
  * several training seeds per configuration;
  * AIM test: 100 fixed graphs (seed 700000+i), each edge's coin drawn once
    (seed 800000+i), so every policy sees the same world on the same graph;
  * RPP test: 100 fixed instances (seed 700000+i), profit drift seeded 900000+i.

Deviations that had to be made so the released code runs at all:
  * nx.to_numpy_matrix (removed in networkx 3) -> nx.to_numpy_array;
  * tensorboard writer replaced by a jsonl logger;
  * torch_geometric and RPP's missing graph_encoder module are stubbed: the
    classes that need them are not used by the released Agent;
  * RPP/Main.py ships with training commented out; here train_model is called;
  * Table 4 only: n is drawn per epoch from [50,100]; replay buffers are cleared
    at each epoch because the released code cannot batch states of different size.
"""
import argparse
import copy
import csv
import json
import os
import random
import subprocess
import sys
import threading
import time
import types
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TK = [(10, 10), (10, 20), (10, 30), (20, 10)]
GEN_N = [200, 400, 700, 1000]
AIM_HEUR = [(b, s) for b in ('average', 'normal', 'static') for s in ('degree', 'score')]
AIM_PAIRS = [('agent', 'agent'), ('average', 'agent'), ('normal', 'agent'), ('static', 'agent'),
             ('agent', 'score'), ('agent', 'degree')]


def label_of(bp, sp):
    return 'WS-option' if (bp, sp) == ('agent', 'agent') else bp + '-' + sp


# --------------------------------------------------------------------------- jobs
def job_list(shard, seeds, n_test, n_test_large, epochs, iters, smoke=False):
    """cost = rough seconds on one laptop core, only used to order and balance jobs."""
    tk = TK if not smoke else [(10, 10)]
    gen_n = GEN_N if not smoke else [200, 400]
    common = dict(epochs=epochs, iters=iters)

    def nt(n):
        return n_test if n <= 200 else n_test_large

    # ---- AIM
    aim = []
    for T, K in tk:
        aim.append(dict(id=f'aim_base_n200_T{T}_K{K}', kind='aim_base', n=200, T=T, K=K, n_test=nt(200), cost=15))
        for s in seeds:
            aim.append(dict(id=f'aim_ws_T{T}_K{K}_s{s}', kind='aim_ws', T=T, K=K, seed=s, n_train=200,
                            sleep=[1, 2], test_n=[200], n_test={'200': nt(200)}, pairs='all',
                            cost=630 + 38 * (K - 10), **common))
    for num, den in ([1, 3], [2, 3]):
        for s in seeds:
            aim.append(dict(id=f'aim_sleep{num}{den}_T10_K20_s{s}', kind='aim_ws', T=10, K=20, seed=s,
                            n_train=200, sleep=[num, den], test_n=[200], n_test={'200': nt(200)},
                            pairs='all', cost=1000, **common))
    gen = []
    for n in gen_n[1:]:
        gen.append(dict(id=f'aim_base_n{n}_T10_K20', kind='aim_base', n=n, T=10, K=20, n_test=nt(n), cost=n / 8))
    for s in seeds:
        gen.append(dict(id=f'aim_gen_T10_K20_s{s}', kind='aim_ws', T=10, K=20, seed=s, n_train=[50, 100],
                        sleep=[1, 2], test_n=gen_n, n_test={str(n): nt(n) for n in gen_n}, pairs='ws',
                        cost=4500, **common))
    # ---- RPP
    rpp = []
    for T, K in tk:
        test_n = [100] + (gen_n if (T, K) == (10, 20) or smoke else [])
        for n in test_n:
            rpp.append(dict(id=f'rpp_base_n{n}_T{T}_K{K}', kind='rpp_base', n=n, T=T, K=K,
                            n_test=nt(n), cost=(600 + 4.4 * n) * T / 10))
        for s in seeds:
            rpp.append(dict(id=f'rpp_ws_T{T}_K{K}_s{s}', kind='rpp_ws', T=T, K=K, seed=s, n_train=100,
                            test_n=test_n, n_test={str(n): nt(n) for n in test_n},
                            cost=190 + 760 * (len(test_n) > 1), **common))
    groups = dict(aim=aim, gen=gen, rpp=rpp)
    picked = []
    for part in shard.split('+'):
        picked += groups[part]
    return sorted(picked, key=lambda j: -j['cost'])


# --------------------------------------------------------------------------- worker
def stub_modules(job_dir):
    import torch

    class LocalWriter:
        def __init__(self, **kw):
            self.log = open(job_dir / 'train.jsonl', 'a')

        def add_scalar(self, key, value, epoch):
            self.log.write(json.dumps(dict(epoch=epoch, metric=key, value=float(value))) + '\n')
            self.log.flush()

        def close(self):
            self.log.close()

    tb = types.ModuleType('torch.utils.tensorboard')
    tb.SummaryWriter = LocalWriter
    sys.modules['torch.utils.tensorboard'] = tb

    class GATConv(torch.nn.Module):  # only referenced by the unused Encoder class
        def __init__(self, *a, **k):
            super().__init__()

    pyg, pygnn = types.ModuleType('torch_geometric'), types.ModuleType('torch_geometric.nn')
    pygnn.GATConv, pyg.nn = GATConv, pygnn
    sys.modules['torch_geometric'], sys.modules['torch_geometric.nn'] = pyg, pygnn
    sys.modules['graph_encoder'] = types.ModuleType('graph_encoder')  # missing from the release
    return LocalWriter


def summarise(rows, **meta):
    import numpy as np
    a = np.array([[r['reward'], r['discounted'], r['seconds']] for r in rows], dtype=float)
    out = dict(meta, n=len(rows), reward=float(a[:, 0].mean()),
               sd=float(a[:, 0].std(ddof=1)) if len(rows) > 1 else 0.0,
               discounted=float(a[:, 1].mean()), seconds=float(a[:, 2].mean()))
    for k in ('violations', 'unspent'):
        if k in rows[0]:
            out[k] = int(sum(r[k] for r in rows))
    return out


def write_rows(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def aim_job(job, src, job_dir):
    import numpy as np
    import networkx as nx
    import torch
    sys.path.insert(0, str(src / 'IM'))
    if not hasattr(nx, 'to_numpy_matrix'):
        nx.to_numpy_matrix = nx.to_numpy_array
    writer_cls = stub_modules(job_dir)
    from Agent import Agent
    from Env import Env

    class FixedEdges(Env):
        """Each directed edge's coin is drawn once; a node tries to transmit once."""

        def step(self, state, action):
            self.violations += len(action) - len(set(action)) + sum(1 for a in action if not state[a, 0])
            active = self.get_nodes_type(state, 'active') + list(action)
            self.hits = {v for u in active for v in self.live[u]}
            return super().step(state, action)

        def activate_nodes(self, nodes):
            return sorted(set(nodes) & self.hits)

    def reset(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    T, K = job['T'], job['K']
    eval_eps = job.get('eval_eps', 0)
    results = []

    def evaluate(agent, n, bp, sp, n_test, tag=''):
        agent.eval()
        label = label_of(bp, sp)
        rows = []
        with torch.no_grad():
            for i in range(n_test):
                g = nx.erdos_renyi_graph(n, .01, directed=True, seed=700000 + i)
                agent.set_graph(g)
                env = FixedEdges(g, budget=K, T=T)
                env.violations = 0
                agent.env = env
                rng = random.Random(800000 + i)
                env.live = [[v for v in g[u] if rng.random() < 1 / g.in_degree(v)] for u in range(n)]
                if eval_eps:
                    np.random.seed(810000 + i)
                start = time.perf_counter()
                _, _, acts, rews, _, disc = agent.run_episode(
                    budget_policy=bp, seeding_policy=sp, beam_search=(sp == 'agent'), epsilon=eval_eps)
                rows.append(dict(graph_seed=700000 + i, edge_seed=800000 + i, reward=int(sum(rews)),
                                 discounted=float(disc), seconds=time.perf_counter() - start,
                                 violations=env.violations, unspent=K - sum(map(len, acts)),
                                 budgets=json.dumps([len(a) for a in acts]),
                                 actions=json.dumps(acts, default=int)))
        write_rows(job_dir / f'{label}_n{n}{tag}.csv', rows)
        s = summarise(rows, policy=label, problem='AIM', n_nodes=n, T=T, K=K)
        results.append(s)
        print('EVAL', json.dumps(s), flush=True)

    if job['kind'] == 'aim_base':
        reset(0)
        n = job['n']
        agent = Agent(Env(nx.erdos_renyi_graph(n, .01, directed=True), budget=K, T=T))
        for bp, sp in AIM_HEUR:
            evaluate(agent, n, bp, sp, job['n_test'])
        return results

    seed, n_train = job['seed'], job['n_train']
    fixed_n = isinstance(n_train, int)
    reset(seed)
    agent = Agent(Env(nx.erdos_renyi_graph(n_train if fixed_n else n_train[1], .01, directed=True), budget=K, T=T))
    start = time.perf_counter()
    if job.get('load'):
        agent.load_state_dict(torch.load(job['load'], map_location='cpu'))
    elif fixed_n and job['sleep'] == [1, 2]:
        agent.train_model(num_epochs=job['epochs'], num_iterations=job['iters'])  # the authors' loop, untouched
    else:
        # Same loop as Agent.train_model, with the sleep fraction and the graph size exposed.
        writer = writer_cls()
        num, den = job['sleep']
        for epoch in range(job['epochs']):
            asleep = epoch < np.floor(job['epochs'] * num / den)
            bp = 'average' if asleep else 'agent'
            n = n_train if fixed_n else int(np.random.randint(n_train[0], n_train[1] + 1))
            if not fixed_n:  # states of another size cannot be replayed by the released code
                agent.memory.memory.clear()
                agent.memory_sub.memory.clear()
            agent.set_graph(nx.erdos_renyi_graph(n=n, p=0.01, directed=True))
            losses, losses_sub, train_r, test_r = [], [], [], []
            for _ in range(job['iters']):
                loss, loss_sub, r = agent.update_q_function(budget_policy=bp, seeding_policy='agent')
                losses.append(loss), losses_sub.append(loss_sub), train_r.append(r)
                agent.eval()
                test_r.append(agent.run_episode(budget_policy=bp, seeding_policy='agent', epsilon=0)[5])
            for key, val in (('Train_loss', losses), ('Train_loss_sub', losses_sub),
                             ('Train_cumulative Reward', train_r), ('Test cumulative Reward', test_r)):
                writer.add_scalar(key, np.mean(val), epoch)
            print(f'Epoch {epoch}, n: {n}, policy: {bp}, MSE loss: {np.mean(losses)}, MSE loss_sub: '
                  f'{np.mean(losses_sub)}, train average reward: {np.mean(train_r)}, '
                  f'test average cumulative reward: {np.mean(test_r)}', flush=True)
        writer.close()
    train_seconds = time.perf_counter() - start
    torch.save(agent.state_dict(), job_dir / 'ws.pt')
    print('TRAINED', round(train_seconds, 1), 's', flush=True)
    pairs = (AIM_PAIRS if job['pairs'] == 'all' else AIM_PAIRS[:1] if job['pairs'] == 'ws'
             else [tuple(x) for x in job['pairs']])
    for n in job['test_n']:
        for bp, sp in (pairs if n == job['test_n'][0] else AIM_PAIRS[:1]):
            evaluate(agent, n, bp, sp, job['n_test'][str(n)])
    for r in results:
        r.update(seed=seed, n_train=n_train, sleep=job['sleep'], train_seconds=train_seconds,
                 iters=job['iters'], eval_eps=eval_eps)
    return results


def rpp_job(job, src, job_dir):
    import numpy as np
    import torch
    sys.path.insert(0, str(src / 'RPP'))
    stub_modules(job_dir)
    from Agent import Agent
    from Env import Env
    from Baselines import GA, Greedy

    class TrackedGA(GA):
        """The authors' GA.run, unchanged in behaviour, that also keeps the individual
        which actually achieved best_fitness (the release indexes the next generation)."""

        def run(self):
            population = self.init_population()
            best_solution, best_fitness = None, -float('inf')
            for generation in range(self.num_generations):
                fitness_scores = [self.eval_fitness(individual) for individual in population]
                current_best_fitness = max(fitness_scores)
                if current_best_fitness > best_fitness:
                    best_fitness = current_best_fitness
                    best_solution = copy.deepcopy(population[fitness_scores.index(current_best_fitness)])
                new_population = []
                for _ in range(self.population_size // 2):
                    parent1 = self.select_parents(population, fitness_scores)
                    parent2 = self.select_parents(population, fitness_scores)
                    child1, child2 = self.crossover(parent1, parent2)
                    new_population.extend([self.mutate(child1), self.mutate(child2)])
                population = new_population
            return best_solution, best_fitness

    def reset(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def instance(n, i):
        rng = np.random.RandomState(700000 + i)
        return rng.rand(n, 2) * 100, rng.uniform(0.5, 1.0, n)

    T, K = job['T'], job['K']
    results = []

    def record(rows, label, n):
        write_rows(job_dir / f'{label}_n{n}.csv', rows)
        s = summarise(rows, policy=label, problem='RPP', n_nodes=n, T=T, K=K)
        results.append(s)
        print('EVAL', json.dumps(s), flush=True)

    if job['kind'] == 'rpp_base':
        n = job['n']
        greedy_rows, ga_rows, ga_re_rows = [], [], []
        for i in range(job['n_test']):
            loc, profit = instance(n, i)
            env = Env(loc=loc, initial_profit=profit, budget=K, T=T)
            reset(900000 + i)
            start = time.perf_counter()
            plan, reward = Greedy(env).run()
            greedy_rows.append(dict(inst_seed=700000 + i, reward=float(reward), discounted=float(reward),
                                    seconds=time.perf_counter() - start, budgets=json.dumps(plan)))
            reset(910000 + i)
            start = time.perf_counter()
            best, fitness = TrackedGA(env).run()
            seconds = time.perf_counter() - start
            budgets = json.dumps([int(sum(day)) for day in best])
            # what the authors' script reports: the best (noisy) fitness seen during the search
            ga_rows.append(dict(inst_seed=700000 + i, reward=float(fitness), discounted=float(fitness),
                                seconds=seconds, budgets=budgets))
            # the same plan played once more on the common noise stream
            reset(900000 + i)
            env.reset()
            again = 0.0
            for day in best:
                again += env.step([j for j, x in enumerate(day) if x == 1])[1]
            ga_re_rows.append(dict(inst_seed=700000 + i, reward=float(again), discounted=float(again),
                                   seconds=seconds, budgets=budgets))
            if (i + 1) % 10 == 0:
                print('instance', i + 1, flush=True)
        record(greedy_rows, 'greedy', n)
        record(ga_rows, 'GA', n)
        record(ga_re_rows, 'GA-replayed', n)
        return results

    seed, n_train = job['seed'], job['n_train']
    reset(seed)
    agent = Agent(env=Env(loc=np.random.rand(n_train, 2) * 100, budget=K, T=T))
    start = time.perf_counter()
    agent.train_model(num_epochs=job['epochs'], num_iterations=job['iters'])  # commented out in RPP/Main.py
    train_seconds = time.perf_counter() - start
    torch.save(agent.state_dict(), job_dir / 'ws.pt')
    print('TRAINED', round(train_seconds, 1), 's', flush=True)
    agent.eval()
    agent.discount = 1.0  # as RPP/Main.py does before testing
    for n in job['test_n']:
        rows = []
        with torch.no_grad():
            for i in range(job['n_test'][str(n)]):
                loc, profit = instance(n, i)
                agent.set_loc(loc)
                agent.env.initial_profit = profit.copy()
                agent.env.budget, agent.env.T = K, T
                reset(900000 + i)
                start = time.perf_counter()
                _, _, _, acts, rews, _, cum = agent.run_episode(beam_search=True)
                rows.append(dict(inst_seed=700000 + i, reward=float(sum(rews)), discounted=float(cum),
                                 seconds=time.perf_counter() - start,
                                 unspent=K - sum(map(len, acts)),
                                 budgets=json.dumps([len(a) for a in acts]),
                                 actions=json.dumps(acts, default=int)))
        record(rows, 'WS-option', n)
    for r in results:
        r.update(seed=seed, n_train=n_train, train_seconds=train_seconds, iters=job['iters'])
    return results


def run_one(job, src, out, threads):
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = '1'
    if not job.get('gpu'):
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    import numpy
    import networkx
    import torch
    torch.set_num_threads(threads)
    job_dir = out / job['id']
    job_dir.mkdir(parents=True, exist_ok=True)
    print('JOB', json.dumps(job), flush=True)
    print('VERSIONS python', sys.version.split()[0], 'torch', torch.__version__, 'numpy', numpy.__version__,
          'networkx', networkx.__version__, 'cuda', torch.cuda.is_available(), flush=True)
    start = time.time()
    results = (aim_job if job['kind'].startswith('aim') else rpp_job)(job, src, job_dir)
    payload = dict(job=job, results=results, seconds=time.time() - start,
                   versions=dict(torch=torch.__version__, numpy=numpy.__version__, networkx=networkx.__version__))
    tmp = job_dir / 'result.json.tmp'
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(job_dir / 'result.json')
    print('DONE', round(payload['seconds'], 1), 's', flush=True)


# --------------------------------------------------------------------------- driver
def pack(out, archive):
    tmp = Path(str(archive) + '.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():
                z.write(p, p.relative_to(out).as_posix())
    tmp.replace(archive)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', default='aim+gen+rpp', help="'+'-joined subset of aim, gen, rpp")
    ap.add_argument('--seeds', default='42,43,44,45,46')
    ap.add_argument('--n-test', type=int, default=100)
    ap.add_argument('--n-test-large', type=int, default=100, help='test instances for n > 200')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--iters', type=int, default=10)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--out', default='runs_ws_paper')
    ap.add_argument('--src', default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument('--archive', default='', help='zip of --out, refreshed after every job')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--only', default='', help='comma-separated job ids')
    ap.add_argument('--jobs-file', default='', help='JSON list of job dicts to run instead of the paper set')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--one', default='', help=argparse.SUPPRESS)
    a = ap.parse_args()
    out, src = Path(a.out).resolve(), Path(a.src).resolve()
    if a.one:
        return run_one(json.loads(a.one), src, out, a.threads)

    if a.jobs_file:
        jobs = json.loads(Path(a.jobs_file).read_text())
    else:
        jobs = job_list(a.shard, [int(s) for s in a.seeds.split(',')], a.n_test, a.n_test_large,
                        a.epochs, a.iters, a.smoke)
    if a.only:
        jobs = [j for j in jobs if j['id'] in a.only.split(',')]
    if a.list:
        for j in jobs:
            print(j['id'])
        return print(len(jobs), 'jobs')
    out.mkdir(parents=True, exist_ok=True)
    lock, t0, failed = threading.Lock(), time.time(), []
    print(f'{len(jobs)} jobs, {a.workers} workers, out={out}', flush=True)

    def launch(job):
        d = out / job['id']
        d.mkdir(parents=True, exist_ok=True)
        if (d / 'result.json').exists():
            return
        start = time.time()
        with open(d / 'log.txt', 'w') as log:
            rc = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--one', json.dumps(job),
                                 '--out', str(out), '--src', str(src), '--threads', str(a.threads)],
                                stdout=log, stderr=subprocess.STDOUT).returncode
        with lock:
            print(f'[{(time.time() - t0) / 60:7.1f} min] {job["id"]:34s} rc={rc} {time.time() - start:7.0f}s',
                  flush=True)
            if rc:
                failed.append(job['id'])
                print((d / 'log.txt').read_text(errors='replace')[-3000:], flush=True)
            if a.archive:
                pack(out, Path(a.archive))

    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(launch, jobs))
    summary = []
    for j in jobs:
        f = out / j['id'] / 'result.json'
        if f.exists():
            summary += [dict(r, job=j['id']) for r in json.loads(f.read_text())['results']]
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    if a.archive:
        pack(out, Path(a.archive))
    print(f'FINISHED {len(jobs) - len(failed)}/{len(jobs)} ok in {(time.time() - t0) / 60:.1f} min; '
          f'failed: {failed}', flush=True)
    for r in summary:
        print(f"{r['job']:34s} {r['policy']:14s} n={r['n_nodes']:<5d} reward {r['reward']:8.2f} "
              f"sd {r['sd']:6.2f} disc {r['discounted']:8.2f}", flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
