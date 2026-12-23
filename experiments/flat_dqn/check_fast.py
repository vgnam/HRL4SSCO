#!/usr/bin/env python
"""The sparse product of flat_dqn.py on the CPU trains the same network as torch.sparse.mm did, to the last bit or nearly.

    python check_fast.py <flat_dqn.py of the 200-episode runs> aim|rpp|dsirp|ddwp [learn_every] [cuda]
"""
import importlib.util
import os
import sys
import time
from pathlib import Path

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import flat_dqn as new
from run import find_root
from tasks import make_problem, seed_all

torch.set_num_threads(1)
spec = importlib.util.spec_from_file_location('flat_dqn_old', sys.argv[1])
old = importlib.util.module_from_spec(spec)
sys.modules['flat_dqn_old'] = old
spec.loader.exec_module(old)
name, every = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1
device = sys.argv[4] if len(sys.argv) > 4 else 'cpu'
cfg, episodes, cap = dict(aim=(dict(T=10, K=20, n=200), 4, 0), rpp=(dict(T=10, K=20, n=100), 4, 0),
                          dsirp=(dict(config='n20'), 2, 0), ddwp=(dict(config='TW2'), 2, 16))[name]
runs = []
for module in (old, new):
    seed_all(0)
    problem = make_problem(name, find_root(name, ''), **dict(dict(n_test=2, variant='C', config=''), **cfg))
    agent = module.FlatDQN(problem.n_feat, problem.n_glob, problem.n_adj, seed=0, learn_every=every, max_updates_per_day=cap, device=device)
    start = time.perf_counter()
    history = agent.train(problem.train_stream(np.random.default_rng(0), episodes), episodes)
    runs.append((agent, [h['score'] for h in history], time.perf_counter() - start))
(a, sa, ta), (b, sb, tb) = runs
gap = max(float((x - y).abs().max()) for x, y in zip(a.net.parameters(), b.net.parameters()))
steps = b.micro_steps
print(f'{name} learn_every {every} {device}: {steps} steps, {a.updates} / {b.updates} updates, {ta:.1f} -> {tb:.1f} s ({ta / tb:.2f}x), '
      f'same scores {np.allclose(sa, sb)}, largest weight difference {gap:.1e}')
assert a.updates == b.updates and np.allclose(sa, sb) and gap < 1e-4
