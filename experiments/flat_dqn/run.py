#!/usr/bin/env python
"""Train the flat DQN baseline on one problem configuration and evaluate it.

    python run.py --problem aim   --T 10 --K 20 --seed 42 --out runs/flat/aim_T10_K20_s42
    python run.py --problem rpp   --T 10 --K 20 --seed 42 --out ...
    python run.py --problem dsr   --variant A   --seed 42 --out ...   (needs experiments/ws_source)
    python run.py --problem dsirp               --seed 42 --out ...   (needs experiments/ws_routing, tmp/ws_dsirp_data)
    python run.py --problem ddwp                --seed 42 --out ...   (needs dynamic-dispatch-waves, tmp/ws_deps)

Training uses as many episodes as WS-option does (20 epochs x 10 episodes = 200) and a new
training instance every 10 episodes.  The test sets are the ones the other baselines use:
AIM and RPP the fixed banks of ws_paper.py, DSR the development networks 0-11 x 8 runs,
DSIRP and DDWP the test episodes of experiments/ws_routing.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEEDS = dict(aim='IM', rpp='RPP', dsr='experiments/ws_source/DSR', dsirp='experiments/ws_routing',
             ddwp='experiments/ws_routing')
DEFAULTS = dict(aim=dict(T=10, K=20, n=200), rpp=dict(T=10, K=20, n=100), dsr=dict(T=15, K=20, cap=4),
                dsirp={}, ddwp={})


def find_root(problem, given):
    """The checkout that holds the problem's code: this one, or the main checkout of a worktree."""
    if given:
        return Path(given).resolve()
    candidates = [HERE.parents[1]]
    if '.claude' in HERE.parts:
        candidates.append(Path(*HERE.parts[:HERE.parts.index('.claude')]))
    for c in candidates:
        if (c / NEEDS[problem]).exists():
            return c
    raise SystemExit(f'{NEEDS[problem]} not found under {candidates}; pass --root')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--problem', required=True, choices=list(NEEDS))
    ap.add_argument('--root', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--episodes', type=int, default=200)
    ap.add_argument('--T', type=int)
    ap.add_argument('--K', type=int)
    ap.add_argument('--n', type=int)
    ap.add_argument('--cap', type=int)
    ap.add_argument('--variant', choices=['C', 'Q', 'A'], default='C')
    ap.add_argument('--config', default='', help='DSIRP / DDWP setting, see routing_configs.py')
    ap.add_argument('--n-test', type=int, default=100)
    ap.add_argument('--test-sizes', default='', help='comma-separated node counts (AIM, RPP)')
    ap.add_argument('--n-train', default='', help='lo,hi: draw the size of each training instance (AIM, RPP)')
    ap.add_argument('--max-test', type=int, default=0, help='stop after this many test episodes (smoke runs)')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--device', default='cpu', help="cpu, cuda, or auto = cuda when a small update works on it")
    ap.add_argument('--eval-only', action='store_true')
    for name, default in (('lr', 1e-3), ('gamma', 0.99), ('eps-start', 0.9), ('eps-end', 0.05), ('eps-frac', 0.7)):
        ap.add_argument('--' + name, type=float, default=default)
    for name, default in (('batch', 32), ('buffer', 10000), ('target-every', 100), ('hidden', 64), ('rounds', 2),
                          ('learn-every', 1), ('max-updates-per-day', 0)):
        ap.add_argument('--' + name, type=int, default=default)
    a = ap.parse_args()

    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = str(a.threads)
    import numpy as np
    import torch
    sys.path.insert(0, str(HERE))
    from flat_dqn import FlatDQN
    from tasks import make_problem, seed_all
    torch.set_num_threads(a.threads)

    root, out = find_root(a.problem, a.root), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(DEFAULTS[a.problem])
    for key in ('T', 'K', 'n', 'cap'):
        if getattr(a, key) is not None and key in cfg:
            cfg[key] = getattr(a, key)
    cfg.update(n_test=a.n_test, variant=a.variant, config=a.config)
    if a.test_sizes:
        cfg['test_sizes'] = [int(s) for s in a.test_sizes.split(',')]
    if a.n_train:
        cfg['n_train'] = [int(s) for s in a.n_train.split(',')]
    device = a.device
    if device != 'cpu':
        try:                                              # a GPU this torch build cannot use fails here, not mid-run
            probe = torch.nn.Linear(4, 4).to('cuda')
            index = torch.tensor([[0, 1, 2], [1, 2, 0]], device='cuda')
            sparse = torch.sparse_coo_tensor(index, torch.ones(3, device='cuda'), (4, 4))
            torch.sparse.mm(sparse, probe(torch.ones(4, 4, device='cuda'))).sum().backward()
            device = 'cuda'
        except Exception as e:  # noqa
            if a.device == 'cuda':
                raise
            print('no usable GPU, running on the CPU:', type(e).__name__, str(e)[:200], flush=True)
            device = 'cpu'
    seed_all(a.seed)
    problem = make_problem(a.problem, root, **cfg)
    agent = FlatDQN(problem.n_feat, problem.n_glob, problem.n_adj, seed=a.seed, gamma=a.gamma, lr=a.lr,
                    batch=a.batch, buffer=a.buffer, target_every=a.target_every, eps_start=a.eps_start,
                    eps_end=a.eps_end, eps_frac=a.eps_frac, hidden=a.hidden, rounds=a.rounds,
                    learn_every=a.learn_every, max_updates_per_day=a.max_updates_per_day, device=device)
    log = open(out / 'log.txt', 'a', encoding='utf-8')

    def say(line):
        print(line, flush=True)
        print(line, file=log, flush=True)

    say(f'flat DQN {a.problem} {cfg} seed {a.seed} root {root} torch {torch.__version__} numpy {np.__version__} '
        f'device {device}' + (f' ({torch.cuda.get_device_name(0)})' if device == 'cuda' else ''))
    start, train_seconds = time.perf_counter(), 0.0
    if not a.eval_only:
        history = agent.train(problem.train_stream(np.random.default_rng(a.seed), a.episodes), a.episodes,
                              lambda s: say(f'{time.perf_counter() - start:7.1f}s {s}'))
        train_seconds = time.perf_counter() - start
        with open(out / 'train.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)
        torch.save({k: v.cpu() for k, v in agent.net.state_dict().items()}, out / 'model.pt')
    agent.net.load_state_dict(torch.load(out / 'model.pt', map_location='cpu', weights_only=True))
    agent.net.eval()
    agent.sync_actor()

    rows, tested = [], []
    for meta, task in problem.test_set():
        tested.append(task)
        t0 = time.perf_counter()
        report, _ = agent.run_episode(task, eps=0.0)
        row = dict(meta, seconds=round(time.perf_counter() - t0, 4))
        row.update({k: json.dumps(v, default=int) if isinstance(v, (list, dict)) else v for k, v in report.items()})
        rows.append(row)
        if len(rows) % 20 == 0:
            say(f'tested {len(rows)}: mean score {np.mean([r["score"] for r in rows]):.3f}')
        if a.max_test and len(rows) >= a.max_test:
            break
    if hasattr(problem, 'finish'):
        problem.finish(out, tested, say)
    with open(out / 'episodes.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    groups = {}
    for r in rows:
        groups.setdefault(r.get('n', ''), []).append(r['score'])
    summary = [dict(policy='flat-DQN', problem=a.problem, n_nodes=n, episodes=len(v), score=float(np.mean(v)),
                    sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) for n, v in groups.items()]
    result = dict(problem=a.problem, config=cfg, seed=a.seed, episodes=a.episodes, args=vars(a),
                  higher_is_better=problem.higher_is_better, summary=summary, train_seconds=train_seconds,
                  device=device,
                  updates=agent.updates, micro_steps=agent.micro_steps,
                  versions=dict(torch=torch.__version__, numpy=np.__version__))
    (out / 'result.json').write_text(json.dumps(result, indent=1))
    for s in summary:
        say(f'RESULT {json.dumps(s)}')
    say(f'train {train_seconds:.1f}s, total {time.perf_counter() - start:.1f}s')


if __name__ == '__main__':
    main()
