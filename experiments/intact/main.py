#!/usr/bin/env python
"""Train INTACT on one problem configuration and evaluate it on the test set of the baselines.

    python main.py --problem aim   --T 10 --K 20 --n 200 --seed 42 --out runs/intact/aim_T10_K20_s42
    python main.py --problem rpp   --T 10 --K 20 --n 100 --seed 42 --out ...
    python main.py --problem dsirp --config p200_h10     --seed 42 --out ...
    python main.py --problem ddwp  --config TW2          --seed 42 --out ...

`--episodes` is the number of training episodes played in the real environment (200, as for
WS-option and the flat DQN).  Every state of those episodes additionally costs M hindsight solves
and CMAX x L simulated continuations; the baselines use no simulator beyond their episodes.
`--teacher-test N` also plays the first N test episodes with the online teacher (it samples
futures at every decision; the trained policy does not).
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'flat_dqn')]
DEFAULTS = dict(aim=dict(T=10, K=20, n=200), rpp=dict(T=10, K=20, n=100), dsirp={}, ddwp={})


def make_problem(name, root, cfg):
    if name == 'aim':
        from aim import AIM
        return AIM(root, **cfg)
    if name == 'rpp':
        from rpp import RPP
        return RPP(root, **cfg)
    from routing import make
    return make(name, root, **cfg)


def play(world, act):
    world.reset()
    while not world.done():
        state = world.state()
        world.play(act(state) if state.hi > 0 else [])
    return world.report()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--problem', required=True, choices=list(DEFAULTS))
    ap.add_argument('--root', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--episodes', type=int, default=200)
    ap.add_argument('--T', type=int)
    ap.add_argument('--K', type=int)
    ap.add_argument('--n', type=int)
    ap.add_argument('--config', default='')
    ap.add_argument('--n-test', type=int, default=100)
    ap.add_argument('--max-test', type=int, default=0)
    ap.add_argument('--teacher-test', type=int, default=0)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--decoder-steps', type=int, default=600)
    ap.add_argument('--planner-steps', type=int, default=900)
    for name in ('M', 'L', 'CMAX'):
        ap.add_argument('--' + name, type=int)
    for name in ('LAMBDA_C', 'LAMBDA_CTR', 'TAU'):
        ap.add_argument('--' + name, type=float)
    a = ap.parse_args()
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = str(a.threads)
    import numpy as np
    import torch
    import core
    from run import find_root            # experiments/flat_dqn/run.py
    from tasks import seed_all
    torch.set_num_threads(a.threads)

    root, out = find_root(a.problem, a.root), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(DEFAULTS[a.problem])
    for key in ('T', 'K', 'n'):
        if getattr(a, key) is not None and key in cfg:
            cfg[key] = getattr(a, key)
    cfg.update(n_test=a.n_test, config=a.config)
    hyper = core.Cfg(**{k: getattr(a, k) for k in ('M', 'L', 'CMAX', 'LAMBDA_C', 'LAMBDA_CTR', 'TAU')
                        if getattr(a, k) is not None})
    seed_all(a.seed)
    problem = make_problem(a.problem, root, cfg)
    for key, attr in (('MAX_STEPS', 'max_steps'), ('SWAPS', 'swaps')):   # problems with hundreds of elements per decision
        if hasattr(problem, attr):
            setattr(hyper, key, getattr(problem, attr))
    log = open(out / 'log.txt', 'a', encoding='utf-8')

    def say(line):
        print(line, flush=True)
        print(line, file=log, flush=True)

    say(f'INTACT {a.problem} {cfg} seed {a.seed} root {root} torch {torch.__version__} numpy {np.__version__}')
    start = time.perf_counter()
    base_scores = problem.choose_base(np.random.default_rng([a.seed, 1]))
    say(f'base policy {problem.base}: {json.dumps(base_scores)}')
    policy, info = core.train(problem, a.seed, a.episodes, hyper, say, decoder_steps=a.decoder_steps,
                              planner_steps=a.planner_steps)
    train_seconds = time.perf_counter() - start
    torch.save(dict(planner=policy.planner.state_dict(), decoder=policy.decoder.state_dict()), out / 'model.pt')

    def test(name, act, limit):
        rows, worlds = [], []
        for meta, world in problem.test_worlds():
            if limit and len(rows) >= limit:
                break
            t0, picks = time.perf_counter(), []

            def decide(state):
                info_ = {}
                action = act(state, info_)
                picks.append(info_)
                return action
            report = play(world, decide)
            worlds.append(world)
            row = dict(meta, seconds=round(time.perf_counter() - t0, 4))
            row.update({k: json.dumps(v, default=int) if isinstance(v, (list, dict)) else v for k, v in report.items()})
            if picks and picks[0]:
                row['intents_met'] = round(float(np.mean([p.get('met', False) for p in picks])), 4)
            rows.append(row)
            if len(rows) % 20 == 0:
                say(f'{name}: tested {len(rows)}: mean score {np.mean([r["score"] for r in rows]):.3f}')
        with open(out / f'{name}.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return rows, worlds

    rows, worlds = test('episodes', lambda s, i: policy.act(s, i), a.max_test)
    if hasattr(problem, 'finish'):
        problem.finish(out, worlds, say)
    test_seconds = time.perf_counter() - start - train_seconds
    groups = {}
    for r in rows:
        groups.setdefault(r.get('n', ''), []).append(r['score'])
    summary = [dict(policy='INTACT', problem=a.problem, n_nodes=n, episodes=len(v), score=float(np.mean(v)),
                    sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) for n, v in groups.items()]
    decisions = sum(len(json.loads(r['budgets'])) for r in rows if 'budgets' in r) or 1
    extra = {}
    brows, _ = test('base_episodes', lambda s, i: s.base_action(), a.max_test)      # the rule the rollouts continue with
    extra['base_test'] = dict(episodes=len(brows), score=float(np.mean([r['score'] for r in brows])))
    say(f'BASE {json.dumps(extra["base_test"])}')
    if a.teacher_test:
        trng = np.random.default_rng([a.seed, 2])
        t0 = time.perf_counter()
        trows, _ = test('teacher_episodes', lambda s, i: core.teacher_action(s, trng, hyper, policy.norm), a.teacher_test)
        tscore = [r['score'] for r in trows]
        same = [r['score'] for r in rows[:len(trows)]]
        extra['teacher'] = dict(episodes=len(trows), score=float(np.mean(tscore)), intact_same_episodes=float(np.mean(same)),
                                base_same_episodes=float(np.mean([r['score'] for r in brows[:len(trows)]])),
                                seconds_per_episode=(time.perf_counter() - t0) / len(trows))
        say(f'TEACHER {json.dumps(extra["teacher"])}')
    result = dict(problem=a.problem, config=cfg, seed=a.seed, episodes=a.episodes, args=vars(a), method='INTACT',
                  higher_is_better=problem.higher_is_better, summary=summary, train_seconds=train_seconds,
                  test_seconds=test_seconds, seconds_per_test_episode=test_seconds / len(rows), base=list(problem.base)
                  if isinstance(problem.base, tuple) else problem.base, base_scores=base_scores, train=info,
                  intents_met=float(np.mean([r['intents_met'] for r in rows if 'intents_met' in r] or [float('nan')])),
                  device='cpu', versions=dict(torch=torch.__version__, numpy=np.__version__), **extra)
    (out / 'result.json').write_text(json.dumps(result, indent=1, default=float))
    for s in summary:
        say(f'RESULT {json.dumps(s)}')
    say(f'RQ1 {json.dumps(info["rq1"])}')
    say(f'train {train_seconds:.1f}s, test {test_seconds:.1f}s')


if __name__ == '__main__':
    main()
