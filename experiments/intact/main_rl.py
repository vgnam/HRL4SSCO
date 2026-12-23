#!/usr/bin/env python
"""Train INTACT by reinforcement learning (rl.py) and evaluate it on the test set of the baselines.

    python main_rl.py --problem aim --T 20 --K 10 --n 200 --seed 42 --init <run folder of main.py> --out <folder>
    python main_rl.py --problem rpp --T 20 --K 10 --n 100 --seed 42 --init none --out <folder>

--init   a run folder of main.py (model.pt, result.json): start from the imitation-trained networks
         none: random weights; only the scale of the effects is measured, on two episodes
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--problem', required=True, choices=['aim', 'rpp', 'dsirp', 'ddwp'])
    ap.add_argument('--root', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--init', default='none')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--episodes', type=int, default=2000)
    for name in ('T', 'K', 'n'):
        ap.add_argument('--' + name, type=int)
    ap.add_argument('--config', default='')
    ap.add_argument('--n-test', type=int, default=100)
    ap.add_argument('--set', nargs='*', default=[], metavar='NAME=VALUE', help='settings of rl.RLCfg')
    a = ap.parse_args()
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = '1'
    import numpy as np
    import torch
    import core
    import rl
    from main import DEFAULTS, make_problem
    from run import find_root
    from tasks import seed_all
    torch.set_num_threads(1)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(DEFAULTS[a.problem])
    cfg.update({k: getattr(a, k) for k in ('T', 'K', 'n') if getattr(a, k) is not None and k in cfg})
    cfg.update(n_test=a.n_test, config=a.config)
    hyper = rl.RLCfg(**{k: type(getattr(rl.RLCfg, k))(float(v)) for k, v in (s.split('=') for s in a.set)})
    if a.problem in ('dsirp', 'ddwp') and not any(s.startswith('VALS=') for s in a.set):
        hyper.VALS = 0                                     # their episode generators have no separate validation seeds
    seed_all(a.seed)
    problem, base = make_problem(a.problem, find_root(a.problem, a.root), cfg), core.Cfg()
    for key, attr in (('MAX_STEPS', 'max_steps'), ('SWAPS', 'swaps')):
        if hasattr(problem, attr):
            setattr(base, key, getattr(problem, attr))
    log = open(out / 'log.txt', 'w', encoding='utf-8')

    def say(line):
        print(line, flush=True)
        print(line, file=log, flush=True)

    say(f'INTACT-RL {a.problem} {cfg} seed {a.seed} init {a.init} episodes {a.episodes} {a.set}')
    decoder = core.Decoder(problem.n_feat, problem.n_glob, problem.d, base.HIDDEN)
    planner = core.Planner(problem.n_feat, problem.n_glob, problem.d, base.HIDDEN, base.MIX)
    if a.init == 'none':
        rng = np.random.default_rng(a.seed)
        problem.choose_base(np.random.default_rng([a.seed, 1]))
        norm = core.calibrate(problem, problem.train_worlds(rng, 2), rng, base)
    else:
        old = json.loads((Path(a.init) / 'result.json').read_text())
        assert old['problem'] == a.problem and all(old['config'].get(k) == cfg.get(k) for k in ('T', 'K', 'n', 'config')), old['config']
        problem.base = tuple(old['base']) if isinstance(old['base'], list) else old['base']
        norm = core.Norm(old['train']['norm']['mean'], old['train']['norm']['std'])
        state = torch.load(Path(a.init) / 'model.pt')
        decoder.load_state_dict(state['decoder'])
        planner.load_state_dict(state['planner'])
    if a.problem == 'dsirp':
        problem.scale = float({'n20': 20, 'n50': 50, 'n100': 100}.get(a.config, 10))
    agent = rl.Agent(planner, decoder, norm, base, problem.scale, rl.Critic(problem.n_feat, problem.n_glob, problem.d, base.HIDDEN))
    info = rl.fit(problem, agent, a.seed, a.episodes, hyper, say)
    torch.save(dict(planner=planner.state_dict(), decoder=decoder.state_dict(), critic=agent.critic.state_dict(),
                    log_sharp=agent.log_sharp.detach()), out / 'model.pt')
    t0, rows = time.perf_counter(), []
    for meta, world in problem.test_worlds():
        world.reset()
        while not world.done():
            s = world.state()
            world.play(agent.act(s) if s.hi > 0 else [])
        rows.append(dict(meta, **{k: json.dumps(v, default=int) if isinstance(v, (list, dict)) else v for k, v in world.report().items()}))
    with open(out / 'episodes.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    score = float(np.mean([r['score'] for r in rows]))
    (out / 'result.json').write_text(json.dumps(dict(
        problem=a.problem, config=cfg, seed=a.seed, episodes=a.episodes, args=vars(a), method='INTACT-RL', score=score,
        n_test=len(rows), base=problem.base, train=info, norm=dict(mean=norm.mean.tolist(), std=norm.std.tolist()),
        test_seconds=time.perf_counter() - t0), indent=1, default=float))
    say(f'RESULT {score:.4f} on {len(rows)} test episodes')


if __name__ == '__main__':
    main()
