#!/usr/bin/env python
"""Checks of rl.py: the batched forward passes reproduce what the policy computed when it acted, GAE is right,
and the gradient raises the probability of what earned more.   python check_rl.py

Every problem runs in a process of its own: AIM and RPP both have a module called Env."""
import os
import subprocess
import sys
from pathlib import Path

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'flat_dqn')]
import numpy as np
import torch

import core
import rl
from main import make_problem
from run import find_root
from tasks import seed_all

torch.set_num_threads(1)


def agent_for(problem, base):
    rng = np.random.default_rng(0)
    norm = core.calibrate(problem, problem.train_worlds(rng, 2), rng, core.Cfg(M=2, SWAPS=0))
    args = problem.n_feat, problem.n_glob, problem.d, 64
    return rl.Agent(core.Planner(*args, 3), core.Decoder(*args), norm, base, problem.scale, rl.Critic(*args))


CASES = [('aim', dict(T=5, K=8, n=100), 64), ('rpp', dict(T=5, K=8, n=40), 64), ('rpp', dict(T=3, K=9, n=40), 2),
         ('dsirp', dict(config='n20'), 0), ('ddwp', dict(config='TW2'), 0)]


def main(only):
    for name, cfg, steps in (c for c in CASES if c[0] == only):
        seed_all(0)
        problem, base = make_problem(name, find_root(name, ''), dict(dict(config=''), **cfg, n_test=2)), core.Cfg()
        base.MAX_STEPS = steps or getattr(problem, 'max_steps', base.MAX_STEPS)      # 2: several elements are drawn per pass
        if name == 'dsirp':
            problem.scale = 20.0
        agent = agent_for(problem, base)
        with torch.no_grad():
            agent.planner.budget[-1].weight.mul_(3)
            agent.log_sharp.fill_(0.4)
        eps = [rl.play_episode(w, agent, True) for w in problem.train_worlds(np.random.default_rng(1), 6 if name in ('aim', 'rpp') else 2)]
        items = [s for ep, _ in eps for s in ep]
        for ep, total in eps:
            assert abs(sum(s['r'] for s in ep) - total) < 1e-6 * max(1, abs(total)), 'rewards are lost'
        g = rl.Graphs([s['t'] for s in items])
        with torch.no_grad():
            h, hg = rl.encode(agent.planner.enc, g)
            one = torch.stack([agent.planner.enc(*s['t'])[1] for s in items])
            lb, lg, ent = rl.planner_logp(agent.planner, hg, items, problem.scale)
            rows = [(k, *r[:3]) for k, s in enumerate(items) for r in s['rows']]
            ha, hd = rl.encode(agent.decoder.enc, g)
            lp, _ = rl.passes_logp(agent.decoder, ha, hd, g, rows, agent.log_sharp.exp())
        err = dict(encoder=float((hg - one).abs().max()), size=float((lb - torch.tensor([s['lb'] for s in items])).abs().max()),
                   effect=float((lg - torch.tensor([s['lg'] for s in items])).abs().max()),
                   elements=float((lp - torch.tensor([r[3] for s in items for r in s['rows']])).abs().max()))
        assert max(err.values()) < 2e-3, err
        hyper = rl.RLCfg(LAM=1.0)
        rl.advantages([ep for ep, _ in eps], hyper)        # lambda 1, gamma 1: advantage = return to go - value
        for ep, _ in eps:
            for i, s in enumerate(ep):
                assert abs(s['adv'] - (sum(q['r'] for q in ep[i:]) - s['v'])) < 1e-6 * max(1, abs(s['v']))
        free = [s for s in items if s['lo'] < s['hi']]
        few = sorted(s['b'] / s['hi'] for s in free)[len(free) // 3]     # share of the feasible elements that is taken
        for s in items:                                    # small sets are made to look good: their probability must rise
            s['a'], s['ret'] = (1.0 if s['b'] / s['hi'] <= few else -1.0), 0.0
        opts = [torch.optim.Adam(m.parameters(), lr=3e-4) for m in (agent.planner, agent.decoder, agent.critic)]
        small = torch.tensor([s['b'] / s['hi'] <= few and s['lo'] < s['hi'] for s in items])
        assert 0 < int(small.sum()) < len(items)
        rl.learn(agent, items, hyper, np.random.default_rng(0), opts, 1.0)
        with torch.no_grad():
            new = rl.planner_logp(agent.planner, rl.encode(agent.planner.enc, g)[1], items, problem.scale)[0]
        assert float((new - lb)[small].mean()) > 0
        print(name, cfg, f'MAX_STEPS {base.MAX_STEPS}: {len(items)} decisions, {len(rows)} passes, errors',
              {k: f'{v:.1e}' for k, v in err.items()}, f'log p of {int(small.sum())} small sets (b {[s["b"] for s in items][:6]}..) {float((new - lb)[small].mean()):+.3f}: ok')


if __name__ == '__main__':
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        jobs = [subprocess.Popen([sys.executable, '-B', __file__, name]) for name in ('aim', 'rpp', 'dsirp', 'ddwp')]
        sys.exit(max(j.wait() for j in jobs))
