#!/usr/bin/env python
"""One run on ISI (infectious disease intervention).  Lower is better: infected person-rounds over the T rounds.

    python isi_run.py --method rl    --net india --T 10 --K 50 --seed 42 --out DIR     (rl | flat | ws, 2,000 episodes)
    python isi_run.py --method rules --net india --T 10 --K 50 --out DIR

Test: 200 outbreaks (seeds 700000 + i), the same worlds for every method.  Rules with a parameter are chosen on
200 other outbreaks (600000 + i).
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'flat_dqn'), str(HERE.parent / 'intact')]
SCHEDULES = ['even', 'front'] + [f'frac:{f}' for f in (.2, .3, .5)] + [f'wait:{d}' for d in (1, 2, 3, 4, 6)] \
    + [f'belief:{p}' for p in (.03, .05, .1, .15, .2, .3, .5)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--method', required=True, choices=['rl', 'flat', 'ws', 'rules'])
    ap.add_argument('--net', required=True, choices=['hospital', 'india', 'face'])
    ap.add_argument('--T', type=int, default=10)
    ap.add_argument('--K', type=int, required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--episodes', type=int, default=2000)
    ap.add_argument('--n-test', type=int, default=200)
    ap.add_argument('--learn-every', type=int, default=4, help='flat DQN: steps per update')
    ap.add_argument('--set', nargs='*', default=['BATCH=20', 'ENT_B=0.06', 'LR=0.002', 'VALS=4'], help='INTACT-RL settings')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import problem as P
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / 'log.txt', 'w', encoding='utf-8')

    def say(line):
        print(line, flush=True)
        print(line, file=log, flush=True)

    say(f'ISI {vars(a)}')
    start, extra = time.perf_counter(), {}
    tests = [P.TEST + i for i in range(a.n_test)]
    if a.method == 'rules':
        prob = P.Problem(a.net, a.T, a.K)
        rules = P.Rules(prob.env.g, prob.env.alpha, prob.env.c, a.T)

        def play(rank, sched, seeds):
            rows = []
            for s in seeds:
                ep, rng = P.Episode(prob, s), np.random.default_rng([s, 1])
                ep.start()
                while not ep.env.done():
                    ep.play(rules.act(rank, sched, ep.env, rng) if rank else [])
                rows.append(ep.report())
            return rows

        valid, table = [P.VALID + i for i in range(a.n_test)], {}
        for rank in ('belief', 'remedy'):
            for sched in SCHEDULES:
                table[f'{rank} {sched}'] = float(np.mean([r['cases'] for r in play(rank, sched, valid)]))
        best = min(table, key=table.get)
        names = dict({'none': (None, 'even')}, **{f'{r} even': (r, 'even') for r in P.sys.modules['isi_rules'].RANKINGS})
        for k in ('belief front', 'remedy front', best):
            names[k] = tuple(k.split(' '))
        rows = [dict(rule=k, **r) for k, (rank, sched) in names.items() for r in play(rank, sched, tests)]
        score = {k: float(np.mean([r['cases'] for r in rows if r['rule'] == k])) for k in names}
        extra = dict(rules=score, chosen=best, validation=table)
        score = score[best]
    else:
        import torch
        from tasks import seed_all
        torch.set_num_threads(1)
        seed_all(a.seed)
        rng = np.random.default_rng(a.seed)
        if a.method == 'rl':
            import core
            import rl
            prob, base = P.IntactProblem(a.net, a.T, a.K), core.Cfg()
            hyper = rl.RLCfg(**{k: type(getattr(rl.RLCfg, k))(float(v)) for k, v in (s.split('=') for s in a.set)})
            norm = prob.calibrate(rng)
            decoder = core.Decoder(prob.n_feat, prob.n_glob, prob.d, base.HIDDEN)
            planner = core.Planner(prob.n_feat, prob.n_glob, prob.d, base.HIDDEN, base.MIX)
            agent = rl.Agent(planner, decoder, norm, base, prob.scale, rl.Critic(prob.n_feat, prob.n_glob, prob.d, base.HIDDEN))
            extra['train'] = rl.fit(prob, agent, a.seed, a.episodes, hyper, say)
            extra['norm'] = dict(mean=norm.mean.tolist(), std=norm.std.tolist())
            torch.save(dict(planner=planner.state_dict(), decoder=decoder.state_dict(), log_sharp=agent.log_sharp.detach()), out / 'model.pt')

            def test(s):
                w = P.World(prob, s)
                w.reset()
                while not w.done():
                    st = w.state()
                    w.play(agent.act(st) if st.hi > 0 else [])
                return w.report()
        elif a.method == 'flat':
            from flat_dqn import FlatDQN
            prob, T = P.Problem(a.net, a.T, a.K), P.FlatTask
            agent = FlatDQN(T.n_feat, T.n_glob, T.n_adj, seed=a.seed, learn_every=a.learn_every)
            hist = agent.train((T(prob, s) for s in prob.seeds(rng, a.episodes)), a.episodes,
                               lambda s: say(s) if int(s.split()[1].split('/')[0]) % max(10, a.episodes // 20) == 0 else None)
            extra['updates'] = agent.updates
            extra['curve'] = [float(np.mean([h['score'] for h in hist[i:i + 50]])) for i in range(0, len(hist), 50)]
            torch.save(agent.net.state_dict(), out / 'model.pt')
            agent.net.eval()

            def test(s):
                r = agent.run_episode(T(prob, s), eps=0.0)[0]
                r.pop('score')
                return r
        else:
            WS, feats = P.ws_classes(P.find_root())
            prob = P.Problem(a.net, a.T, a.K)
            agent, curve = WS(feats, a.seed), []
            for i in range(20):                            # 20 epochs, the upper layer asleep in the first ten
                m = np.mean([agent.run(P.Episode(prob, s), 'sleep' if i < 10 else 'wake')
                             for s in prob.seeds(rng, a.episodes // 20)], axis=0)
                curve.append(m.tolist())
                say(f'epoch {i + 1} cases {m[0]:.1f} losses {m[1]:.4f} {m[2]:.4f} screened a round {m[3]:.2f} {time.perf_counter() - start:.0f}s')
            extra['curve'] = curve
            torch.save(dict(high=agent.high.state_dict(), low=agent.low.state_dict()), out / 'model.pt')
            agent.high.eval(), agent.low.eval()

            def test(s):
                return agent.run(P.Episode(prob, s), 'test')
        extra['train_seconds'] = time.perf_counter() - start
        rows = [test(s) for s in tests]
        score = float(np.mean([r['cases'] for r in rows]))
        extra['mean_budgets'] = np.mean([r['budgets'] for r in rows], axis=0).round(2).tolist()
        say(f'mean budgets {extra["mean_budgets"]}')
    with open(out / 'episodes.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()} for r in rows)
    result = dict(vars(a), problem='isi', score=score, higher_is_better=False, alpha=prob.env.alpha,
                  seconds=time.perf_counter() - start, **extra)
    (out / 'result.json').write_text(json.dumps(result, indent=1, default=float))
    say(f'RESULT {score:.3f} on {len(tests)} test outbreaks, {result["seconds"]:.0f}s')
    if a.method == 'rules':
        say(json.dumps(extra['rules'], indent=1) + '\nchosen ' + best)


if __name__ == '__main__':
    main()
