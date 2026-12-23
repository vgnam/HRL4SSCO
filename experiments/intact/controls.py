"""Non-learned controls for INTACT: rules that use the hand-made effect features and nothing else.

The INTACT networks see, for every element, its hand-made marginal effect (AIMState.marginals, DSIRPState.marginals,
DDWPState.marginals).  A rule that picks elements from those numbers alone uses the same hand-made information
without any teacher, planner or decoder.  If such a rule scores as well as INTACT, the gain of INTACT over the
published baselines comes from the feature and not from what was learned.  (On RPP the rule of this kind is the
base rule `paced` of experiments/intact/rpp.py, which every INTACT run already plays on the test set.)

    python controls.py --problem aim --T 10 --K 20 --n 200 --out experiments/runs_baselines/intact_controls
    python controls.py --problem dsirp --config p200_h10 --out experiments/runs_baselines/intact_controls
    python controls.py --problem ddwp --config TW2 --out experiments/runs_baselines/intact_controls

AIM    schedules 'even', 'average', 'static' (the base schedules of the adapter) and 'day1' (everything on the first
       day); nodes greedy by the expected spread after two days, recomputed after every pick.
DSIRP  'net1' / 'net2': customers are ordered greedily by (expected shortage penalty avoided within 1 / 2 periods)
       - (added holding cost) - (detour); the prefix of that order with the best total, with the true tour length,
       is served.  These are the effect coordinates added up; all four are in cost units.
DDWP   'due-next': besides the requests that must go, dispatch the optional requests that become mandatory at the
       next wave (effect coordinate 1).  The three coordinates have no common unit, so no sum is formed.

Same test set and environment as every other method.  Writes <out>/<cell>/<rule>/episodes.csv.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'flat_dqn')]


def effect_greedy(state, b, column=1):
    chosen = []
    for _ in range(b):
        ok = state.valid(chosen)
        if not ok.any():
            break
        gain = np.where(ok, state.marginals(chosen)[:, column], -np.inf)
        chosen.append(int(np.argmax(gain)))
    return chosen


def dsirp_net(state, column):
    """Greedy order by net marginal gain, then the best prefix under the true tour length."""
    gain = lambda act: (state.short1 if column == 0 else state.short2)[act].sum() - state.hold[act].sum() - state.tours(act)
    chosen, best, best_len = [], 0.0, 0
    while True:
        ok = state.valid(chosen)
        if not ok.any():
            break
        m = state.marginals(chosen)
        net = np.where(ok, m[:, column] + m[:, 2] + m[:, 3], -np.inf)
        chosen.append(int(np.argmax(net)))
        total = gain(chosen)
        if total > best + 1e-9:
            best, best_len = total, len(chosen)
    return chosen[:best_len]


def ddwp_due_next(state):
    return np.flatnonzero(state.optional & (state.next == 1)).tolist()


def run(problem, rules, out, cell):
    summary = {}
    for name, act in rules.items():
        rows, t0 = [], time.perf_counter()
        for meta, world in problem.test_worlds():
            world.reset()
            while not world.done():
                s = world.state()
                world.play(act(s) if s.hi > 0 else [])
            report = world.report()
            row = dict(meta)
            row.update({k: json.dumps(v, default=int) if isinstance(v, (list, dict)) else v for k, v in report.items()})
            rows.append(row)
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / 'episodes.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        summary[name] = dict(score=float(np.mean([float(r['score']) for r in rows])), episodes=len(rows),
                             seconds=round(time.perf_counter() - t0, 1))
        print(f'{cell} {name}: {summary[name]}', flush=True)
    (out / 'result.json').write_text(json.dumps(dict(cell=cell, rules=summary), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--problem', default='aim', choices=('aim', 'dsirp', 'ddwp'))
    ap.add_argument('--T', type=int)
    ap.add_argument('--K', type=int)
    ap.add_argument('--n', type=int)
    ap.add_argument('--config', default='')
    ap.add_argument('--n-test', type=int, default=100)
    ap.add_argument('--root', default='')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    from run import find_root
    root = find_root(a.problem, a.root)
    if a.problem == 'aim':
        from aim import AIM, budget_rule
        problem, cell = AIM(root, T=a.T, K=a.K, n=a.n, n_test=a.n_test), f'aim_T{a.T}_K{a.K}_n{a.n}'

        def scheduled(schedule):
            def act(s):
                b = s.budget if schedule == 'day1' else budget_rule(schedule, s.T - s.t, s.budget, s.T, s.K)
                return effect_greedy(s, int(min(max(b, s.lo), s.hi)))
            return act
        rules = {schedule: scheduled(schedule) for schedule in ('even', 'average', 'static', 'day1')}
    else:
        from routing import make
        problem, cell = make(a.problem, root, config=a.config), f'{a.problem}_{a.config}'
        rules = (dict(net1=lambda s: dsirp_net(s, 0), net2=lambda s: dsirp_net(s, 1)) if a.problem == 'dsirp'
                 else {'due-next': ddwp_due_next})
    run(problem, rules, Path(a.out).resolve() / cell, cell)


if __name__ == '__main__':
    main()
