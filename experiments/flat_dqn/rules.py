#!/usr/bin/env python
"""Rule baselines ("greedy") for the two routing problems, on the environments and test episodes
that WS-option and the flat DQN use.

    python rules.py --problem ddwp  --out runs/rules/ddwp
    python rules.py --problem dsirp --out runs/rules/dsirp

DDWP   all      dispatch every revealed request now (GreedyDispatch of dynamic-dispatch-waves)
       none     dispatch only the requests that are due (LazyDispatch)
       uniform  dispatch each optional request with probability 1/2 (UniformDispatch), seeded per episode
DSIRP  all      replenish every customer the vehicle can still carry, lowest cover first
       need     replenish a customer whose stock is below its mean past demand
       need_sd  replenish a customer whose stock is below mean + one standard deviation of past demand
       none     never deliver

Cover = stock / mean past demand.  The rules only choose WHO is served in a period; the routes are
built by the task (insertion heuristic for DDWP, exact tour for DSIRP), exactly as for WS-option and
the flat DQN.  The dispatch rules of the DDWP repository route with their own solver instead, so the
numbers here are not those of that repository.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import find_root          # noqa: E402
from tasks import make_problem     # noqa: E402

RULES = dict(ddwp=['all', 'none', 'uniform'], dsirp=['all', 'need', 'need_sd', 'none'])
INV, MEAN, SD = 3, 7, 8            # columns of experiments/ws_routing/inventory_task.py: stock, mean and sd of past demand, all over the maximum level


def wanted(problem, rule, task, rng):
    """Nodes the rule would like to add this period, most urgent first."""
    dec = task.dec
    optional = np.flatnonzero(~dec.selected)
    if rule == 'none':
        return []
    if problem == 'ddwp':
        if rule == 'uniform':
            optional = optional[rng.random(len(optional)) < 0.5]
        return optional.tolist()
    stock, mean, sd = dec.x[:, INV], dec.x[:, MEAN], dec.x[:, SD]
    if rule == 'need':
        optional = optional[stock[optional] < mean[optional]]
    elif rule == 'need_sd':
        optional = optional[stock[optional] < mean[optional] + sd[optional]]
    cover = stock[optional] / np.maximum(mean[optional], 1e-9)
    return optional[np.argsort(cover, kind='stable')].tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--problem', required=True, choices=list(RULES))
    ap.add_argument('--root', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-test', type=int, default=0)
    ap.add_argument('--config', default='', help='setting, see routing_configs.py')
    a = ap.parse_args()
    root, out = find_root(a.problem, a.root), Path(a.out).resolve()
    problem = make_problem(a.problem, root, config=a.config)
    summary = []
    for rule in RULES[a.problem]:
        folder = out / rule
        folder.mkdir(parents=True, exist_ok=True)
        rows, tested = [], []
        for _, task in problem.test_set():
            start = time.perf_counter()
            rng = np.random.default_rng(getattr(task.env, 'seed', 0))
            task.reset()
            while not task.done():
                task.observe()
                for u in wanted(a.problem, rule, task, rng):
                    if task.observe().valid[u]:           # the vehicle can still carry it
                        task.add(u)
                task.end_day()
            report = task.report()
            row = dict(seconds=round(time.perf_counter() - start, 4))
            row.update({k: json.dumps(v, default=int) if isinstance(v, (list, dict)) else v for k, v in report.items()})
            rows.append(row)
            tested.append(task)
            if a.max_test and len(rows) >= a.max_test:
                break
        problem.finish(folder, tested, lambda s: print(rule, s, flush=True))
        with open(folder / 'episodes.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        scores = [r['score'] for r in rows]
        summary.append(dict(policy=rule, problem=a.problem, episodes=len(rows), score=float(np.mean(scores)),
                            sd=float(np.std(scores, ddof=1)) if len(rows) > 1 else 0.0))
        print('RESULT', json.dumps(summary[-1]), flush=True)
    (out / 'result.json').write_text(json.dumps(dict(problem=a.problem, config=a.config, higher_is_better=False,
                                                     summary=summary),
                                                indent=1))


if __name__ == '__main__':
    main()
